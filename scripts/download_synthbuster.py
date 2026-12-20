import io
import time
import random
import zipfile
from pathlib import Path
from collections import defaultdict, OrderedDict

import requests
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

URL = (
    "https://zenodo.org/records/10066460/"
    "files/synthbuster.zip?download=1"
)

OUTPUT = ROOT / "data/raw/synthetic/synthbuster"
PARTIAL = ROOT / "data/downloads/synthbuster.zip"

TOTAL_SIZE = 12372557226
TARGET_IMAGES = 1000
RANDOM_SEED = 42

FORMATS = {".png", ".jpg", ".jpeg", ".webp"}


class RemoteZipReader(io.RawIOBase):

    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0
        self.session = requests.Session()

        self.block_size = 2 * 1024 * 1024
        self.cache = OrderedDict()
        self.max_cache_blocks = 16

        self.partial_size = (
            PARTIAL.stat().st_size
            if PARTIAL.exists() else 0
        )

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):

        if whence == 0:
            position = offset
        elif whence == 1:
            position = self.position + offset
        elif whence == 2:
            position = self.size + offset
        else:
            raise ValueError("Invalid seek mode")

        if position < 0:
            raise ValueError("Negative seek position")

        self.position = position

        return self.position

    def fetch_block(self, block_number):

        if block_number in self.cache:
            self.cache.move_to_end(block_number)
            return self.cache[block_number]

        start = block_number * self.block_size

        end = min(
            start + self.block_size - 1,
            self.size - 1
        )

        expected_length = end - start + 1

        # Reuse bytes from the existing partial download.

        if end < self.partial_size:

            with open(PARTIAL, "rb") as file:
                file.seek(start)
                data = file.read(expected_length)

            if len(data) != expected_length:
                raise IOError("Incomplete local block")

        else:

            headers = {
                "Range": f"bytes={start}-{end}",
                "Accept-Encoding": "identity"
            }

            data = None

            for attempt in range(8):

                try:

                    # Avoid excessive server requests.
                    time.sleep(1)

                    with self.session.get(
                        self.url,
                        headers=headers,
                        timeout=(20, 120),
                        stream=True
                    ) as response:

                        if response.status_code == 429:

                            wait = response.headers.get(
                                "Retry-After", "60"
                            )

                            wait = (
                                int(wait)
                                if wait.isdigit() else 60
                            )

                            print(
                                f"\nRate limit. "
                                f"Waiting {wait} seconds."
                            )

                            time.sleep(max(wait, 60))
                            continue

                        response.raise_for_status()

                        if response.status_code != 206:
                            raise IOError(
                                "Server did not return "
                                "partial content."
                            )

                        expected_range = (
                            f"bytes {start}-{end}/"
                            f"{self.size}"
                        )

                        actual_range = response.headers.get(
                            "Content-Range"
                        )

                        if actual_range != expected_range:
                            raise IOError(
                                "Unexpected content range: "
                                f"{actual_range}"
                            )

                        data = response.content

                        if len(data) != expected_length:
                            raise IOError(
                                "Incomplete remote block"
                            )

                        break

                except (
                    requests.RequestException,
                    IOError
                ) as error:

                    data = None

                    wait = min(
                        10 * (2 ** attempt), 120
                    )

                    print(
                        f"\nDownload retry "
                        f"{attempt + 1}/8: {error}"
                    )

                    time.sleep(wait)

            if data is None:
                raise IOError(
                    "Unable to retrieve remote ZIP block."
                )

        self.cache[block_number] = data

        while len(self.cache) > self.max_cache_blocks:
            self.cache.popitem(last=False)

        return data

    def read(self, size=-1):

        if self.position >= self.size:
            return b""

        if size is None or size < 0:
            size = self.size - self.position

        size = min(
            size,
            self.size - self.position
        )

        result = bytearray()

        while size > 0:

            block_number = (
                self.position // self.block_size
            )

            offset = (
                self.position % self.block_size
            )

            block = self.fetch_block(block_number)

            count = min(
                size,
                len(block) - offset
            )

            result.extend(
                block[offset:offset + count]
            )

            self.position += count
            size -= count

        return bytes(result)

    def close(self):

        if not self.closed:
            self.session.close()
            self.cache.clear()

        super().close()


def download_dataset():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    rng = random.Random(RANDOM_SEED)

    print("=" * 60)
    print("VERIVISION AI - SELECTIVE SYNTHBUSTER DOWNLOAD")
    print("=" * 60)

    print(f"Target images: {TARGET_IMAGES}")
    print(f"Output: {OUTPUT}")

    print("\nReading remote ZIP directory...")

    with RemoteZipReader(URL, TOTAL_SIZE) as reader:

        with zipfile.ZipFile(reader, "r") as archive:

            groups = defaultdict(list)

            for info in archive.infolist():

                path = Path(info.filename)

                if (
                    not info.is_dir()
                    and path.suffix.lower() in FORMATS
                    and "__MACOSX" not in path.parts
                    and not path.name.startswith(".")
                ):

                    generator = path.parent.name
                    groups[generator].append(info)

            print("\nAVAILABLE GENERATORS")
            print("-" * 60)

            for generator in sorted(groups):

                print(
                    f"{generator}: "
                    f"{len(groups[generator])} images"
                )

            generators = sorted(groups)

            if len(generators) != 9:

                raise RuntimeError(
                    f"Expected 9 generator folders, "
                    f"found {len(generators)}. "
                    "Check archive structure."
                )

            base, remainder = divmod(
                TARGET_IMAGES,
                len(generators)
            )

            selected = []

            for index, generator in enumerate(generators):

                count = base + (
                    1 if index < remainder else 0
                )

                candidates = sorted(
                    groups[generator],
                    key=lambda info: info.filename
                )

                if len(candidates) < count:

                    raise RuntimeError(
                        f"Insufficient images: {generator}"
                    )

                chosen = rng.sample(
                    candidates,
                    count
                )

                selected.extend(
                    (generator, info)
                    for info in chosen
                )

            # Download in archive order to reuse nearby blocks.

            selected.sort(
                key=lambda item: item[1].header_offset
            )

            compressed_size = sum(
                info.compress_size
                for _, info in selected
            )

            print(
                "\nSelected compressed image size: "
                f"{compressed_size / (1024 ** 3):.2f} GiB"
            )

            print("\nDownloading selected images...")

            downloaded = 0
            skipped = 0

            for generator, info in tqdm(
                selected,
                unit="image"
            ):

                destination = (
                    OUTPUT
                    / generator
                    / Path(info.filename).name
                )

                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                if (
                    destination.exists()
                    and destination.stat().st_size
                    == info.file_size
                ):

                    skipped += 1
                    continue

                # zipfile verifies the member CRC when read.

                data = archive.read(info)

                temporary = destination.with_suffix(
                    destination.suffix + ".part"
                )

                temporary.write_bytes(data)

                temporary.replace(destination)

                downloaded += 1

    print("\nDOWNLOAD SUMMARY")
    print("-" * 60)

    print(f"New images downloaded: {downloaded}")
    print(f"Existing images skipped: {skipped}")
    print(f"Total selected: {downloaded + skipped}")

    print("\nGENERATOR DISTRIBUTION")

    total = 0

    for folder in sorted(OUTPUT.iterdir()):

        if not folder.is_dir():
            continue

        count = sum(
            1 for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in FORMATS
        )

        total += count

        print(f"{folder.name}: {count}")

    print(f"\nTotal synthetic images: {total}")

    if total != TARGET_IMAGES:

        raise RuntimeError(
            "Unexpected final image count."
        )

    print("=" * 60)
    print("SYNTHBUSTER DOWNLOAD SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":

    try:
        download_dataset()

    except KeyboardInterrupt:

        print(
            "\nDownload paused. Run the same "
            "script again to resume."
        )
