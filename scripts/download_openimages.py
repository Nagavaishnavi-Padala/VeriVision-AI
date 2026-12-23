import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

DOWNLOADS = ROOT / "data/downloads/openimages"

OUTPUT = (
    ROOT / "data/optimization/authentic/additional/openimages"
)

METADATA = DOWNLOADS / "validation-images-with-rotation.csv"

BASE_URL = (
    "https://open-images-dataset.s3.amazonaws.com/validation"
)

MAX_BYTES = 25 * 1024**2


def valid_image(path):

    if not path.is_file():
        return False

    try:

        if path.stat().st_size > MAX_BYTES:
            return False

        with Image.open(path) as image:

            if image.format != "JPEG":
                return False

            if min(image.size) < 32:
                return False

            if image.width * image.height > 40000000:
                return False

            image.verify()

        with Image.open(path) as image:
            image.load()

        return True

    except Exception:
        return False


def download_image(record):

    image_id = record["ImageID"]

    path = OUTPUT / f"{image_id}.jpg"

    temporary = OUTPUT / f"{image_id}.part"

    if valid_image(path):
        return True

    for attempt in range(3):

        try:

            with requests.get(
                f"{BASE_URL}/{image_id}.jpg",
                stream=True,
                timeout=(10, 30)
            ) as response:

                response.raise_for_status()

                size = 0

                with open(temporary, "wb") as file:

                    for chunk in response.iter_content(65536):

                        if chunk:

                            size += len(chunk)

                            if size > MAX_BYTES:
                                raise ValueError("Image too large")

                            file.write(chunk)

            if not valid_image(temporary):
                raise ValueError("Invalid downloaded image")

            temporary.replace(path)

            return True

        except Exception:

            temporary.unlink(missing_ok=True)

            if attempt < 2:
                time.sleep(2 ** attempt)

    return False


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--candidates",
        type=int,
        default=1200
    )

    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(METADATA, dtype=str).fillna("")

    required = {
        "ImageID",
        "License",
        "AuthorProfileURL",
        "Rotation"
    }

    if not required.issubset(df.columns):
        raise RuntimeError("Unexpected metadata structure")

    df = df[
        df["ImageID"].str.fullmatch(
            r"[a-fA-F0-9]{16}"
        )
    ]

    df = df[
        df["License"].str.contains(
            "creativecommons.org/licenses/by/2.0",
            regex=False
        )
    ]

    df = df[
        pd.to_numeric(
            df["Rotation"],
            errors="coerce"
        ).eq(0)
    ]

    df = df[df["AuthorProfileURL"] != ""]

    df = (
        df.sample(frac=1, random_state=42)
        .drop_duplicates("AuthorProfileURL")
        .drop_duplicates("ImageID")
        .head(args.candidates)
    )

    records = df.to_dict("records")

    print("=" * 65)
    print("VERIVISION AI - OPEN IMAGES DOWNLOAD")
    print("=" * 65)
    print("Selected candidates:", len(records))

    with ThreadPoolExecutor(max_workers=5) as pool:

        successful = list(
            tqdm(
                pool.map(download_image, records),
                total=len(records),
                desc="Downloading images"
            )
        )

    selected = df.loc[successful].copy()

    selected.to_csv(
        DOWNLOADS / "downloaded_metadata.csv",
        index=False
    )

    print("\nDOWNLOAD SUMMARY")
    print("Successful images:", len(selected))
    print("Failed images:", len(df) - len(selected))
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()