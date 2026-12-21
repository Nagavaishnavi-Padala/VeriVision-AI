import hashlib
import json
import platform
import shutil
import sys

from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

BACKUP_ROOT = Path(
    "D:/VeriVision-Storage/release_backups"
)

VERSION = "1.0.0"


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def main():

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    destination = (
        BACKUP_ROOT
        / f"VeriVision_AI_v{VERSION}_{timestamp}"
    )

    required_files = [
        ROOT / "artifacts/anomaly/isolation_forest.joblib",
        ROOT / "artifacts/fusion/fusion_pipeline.joblib",
        ROOT / "requirements.txt",
        ROOT / "deployment/release.yaml",
        ROOT / "start_verivision.bat",
    ]

    for path in required_files:

        if not path.is_file():

            raise FileNotFoundError(path)

    destination.mkdir(
        parents=True,
        exist_ok=False
    )

    print("=" * 60)
    print("VERIVISION AI - RELEASE BACKUP")
    print("=" * 60)

    files = set(required_files)

    for directory in [
        ROOT / "artifacts/anomaly",
        ROOT / "artifacts/fusion",
        ROOT / "configs",
    ]:

        for path in directory.rglob("*"):

            if path.is_file():

                files.add(path)

    manifest = {
        "project": "VeriVision AI",
        "version": VERSION,
        "created_at": timestamp,
        "python_version": platform.python_version(),
        "files": [],
    }

    for source in sorted(files):

        relative_path = source.relative_to(ROOT)

        target = destination / relative_path

        target.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        original_hash = sha256_file(source)

        shutil.copy2(source, target)

        backup_hash = sha256_file(target)

        if original_hash != backup_hash:

            raise RuntimeError(
                f"Backup verification failed: {source}"
            )

        manifest["files"].append({
            "path": relative_path.as_posix(),
            "size_bytes": source.stat().st_size,
            "sha256": original_hash,
        })

        print(
            f"[PASS] {relative_path}"
        )

    manifest["file_count"] = len(
        manifest["files"]
    )

    manifest["total_size_bytes"] = sum(
        item["size_bytes"]
        for item in manifest["files"]
    )

    manifest["verified"] = True

    manifest_path = (
        destination / "backup_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    print("-" * 60)

    print(
        "Files backed up:",
        manifest["file_count"]
    )

    print(
        "Backup size (MiB):",
        round(
            manifest["total_size_bytes"]
            / 1024**2,
            2
        )
    )

    print("Location:", destination)

    print("BACKUP SUCCESSFUL")


if __name__ == "__main__":

    main()