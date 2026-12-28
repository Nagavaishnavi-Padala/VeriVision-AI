
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

BACKUP_ROOT = Path(
    "D:/VeriVision-Storage/release_backups"
)

METRICS = ROOT / "results/metrics/final_release_v2"


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def main():

    print("=" * 65)
    print("VERIVISION AI - FINAL RELEASE V2.0.0")
    print("=" * 65)

    required = [
        "README.md",
        "requirements.txt",
        "start_verivision_v2.bat",
        "deployment/release_v2.yaml",
        "backend/app.py",
        "backend/experimental_service.py",
        "frontend/index.html",
        "frontend/js/app.js",
        "frontend/css/style.css",
        "artifacts/fusion/fusion_pipeline.joblib",
        "artifacts/anomaly/isolation_forest.joblib",
        "artifacts/anomaly/threshold.json",
        "results/metrics/website_integration/"
        "website_integration_summary.json",
        "results/metrics/alternative_detectors_v2/"
        "final_assessment.json",
    ]

    for relative in required:

        path = ROOT / relative

        assert path.is_file(), (
            f"Missing required file: {relative}"
        )

        print(f"[PASS] {relative}")

    alternatives = sorted(
        (
            ROOT / "artifacts/alternative_detectors_v2"
        ).glob("*.joblib")
    )

    assert len(alternatives) == 12

    integration = json.loads(
        (
            ROOT / "results/metrics/website_integration"
            / "website_integration_summary.json"
        ).read_text(encoding="utf-8")
    )

    assessment = json.loads(
        (
            ROOT / "results/metrics/alternative_detectors_v2"
            / "final_assessment.json"
        ).read_text(encoding="utf-8")
    )

    assert integration["models_tested"] == 13
    assert integration["successful_requests"] == 26
    assert integration["baseline_explanation_passed"]

    assert assessment["approved_for_deployment"] is False

    assert assessment["models_meeting_targets"] == []

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup = (
        BACKUP_ROOT
        / f"VeriVision_AI_v2.0.0_{timestamp}"
    )

    files = {
        ROOT / relative
        for relative in required
    }

    files.update(alternatives)

    directories = [
        "configs",
        "backend",
        "frontend",
        "src",
        "scripts",
        "docs",
        "deployment",
        "tests",
        "results",
    ]

    for directory in directories:

        for path in (ROOT / directory).rglob("*"):

            if not path.is_file():
                continue

            if "__pycache__" in path.parts:
                continue

            if path.suffix in {
                ".pyc", ".pyo"
            }:
                continue

            files.add(path)

    for directory in [
        "artifacts/optimization_v2",
        "artifacts/recovery_v2",
    ]:

        files.update(
            (ROOT / directory).glob("*.joblib")
        )

    total_bytes = sum(
        path.stat().st_size
        for path in files
    )

    BACKUP_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    free_bytes = shutil.disk_usage(
        BACKUP_ROOT
    ).free

    assert free_bytes > total_bytes + 100 * 1024**2

    backup.mkdir(
        parents=True,
        exist_ok=False
    )

    checksums = {}

    for source in sorted(files):

        relative = source.relative_to(ROOT)

        destination = backup / relative

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(source, destination)

        source_hash = file_hash(source)

        assert source_hash == file_hash(destination)

        checksums[relative.as_posix()] = source_hash

    (backup / "backup_checksums.json").write_text(
        json.dumps(checksums, indent=4),
        encoding="utf-8",
    )

    summary = {
        "project": "VeriVision AI",
        "version": "2.0.0",
        "release_type": "academic_research_prototype",
        "website_models": 13,
        "alternative_models": 12,
        "pilot_models_compared": 15,
        "functional_prediction_requests": 26,
        "successful_prediction_requests": 26,
        "baseline_explanation_verified": True,
        "backup_files": len(checksums),
        "backup_size_mib": round(
            total_bytes / 1024**2, 2
        ),
        "backup_checksum_verification": True,
        "full_restore_test_performed": False,
        "datasets_included": False,
        "feature_caches_included": False,
        "virtual_environment_included": False,
        "pretrained_dinov2_weights_included": False,
        "approved_for_deployment": False,
        "manual_verification_required": True,
    }

    METRICS.mkdir(
        parents=True,
        exist_ok=True
    )

    (METRICS / "final_release_summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    shutil.copy2(
        METRICS / "final_release_summary.json",
        backup / "final_release_summary.json",
    )

    print("\nFINAL RELEASE SUMMARY")
    print(json.dumps(summary, indent=4))

    print("\nBackup location:")
    print(backup)

    print("\n[PASS] Backup checksums verified")
    print("FINAL RELEASE PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
