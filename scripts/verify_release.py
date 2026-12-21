import hashlib
import json
import platform

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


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

    print("=" * 60)
    print("VERIVISION AI - RELEASE VERIFICATION")
    print("=" * 60)

    required_files = [
        "README.md",
        "requirements.txt",
        "start_verivision.bat",
        "deployment/release.yaml",
        "backend/app.py",
        "backend/model_service.py",
        "backend/upload_validator.py",
        "frontend/index.html",
        "frontend/css/style.css",
        "frontend/js/app.js",
        "configs/config.yaml",
        "configs/backend.yaml",
        "configs/explainability.yaml",
        "artifacts/anomaly/isolation_forest.joblib",
        "artifacts/fusion/fusion_pipeline.joblib",
        "docs/frontend.md",
        "docs/backend.md",
        "docs/integration.md",
        "docs/deployment.md",
        "docs/user_manual.md",
        "docs/architecture.md",
        "docs/troubleshooting.md",
        "docs/final_results.md",
        "results/metrics/integration/integration_summary.json",
    ]

    checks = {}

    for relative_path in required_files:

        path = ROOT / relative_path

        exists = (
            path.is_file()
            and path.stat().st_size > 0
        )

        checks[relative_path] = exists

        status = "PASS" if exists else "FAIL"

        print(
            f"[{status}] {relative_path}"
        )

    if not all(checks.values()):

        raise RuntimeError(
            "Required release files are missing."
        )

    release = yaml.safe_load(
        (
            ROOT / "deployment/release.yaml"
        ).read_text(encoding="utf-8")
    )

    integration = json.loads(
        (
            ROOT /
            "results/metrics/integration/"
            "integration_summary.json"
        ).read_text(encoding="utf-8")
    )

    assert integration["all_checks_passed"] is True

    assert integration["model_retrained"] is False

    assert (
        release["model"]["threshold"]
        == integration["threshold"]
    )

    integrity = integration[
        "artifact_integrity"
    ]["after"]

    for relative_path, expected_hash in (
        integrity.items()
    ):

        actual_hash = sha256_file(
            ROOT / relative_path
        )

        assert actual_hash == expected_hash

        print(
            f"[PASS] Integrity: {relative_path}"
        )

    report = {
        "project": release["project"]["name"],
        "version": release["project"]["version"],
        "python": platform.python_version(),
        "required_files": checks,
        "integration_verified": True,
        "model_integrity_verified": True,
        "threshold_unchanged": True,
        "model_retrained": False,
        "release_checks_passed": True,
    }

    output = (
        ROOT / "results/metrics/release"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        output / "release_summary.json"
    ).write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("-" * 60)
    print("RELEASE VERIFICATION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":

    main()