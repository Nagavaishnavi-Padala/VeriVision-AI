import json
import hashlib

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_release():

    return yaml.safe_load(
        (
            ROOT / "deployment/release.yaml"
        ).read_text(encoding="utf-8")
    )


def load_report():

    return json.loads(
        (
            ROOT /
            "results/metrics/release/"
            "release_summary.json"
        ).read_text(encoding="utf-8")
    )


def test_release_version():

    release = load_release()

    assert release["project"]["version"] == "1.0.0"


def test_release_configuration():

    release = load_release()

    assert release["runtime"]["host"] == "127.0.0.1"

    assert release["runtime"]["workers"] == 1

    assert release["deployment"]["public_access"] is False


def test_release_required_files():

    report = load_report()

    assert all(
        report["required_files"].values()
    )

    for relative_path in report["required_files"]:

        path = ROOT / relative_path

        assert path.is_file()

        assert path.stat().st_size > 0


def test_windows_launcher():

    launcher = (
        ROOT / "start_verivision.bat"
    ).read_text(encoding="utf-8")

    assert "backend.app:app" in launcher

    assert "127.0.0.1" in launcher

    assert "8000" in launcher


def test_release_model_integrity():

    report = load_report()

    assert report["model_integrity_verified"] is True

    assert report["threshold_unchanged"] is True

    assert report["model_retrained"] is False

    integration = json.loads(
        (
            ROOT /
            "results/metrics/integration/"
            "integration_summary.json"
        ).read_text(encoding="utf-8")
    )

    for relative_path, expected_hash in (
        integration["artifact_integrity"]["after"].items()
    ):

        path = ROOT / relative_path

        digest = hashlib.sha256()

        with path.open("rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):

                digest.update(chunk)

        assert digest.hexdigest() == expected_hash


def test_release_verification():

    report = load_report()

    assert report["release_checks_passed"] is True

    assert report["integration_verified"] is True