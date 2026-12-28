
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_summary():

    return json.loads(
        (
            ROOT / "results/metrics/final_release_v2"
            / "final_release_summary.json"
        ).read_text(encoding="utf-8")
    )


def test_release_version():

    config = yaml.safe_load(
        (
            ROOT / "deployment/release_v2.yaml"
        ).read_text(encoding="utf-8")
    )

    assert config["version"] == "2.0.0"


def test_release_model_count():

    assert load_summary()["website_models"] == 13


def test_release_integration():

    summary = load_summary()

    assert summary["functional_prediction_requests"] == 26
    assert summary["successful_prediction_requests"] == 26


def test_release_backup():

    summary = load_summary()

    assert summary["backup_checksum_verification"]
    assert summary["backup_files"] > 0


def test_release_launcher():

    assert (
        ROOT / "start_verivision_v2.bat"
    ).is_file()


def test_release_restrictions():

    summary = load_summary()

    assert summary["approved_for_deployment"] is False
    assert summary["manual_verification_required"] is True


def test_release_readme():

    readme = (
        ROOT / "README.md"
    ).read_text(encoding="utf-8")

    assert "VeriVision AI" in readme
    assert "Limitations" in readme
    assert "2.0.0" in readme
