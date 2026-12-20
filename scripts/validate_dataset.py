import pandas as pd
import yaml
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "configs/dataset.yaml",
    encoding="utf-8"
) as file:
    config = yaml.safe_load(file)["dataset"]

SPLITS = ROOT / config["output"]["directory"]

train = pd.read_csv(SPLITS / "train.csv")
validation = pd.read_csv(SPLITS / "validation.csv")
test = pd.read_csv(SPLITS / "test.csv")
manifest = pd.read_csv(SPLITS / "dataset_manifest.csv")

combined = pd.concat(
    [train, validation, test],
    ignore_index=True
)

expected = config["split"]
checks = []


def check(description, condition):

    checks.append(bool(condition))

    status = "PASS" if condition else "FAIL"

    print(f"[{status}] {description}")


print("=" * 60)
print("VERIVISION AI - DATASET VALIDATION")
print("=" * 60)

check(
    "Correct training image count",
    len(train) == expected["train_authentic"]
)

check(
    "Correct validation image count",
    len(validation) == expected["validation_authentic"]
)

check(
    "Correct testing image count",
    len(test) == (
        expected["test_authentic"]
        + expected["test_synthetic"]
    )
)

check(
    "Training contains authentic images only",
    train["label"].eq(0).all()
)

check(
    "Validation contains authentic images only",
    validation["label"].eq(0).all()
)

check(
    "Correct authentic test count",
    test["label"].eq(0).sum()
    == expected["test_authentic"]
)

check(
    "Correct synthetic test count",
    test["label"].eq(1).sum()
    == expected["test_synthetic"]
)

check(
    "No duplicate image paths across splits",
    combined["image_path"].is_unique
)

check(
    "No duplicate image hashes across splits",
    combined["sha256"].is_unique
)

check(
    "All image paths exist",
    all(
        (ROOT / path).is_file()
        for path in combined["image_path"]
    )
)

check(
    "All nine generators represented",
    test.loc[
        test["label"] == 1,
        "generator"
    ].nunique() == 9
)

check(
    "Correct split names",
    train["split"].eq("train").all()
    and validation["split"].eq("validation").all()
    and test["split"].eq("test").all()
)

check(
    "Manifest matches all dataset splits",
    manifest.equals(combined)
)

print("\nVALIDATION SUMMARY")
print("-" * 60)

print(f"Checks passed: {sum(checks)}/{len(checks)}")
print(f"Total images: {len(combined)}")

print("=" * 60)

if all(checks):
    print("DATASET VALIDATION SUCCESSFUL")
else:
    print("DATASET VALIDATION FAILED")
    raise SystemExit(1)

print("=" * 60)
