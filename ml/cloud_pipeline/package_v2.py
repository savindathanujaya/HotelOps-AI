
from pathlib import Path
import json
import shutil
import hashlib
import zipfile
import sys
import subprocess


BASE_DIR = Path(__file__).resolve().parents[2]

SOURCE_DIR = (
    BASE_DIR / "ml" / "cloud_pipeline" / "local_output_v2"
)

VERSION = "hotelops-v4-candidate-002"

RELEASE_DIR = (
    BASE_DIR / "ml" / "cloud_pipeline" / "releases" / VERSION
)

ZIP_PATH = (
    BASE_DIR / "ml" / "cloud_pipeline" / "releases" / f"{VERSION}.zip"
)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def run_quality_gate():
    """Evaluate this specific candidate against the project thresholds."""

    metadata = json.loads(
        (SOURCE_DIR / "training_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    evaluation = json.loads(
        (SOURCE_DIR / "evaluation_report.json").read_text(
            encoding="utf-8"
        )
    )

    if metadata.get("model_version") != VERSION:
        raise ValueError("Training metadata version mismatch.")

    if evaluation.get("model_version") != VERSION:
        raise ValueError("Evaluation report version mismatch.")

    if metadata.get("template_leakage_check") != "passed":
        raise ValueError("Template leakage check failed.")

    if evaluation.get("test_samples") != 120:
        raise ValueError("Unexpected test sample count.")

    if evaluation.get("macro_f1", 0) < 0.90:
        raise ValueError("Macro F1 quality threshold failed.")

    per_category = evaluation.get("per_category", {})

    expected_categories = {
        "Maintenance",
        "Housekeeping",
        "IT Support",
        "Guest Services",
        "Billing",
        "Reservations",
    }

    if set(per_category) != expected_categories:
        raise ValueError("Expected category set mismatch.")

    for category, metrics in per_category.items():
        if metrics.get("support", 0) < 20:
            raise ValueError(
                f"Insufficient test support: {category}"
            )

        if metrics.get("recall", 0) < 0.80:
            raise ValueError(
                f"Recall quality threshold failed: {category}"
            )

    return {
        "status": "passed",
        "macro_f1_threshold": 0.90,
        "minimum_category_recall_threshold": 0.80,
        "minimum_category_support": 20,
        "template_leakage_check": "passed",
    }


def main():
    print("=" * 65)
    print("HOTELOPS AI - VERSION 2 RELEASE PACKAGING")
    print("=" * 65)

    required_files = [
        "hotelops_model.joblib",
        "training_metadata.json",
        "split_indices.json",
        "evaluation_report.json",
    ]

    for filename in required_files:
        if not (SOURCE_DIR / filename).is_file():
            raise FileNotFoundError(
                f"Missing release artifact: {filename}"
            )

    if RELEASE_DIR.exists() or ZIP_PATH.exists():
        raise FileExistsError(
            "Version 2 release already exists. "
            "Do not overwrite an existing release."
        )

    gate_result = run_quality_gate()

    print("Quality gate: PASSED")

    evaluation = json.loads(
        (SOURCE_DIR / "evaluation_report.json").read_text(
            encoding="utf-8"
        )
    )

    RELEASE_DIR.mkdir(parents=True)

    for filename in required_files:
        shutil.copy2(
            SOURCE_DIR / filename,
            RELEASE_DIR / filename,
        )

    manifest = {
        "model_version": VERSION,
        "approval_status": "PendingManualApproval",
        "quality_gate": "passed",
        "quality_gate_details": gate_result,
        "evaluation_metrics": {
            key: evaluation[key]
            for key in (
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
            )
        },
        "artifacts": {
            filename: {
                "sha256": sha256_file(
                    RELEASE_DIR / filename
                )
            }
            for filename in required_files
        },
    }

    (RELEASE_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    with zipfile.ZipFile(
        ZIP_PATH,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in RELEASE_DIR.iterdir():
            archive.write(
                path,
                arcname=f"{VERSION}/{path.name}",
            )

    print("Release packaged successfully.")
    print("Version:", VERSION)
    print("Release folder:", RELEASE_DIR)
    print("Release archive:", ZIP_PATH)


if __name__ == "__main__":
    main()
