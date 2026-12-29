
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Package a quality-gated HotelOps model candidate."
    )

    parser.add_argument(
        "--version",
        default="hotelops-v4-candidate-001",
    )

    args = parser.parse_args()

    version = args.version.strip()

    if not version or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
        for char in version
    ):
        raise ValueError("Invalid model version.")

    model_dir = PROJECT_ROOT / "ml/cloud_pipeline/local_output"

    required_files = [
        model_dir / "hotelops_model.joblib",
        model_dir / "training_metadata.json",
        model_dir / "split_indices.json",
        model_dir / "evaluation_report.json",
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required artifact is missing: {path}"
            )

    # Enforce the quality gate before packaging.
    print("Running model quality gate...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.cloud_pipeline.gate",
            "--report",
            str(model_dir / "evaluation_report.json"),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )

    metadata = json.loads(
        (model_dir / "training_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    evaluation = json.loads(
        (model_dir / "evaluation_report.json").read_text(
            encoding="utf-8"
        )
    )

    if metadata["model_version"] != version:
        raise ValueError(
            "Requested version does not match the trained model version."
        )

    if evaluation["model_version"] != version:
        raise ValueError(
            "Evaluation report version does not match the model version."
        )

    release_root = PROJECT_ROOT / "ml/cloud_pipeline/releases"
    release_dir = release_root / version

    if release_dir.exists():
        raise FileExistsError(
            f"Release already exists: {release_dir}. "
            "Use a new version rather than overwriting it."
        )

    release_dir.mkdir(parents=True)

    # Copy the exact evaluated artifacts.
    for source in required_files:
        shutil.copy2(source, release_dir / source.name)

    # Record checksums and release information.
    manifest = {
        "model_version": version,
        "model_type": metadata["model_type"],
        "experiment": metadata["experiment"],
        "dataset": metadata["dataset_path"],
        "evaluation_metrics": evaluation["metrics"],
        "quality_gate": "passed",
        "approval_status": "PendingManualApproval",
        "artifacts": {},
    }

    for path in sorted(release_dir.iterdir()):
        if path.is_file():
            manifest["artifacts"][path.name] = {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }

    manifest_path = release_dir / "manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    # Create a portable release archive.
    archive_path = release_root / f"{version}.zip"

    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in sorted(release_dir.iterdir()):
            if path.is_file():
                archive.write(
                    path,
                    arcname=f"{version}/{path.name}",
                )

    print("\n" + "=" * 60)
    print("HOTELOPS MODEL PACKAGE CREATED")
    print("=" * 60)

    print("Version:", version)
    print("Quality gate: PASSED")
    print("Approval status: PendingManualApproval")
    print("Release folder:", release_dir)
    print("Release archive:", archive_path)
    print("SHA-256 manifest:", manifest_path)


if __name__ == "__main__":
    main()
