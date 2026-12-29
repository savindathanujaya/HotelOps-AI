
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import hashlib


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RELEASES_DIR = PROJECT_ROOT / "ml/cloud_pipeline/releases"
REGISTRY_DIR = PROJECT_ROOT / "ml/cloud_pipeline/registry"
REGISTRY_FILE = REGISTRY_DIR / "model_registry.json"


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_registry():
    if not REGISTRY_FILE.exists():
        return {"models": []}

    return json.loads(
        REGISTRY_FILE.read_text(encoding="utf-8")
    )


def save_registry(registry):
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

    REGISTRY_FILE.write_text(
        json.dumps(registry, indent=4),
        encoding="utf-8",
    )


def verify_release(version):
    release_dir = RELEASES_DIR / version

    if not release_dir.exists():
        raise FileNotFoundError(
            f"Release not found: {version}"
        )

    manifest_path = release_dir / "manifest.json"

    if not manifest_path.exists():
        raise ValueError("Release manifest is missing.")

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if manifest.get("model_version") != version:
        raise ValueError("Release version mismatch.")

    if manifest.get("quality_gate") != "passed":
        raise ValueError("Quality gate has not passed.")

    for filename, details in manifest["artifacts"].items():
        artifact_path = release_dir / filename

        if not artifact_path.exists():
            raise ValueError(
                f"Missing artifact: {filename}"
            )

        actual_hash = sha256_file(artifact_path)

        if actual_hash != details["sha256"]:
            raise ValueError(
                f"Artifact integrity check failed: {filename}"
            )

    return manifest


def register_model(version):
    manifest = verify_release(version)

    registry = load_registry()

    existing = [
        model for model in registry["models"]
        if model["model_version"] == version
    ]

    if existing:
        raise ValueError(
            "This model version is already registered."
        )

    record = {
        "model_version": version,
        "approval_status": "PendingManualApproval",
        "registered_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "reviewer": None,
        "reviewed_at": None,
        "release_manifest": (RELEASES_DIR / version / "manifest.json").relative_to(PROJECT_ROOT).as_posix(),
        "evaluation_metrics": manifest["evaluation_metrics"],
    }

    registry["models"].append(record)

    save_registry(registry)

    print("Model registered successfully.")
    print("Version:", version)
    print("Status: PendingManualApproval")


def review_model(version, decision):
    registry = load_registry()

    records = [
        model for model in registry["models"]
        if model["model_version"] == version
    ]

    if not records:
        raise ValueError(
            "Model version is not registered."
        )

    record = records[0]

    if record["approval_status"] != "PendingManualApproval":
        raise ValueError(
            "Only pending models can be reviewed."
        )

    # Verify release integrity again before approval.
    verify_release(version)

    record["approval_status"] = decision
    record["reviewer"] = "admin-reviewer"
    record["reviewed_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    save_registry(registry)

    print("Model review completed.")
    print("Version:", version)
    print("Decision:", decision)
    print("Reviewer: admin-reviewer")


def show_registry():
    registry = load_registry()

    print(
        json.dumps(
            registry,
            indent=4
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description="HotelOps AI local model registry."
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    register_parser = subparsers.add_parser("register")
    register_parser.add_argument("--version", required=True)

    review_parser = subparsers.add_parser("review")
    review_parser.add_argument("--version", required=True)
    review_parser.add_argument(
        "--decision",
        choices=["Approved", "Rejected"],
        required=True,
    )

    subparsers.add_parser("list")

    args = parser.parse_args()

    try:
        if args.command == "register":
            register_model(args.version)

        elif args.command == "review":
            review_model(
                args.version,
                args.decision,
            )

        elif args.command == "list":
            show_registry()

    except Exception as error:
        print("Registry operation failed:", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
