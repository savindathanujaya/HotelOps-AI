
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import shutil
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RELEASES_DIR = PROJECT_ROOT / "ml/cloud_pipeline/releases"
REGISTRY_FILE = (
    PROJECT_ROOT / "ml/cloud_pipeline/registry/model_registry.json"
)

DEPLOYMENT_DIR = PROJECT_ROOT / "ml/cloud_pipeline/deployments"
DEPLOYED_MODELS_DIR = DEPLOYMENT_DIR / "models"

ACTIVE_FILE = DEPLOYMENT_DIR / "active_deployment.json"
HISTORY_FILE = DEPLOYMENT_DIR / "deployment_history.json"


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path, default):
    if not path.exists():
        return default

    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8",
    )


def find_registered_model(version):
    registry = load_json(
        REGISTRY_FILE,
        {"models": []},
    )

    for model in registry["models"]:
        if model["model_version"] == version:
            return model

    raise ValueError("Model version is not registered.")


def verify_release(version):
    release_dir = RELEASES_DIR / version
    manifest_path = release_dir / "manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError("Release manifest not found.")

    manifest = load_json(manifest_path, {})

    if manifest.get("model_version") != version:
        raise ValueError("Model version mismatch.")

    if manifest.get("quality_gate") != "passed":
        raise ValueError("Model quality gate did not pass.")

    for filename, details in manifest["artifacts"].items():
        artifact_path = release_dir / filename

        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Release artifact missing: {filename}"
            )

        if sha256_file(artifact_path) != details["sha256"]:
            raise ValueError(
                f"Artifact integrity verification failed: {filename}"
            )

    model_path = release_dir / "hotelops_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError("Model artifact not found.")

    return model_path


def deploy_model(version):
    record = find_registered_model(version)

    if record["approval_status"] != "Approved":
        raise ValueError(
            "Deployment rejected: model is not approved."
        )

    source_model = verify_release(version)

    DEPLOYED_MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = DEPLOYED_MODELS_DIR / f"{version}.joblib"

    if destination.exists():
        raise FileExistsError(
            "This model version is already deployed locally."
        )

    shutil.copy2(source_model, destination)

    deployment = {
        "model_version": version,
        "model_path": str(destination.relative_to(PROJECT_ROOT)),
        "deployment_status": "Deployed",
        "deployed_at": datetime.now(timezone.utc).isoformat(),
    }

    history = load_json(HISTORY_FILE, {"deployments": []})

    history["deployments"].append(deployment)

    save_json(HISTORY_FILE, history)
    save_json(ACTIVE_FILE, deployment)

    print("=" * 60)
    print("HOTELOPS MODEL DEPLOYMENT")
    print("=" * 60)
    print("Model version:", version)
    print("Status: Deployed")
    print("Artifact:", destination)


def rollback_model():
    history = load_json(HISTORY_FILE, {"deployments": []})
    active = load_json(ACTIVE_FILE, None)

    if active is None:
        raise ValueError("There is no active deployment to roll back.")

    previous = [
        item for item in history["deployments"]
        if item["model_version"] != active["model_version"]
        and item["deployment_status"] == "Deployed"
    ]

    if not previous:
        raise ValueError(
            "Rollback unavailable: no previous deployment exists."
        )

    target = previous[-1]

    target_path = PROJECT_ROOT / target["model_path"]

    if not target_path.exists():
        raise FileNotFoundError(
            "Previous deployed model artifact is missing."
        )

    # Verify the rollback target is still approved.
    record = find_registered_model(target["model_version"])

    if record["approval_status"] != "Approved":
        raise ValueError(
            "Rollback target is no longer approved."
        )

    # Verify its original release and deployed copy.
    release_model = verify_release(target["model_version"])

    if sha256_file(target_path) != sha256_file(release_model):
        raise ValueError(
            "Previous deployed model failed integrity verification."
        )

    rollback = {
        **target,
        "deployment_status": "Deployed",
        "deployed_at": datetime.now(timezone.utc).isoformat(),
        "rollback": True,
        "rolled_back_from": active["model_version"],
    }

    save_json(ACTIVE_FILE, rollback)

    history["deployments"].append(rollback)

    save_json(HISTORY_FILE, history)

    print("=" * 60)
    print("HOTELOPS MODEL ROLLBACK")
    print("=" * 60)
    print("Previous active version:", active["model_version"])
    print("Restored version:", target["model_version"])
    print("Rollback successful.")


def show_status():
    active = load_json(ACTIVE_FILE, None)

    print("=" * 60)
    print("HOTELOPS DEPLOYMENT STATUS")
    print("=" * 60)

    if active is None:
        print("No model is currently deployed.")
        return

    print(json.dumps(active, indent=4))


def show_history():
    history = load_json(HISTORY_FILE, {"deployments": []})

    print(json.dumps(history, indent=4))


def main():
    parser = argparse.ArgumentParser(
        description="HotelOps local deployment manager."
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    deploy_parser = commands.add_parser("deploy")
    deploy_parser.add_argument("--version", required=True)

    commands.add_parser("rollback")
    commands.add_parser("status")
    commands.add_parser("history")

    args = parser.parse_args()

    try:
        if args.command == "deploy":
            deploy_model(args.version)

        elif args.command == "rollback":
            rollback_model()

        elif args.command == "status":
            show_status()

        elif args.command == "history":
            show_history()

    except Exception as error:
        print("Deployment operation failed:", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
