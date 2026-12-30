from pathlib import Path
import argparse
import os
import sys
import tarfile
import tempfile

# Import the original training script from the mounted S3 input.
sys.path.insert(0, "/opt/ml/processing/code")

from train import main as train_model


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-version",
        type=str,
        default="hotelops-v4-candidate-001",
    )

    args = parser.parse_args()

    input_dir = Path("/opt/ml/processing/input")
    output_dir = Path("/opt/ml/processing/output")

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = list(input_dir.glob("*.csv"))

    if len(csv_files) != 1:
        raise ValueError(
            f"Expected one CSV dataset, found {len(csv_files)}"
        )

    with tempfile.TemporaryDirectory() as temp_dir:
        model_dir = Path(temp_dir) / "model"
        model_dir.mkdir(parents=True)

        os.environ["SM_CHANNEL_TRAINING"] = str(input_dir)
        os.environ["SM_MODEL_DIR"] = str(model_dir)

        sys.argv = [
            "train.py",
            "--model-version",
            args.model_version,
        ]

        print("Starting custom model training...")
        train_model()

        required_files = [
            "hotelops_model.joblib",
            "training_metadata.json",
            "split_indices.json",
        ]

        for filename in required_files:
            if not (model_dir / filename).is_file():
                raise FileNotFoundError(
                    f"Training output missing: {filename}"
                )

        archive_path = output_dir / "model.tar.gz"

        with tarfile.open(archive_path, "w:gz") as archive:
            for filename in required_files:
                archive.add(
                    model_dir / filename,
                    arcname=filename,
                )

        print("Model package created:", archive_path)
        print("Processing training completed successfully.")


if __name__ == "__main__":
    main()