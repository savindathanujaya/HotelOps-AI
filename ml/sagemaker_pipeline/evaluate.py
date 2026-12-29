
from pathlib import Path
import argparse
import json
import os
import sklearn

import joblib
import pandas as pd
import tarfile
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


EXPECTED_CATEGORIES = [
    "Billing",
    "Guest Services",
    "Housekeeping",
    "IT Support",
    "Maintenance",
    "Reservations",
]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the HotelOps SageMaker model."
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            os.environ.get(
                "SM_CHANNEL_TEST",
                "data",
            )
        ),
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "SM_MODEL_DIR",
                "ml/sagemaker_pipeline/local_output",
            )
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "ml/sagemaker_pipeline/evaluation_output"
        ),
    )

    args = parser.parse_args()

    # Support either a CSV file or a directory containing one CSV.
    if args.data.is_dir():
        csv_files = list(args.data.glob("*.csv"))

        if len(csv_files) != 1:
            raise ValueError(
                "Expected exactly one CSV dataset. "
                f"Found: {len(csv_files)}"
            )

        data_path = csv_files[0]
    else:
        data_path = args.data

    # Extract the SageMaker model archive when running in the cloud.


    model_archives = list(args.model_dir.glob("*.tar.gz"))

    if len(model_archives) == 1:
        root = args.model_dir.resolve()

        with tarfile.open(model_archives[0], "r:gz") as archive:
            for member in archive.getmembers():
                if member.issym() or member.islnk():
                    raise ValueError(
                        f"Unsafe link found in model archive: {member.name}"
                    )

                target = (root / member.name).resolve()

                if target != root and root not in target.parents:
                    raise ValueError(
                        f"Unsafe path found in model archive: {member.name}"
                    )

            archive.extractall(path=root)

    elif len(model_archives) > 1:
        raise ValueError("Multiple model archives found.")

    model_path = args.model_dir / "hotelops_model.joblib"
    metadata_path = args.model_dir / "training_metadata.json"
    split_path = args.model_dir / "split_indices.json"

    for path in [data_path, model_path, metadata_path, split_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required evaluation file not found: {path}"
            )

    df = pd.read_csv(data_path)

    required_columns = {
        "ticket_description",
        "category",
        "template_id",
    }

    if not required_columns.issubset(df.columns):
        raise ValueError("Dataset is missing required columns.")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    model = joblib.load(model_path)

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    # Verify training and evaluation use compatible scikit-learn versions.
    training_sklearn_version = metadata.get("sklearn_version")

    if training_sklearn_version != sklearn.__version__:
        raise RuntimeError(
            "Scikit-learn version mismatch: "
            f"training used {training_sklearn_version}, "
            f"evaluation uses {sklearn.__version__}."
        )

    print("Scikit-learn version verified:", sklearn.__version__)

    splits = json.loads(
        split_path.read_text(encoding="utf-8")
    )

    test_indices = splits["test"]

    if not test_indices:
        raise ValueError("Test split is empty.")

    if min(test_indices) < 0 or max(test_indices) >= len(df):
        raise ValueError("Test indices are outside the dataset.")

    # Verify the test data has all six categories.
    X_test = df.iloc[test_indices][
        "ticket_description"
    ].astype(str)

    y_test = df.iloc[test_indices][
        "category"
    ].astype(str)

    groups_test = set(
        df.iloc[test_indices]["template_id"].astype(str)
    )

    if sorted(y_test.unique()) != EXPECTED_CATEGORIES:
        raise ValueError(
            "Test dataset does not contain all six expected categories."
        )

    if sorted(model.classes_) != EXPECTED_CATEGORIES:
        raise ValueError(
            "Model classes do not match expected categories."
        )

    # Verify the test groups are separate from training and validation.
    train_groups = set(
        df.iloc[splits["train"]]["template_id"].astype(str)
    )

    validation_groups = set(
        df.iloc[splits["validation"]]["template_id"].astype(str)
    )

    if not train_groups.isdisjoint(groups_test):
        raise ValueError("Training-test template leakage detected.")

    if not validation_groups.isdisjoint(groups_test):
        raise ValueError("Validation-test template leakage detected.")

    # Generate predictions.
    predictions = model.predict(X_test)

    # Calculate overall metrics.
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        labels=EXPECTED_CATEGORIES,
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        labels=EXPECTED_CATEGORIES,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=EXPECTED_CATEGORIES,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_test,
        predictions,
        labels=EXPECTED_CATEGORIES,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=EXPECTED_CATEGORIES,
    )

    result = {
        "model_version": metadata["model_version"],
        "experiment": metadata["experiment"],
        "dataset": data_path.name,
        "test_samples": len(y_test),
        "template_leakage_check": "passed",
        "metrics": {
            "accuracy": float(accuracy),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(macro_f1),
        },
        "per_category_metrics": {
            category: {
                "precision": float(report[category]["precision"]),
                "recall": float(report[category]["recall"]),
                "f1_score": float(report[category]["f1-score"]),
                "support": int(report[category]["support"]),
            }
            for category in EXPECTED_CATEGORIES
        },
        "confusion_matrix": {
            "labels": EXPECTED_CATEGORIES,
            "values": matrix.tolist(),
        },
    }

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = args.output_dir / "evaluation_report.json"

    report_path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    print("=" * 65)
    print("HOTELOPS AI - SAGEMAKER MODEL EVALUATION")
    print("=" * 65)

    print("Model version:", result["model_version"])
    print("Test samples:", result["test_samples"])

    print("\nOverall metrics:")

    for name, value in result["metrics"].items():
        print(f"{name}: {value:.4f}")

    print("\nPer-category metrics:")

    for category, values in result[
        "per_category_metrics"
    ].items():
        print(
            f"{category}: "
            f"Precision={values['precision']:.4f}, "
            f"Recall={values['recall']:.4f}, "
            f"F1={values['f1_score']:.4f}"
        )

    print("\nConfusion matrix:")

    print(
        pd.DataFrame(
            matrix,
            index=EXPECTED_CATEGORIES,
            columns=EXPECTED_CATEGORIES,
        )
    )

    print("\nEvaluation report saved:", report_path.resolve())


if __name__ == "__main__":
    main()
