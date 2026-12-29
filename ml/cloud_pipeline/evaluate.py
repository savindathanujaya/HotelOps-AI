
from pathlib import Path
import argparse
import json

import joblib
import pandas as pd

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
        description="Evaluate the HotelOps ML candidate."
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/synthetic_tickets_v4.csv"),
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("ml/cloud_pipeline/local_output"),
    )

    args = parser.parse_args()

    model_path = args.model_dir / "hotelops_model.joblib"
    metadata_path = args.model_dir / "training_metadata.json"
    split_path = args.model_dir / "split_indices.json"

    if not model_path.exists():
        raise FileNotFoundError("Trained model not found.")

    if not metadata_path.exists():
        raise FileNotFoundError("Training metadata not found.")

    if not split_path.exists():
        raise FileNotFoundError("Split indices not found.")

    df = pd.read_csv(args.data)

    model = joblib.load(model_path)

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    splits = json.loads(
        split_path.read_text(encoding="utf-8")
    )

    test_indices = splits["test"]

    X_test = df.iloc[test_indices][
        "ticket_description"
    ].astype(str)

    y_test = df.iloc[test_indices][
        "category"
    ].astype(str)

    # Verify that the expected six categories exist.
    if sorted(y_test.unique()) != EXPECTED_CATEGORIES:
        raise ValueError(
            "Test dataset does not contain all six expected categories."
        )

    # Verify that the model contains the expected categories.
    if sorted(model.classes_) != EXPECTED_CATEGORIES:
        raise ValueError(
            "Model classes do not match expected HotelOps categories."
        )

    # Generate predictions.
    predictions = model.predict(X_test)

    # Calculate metrics.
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

    # Build evaluation report.
    result = {
        "model_version": metadata["model_version"],
        "experiment": metadata["experiment"],
        "dataset": metadata["dataset_path"],
        "test_samples": len(y_test),
        "template_leakage_check": metadata[
            "template_leakage_check"
        ],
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

    report_path = args.model_dir / "evaluation_report.json"

    report_path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    print("=" * 65)
    print("HOTELOPS AI - CLOUD PIPELINE EVALUATION")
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
    print(pd.DataFrame(
        matrix,
        index=EXPECTED_CATEGORIES,
        columns=EXPECTED_CATEGORIES,
    ))

    print("\nEvaluation report saved:", report_path.resolve())


if __name__ == "__main__":
    main()
