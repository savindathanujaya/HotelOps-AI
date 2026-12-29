
from pathlib import Path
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


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "synthetic_tickets_v4.csv"
OUTPUT_DIR = BASE_DIR / "ml" / "cloud_pipeline" / "local_output_v2"

MODEL_PATH = OUTPUT_DIR / "hotelops_model.joblib"
METADATA_PATH = OUTPUT_DIR / "training_metadata.json"
SPLIT_PATH = OUTPUT_DIR / "split_indices.json"

REPORT_PATH = OUTPUT_DIR / "evaluation_report.json"


def main():
    print("=" * 65)
    print("HOTELOPS AI - VERSION 2 EVALUATION")
    print("=" * 65)

    df = pd.read_csv(DATA_PATH)

    model = joblib.load(MODEL_PATH)

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    splits = json.loads(
        SPLIT_PATH.read_text(encoding="utf-8")
    )

    if metadata["model_version"] != "hotelops-v4-candidate-002":
        raise ValueError("Unexpected model version.")

    X_test = df["ticket_description"].astype(str).iloc[
        splits["test"]
    ]

    y_test = df["category"].astype(str).iloc[
        splits["test"]
    ]

    predictions = model.predict(X_test)

    labels = sorted(y_test.unique())

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    results = {
        "model_version": metadata["model_version"],
        "test_samples": len(y_test),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(
            precision_score(
                y_test, predictions,
                average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_test, predictions,
                average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_test, predictions,
                average="macro", zero_division=0
            )
        ),
        "per_category": {
            category: {
                "precision": float(report[category]["precision"]),
                "recall": float(report[category]["recall"]),
                "f1": float(report[category]["f1-score"]),
                "support": int(report[category]["support"]),
            }
            for category in labels
        },
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=labels,
        ).tolist(),
        "labels": labels,
    }

    REPORT_PATH.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )

    print("Model version:", results["model_version"])
    print("Test samples:", results["test_samples"])

    print("\nOverall metrics:")

    for metric in (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    ):
        print(f"{metric}: {results[metric]:.4f}")

    print("\nPer-category results:")

    for category, values in results["per_category"].items():
        print(
            f"{category}: "
            f"Precision={values['precision']:.4f}, "
            f"Recall={values['recall']:.4f}, "
            f"F1={values['f1']:.4f}"
        )

    print("\nConfusion matrix:")
    print(results["labels"])
    for row in results["confusion_matrix"]:
        print(row)

    print("\nReport saved:", REPORT_PATH.resolve())


if __name__ == "__main__":
    main()
