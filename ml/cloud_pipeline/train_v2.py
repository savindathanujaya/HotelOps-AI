
from pathlib import Path
import argparse
import json
from datetime import datetime, timezone

import joblib
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


RANDOM_STATE = 42
MODEL_VERSION = "hotelops-v4-candidate-002"

EXPECTED_CATEGORIES = {
    "Maintenance",
    "Housekeeping",
    "IT Support",
    "Guest Services",
    "Billing",
    "Reservations",
}


def create_model():
    """Version 2: controlled Logistic Regression experiment."""

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                C=0.5,  # Version 2 experiment: stronger regularisation
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])


def load_dataset(data_path):
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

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

    if df.empty:
        raise ValueError("Dataset is empty.")

    if set(df["category"].astype(str).unique()) != EXPECTED_CATEGORIES:
        raise ValueError("Unexpected category set.")

    return df


def create_group_splits(X, y, groups):
    """Use exactly the same nested grouped split as Version 1."""

    outer_split = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    development_idx, test_idx = next(
        outer_split.split(X, y, groups)
    )

    X_dev = X.iloc[development_idx]
    y_dev = y.iloc[development_idx]
    groups_dev = groups.iloc[development_idx]

    inner_split = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    train_idx, val_idx = next(
        inner_split.split(X_dev, y_dev, groups_dev)
    )

    train_groups = set(groups_dev.iloc[train_idx])
    val_groups = set(groups_dev.iloc[val_idx])
    test_groups = set(groups.iloc[test_idx])

    if not train_groups.isdisjoint(val_groups):
        raise ValueError("Training-validation template leakage.")

    if not train_groups.isdisjoint(test_groups):
        raise ValueError("Training-test template leakage.")

    if not val_groups.isdisjoint(test_groups):
        raise ValueError("Validation-test template leakage.")

    splits = {
        "train": development_idx[train_idx],
        "validation": development_idx[val_idx],
        "test": test_idx,
    }

    metadata = {
        "train_samples": len(splits["train"]),
        "validation_samples": len(splits["validation"]),
        "test_samples": len(splits["test"]),
        "train_template_groups": len(train_groups),
        "validation_template_groups": len(val_groups),
        "test_template_groups": len(test_groups),
        "template_leakage_check": "passed",
    }

    return splits, metadata


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/synthetic_tickets_v4.csv"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "ml/cloud_pipeline/local_output_v2"
        ),
    )

    args = parser.parse_args()

    print("=" * 65)
    print("HOTELOPS AI - VERSION 2 TRAINING")
    print("=" * 65)

    df = load_dataset(args.data)

    X = df["ticket_description"].astype(str)
    y = df["category"].astype(str)
    groups = df["template_id"].astype(str)

    splits, metadata = create_group_splits(X, y, groups)

    X_train = X.iloc[splits["train"]]
    y_train = y.iloc[splits["train"]]

    print("Dataset size:", len(df))
    print("Training samples:", len(X_train))
    print("Validation samples:", len(splits["validation"]))
    print("Test samples:", len(splits["test"]))
    print("Template leakage check:", metadata["template_leakage_check"])

    model = create_model()

    print("\nTraining Version 2 model...")
    print("Logistic Regression C = 0.5")

    model.fit(X_train, y_train)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_path = args.output_dir / "hotelops_model.joblib"
    joblib.dump(model, model_path)

    metadata.update({
        "experiment": "HotelOps_V4_regularisation_experiment",
        "model_version": MODEL_VERSION,
        "dataset_path": str(args.data),
        "dataset_size": len(df),
        "categories": sorted(y.unique()),
        "random_state": RANDOM_STATE,
        "model_type": "TF-IDF + Logistic Regression",
        "logistic_regression_C": 0.5,
        "tfidf_ngram_range": [1, 2],
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "model_file": model_path.name,
    })

    (args.output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    (args.output_dir / "split_indices.json").write_text(
        json.dumps(
            {
                name: indices.tolist()
                for name, indices in splits.items()
            },
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\nVersion 2 training completed.")
    print("Model saved:", model_path.resolve())


if __name__ == "__main__":
    main()
