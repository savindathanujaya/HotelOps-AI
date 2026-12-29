
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import os

import joblib
import pandas as pd
import sklearn

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


RANDOM_STATE = 42

EXPECTED_CATEGORIES = {
    "Maintenance",
    "Housekeeping",
    "IT Support",
    "Guest Services",
    "Billing",
    "Reservations",
}


def create_model():
    """Create the HotelOps V4 text classification model."""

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
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])


def load_dataset(data_path):
    """Load and validate the synthetic ticket dataset."""

    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    df = pd.read_csv(data_path)

    required_columns = {
        "ticket_description",
        "category",
        "template_id",
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Dataset is missing required columns: "
            f"{required_columns - set(df.columns)}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError(
            "Dataset contains missing values."
        )

    actual_categories = set(
        df["category"].astype(str).unique()
    )

    if actual_categories != EXPECTED_CATEGORIES:
        raise ValueError(
            "Dataset categories do not match "
            "the six expected HotelOps categories."
        )

    return df


def create_group_splits(X, y, groups):
    """Create the nested grouped split used in the V4 experiment."""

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
        raise ValueError(
            "Training-validation template leakage detected."
        )

    if not train_groups.isdisjoint(test_groups):
        raise ValueError(
            "Training-test template leakage detected."
        )

    if not val_groups.isdisjoint(test_groups):
        raise ValueError(
            "Validation-test template leakage detected."
        )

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
    parser = argparse.ArgumentParser(
        description="Train the HotelOps SageMaker candidate."
    )

    parser.add_argument(
        "--model-version",
        type=str,
        default="hotelops-v4-candidate-001",
    )



    args = parser.parse_args()

    if not args.model_version.strip():
        raise ValueError("Model version cannot be empty.")

    # SageMaker supplies these environment variables.
    data_dir = Path(
        os.environ.get(
            "SM_CHANNEL_TRAINING",
            "data",
        )
    )

    output_dir = Path(
        os.environ.get(
            "SM_MODEL_DIR",
            "ml/sagemaker_pipeline/local_output",
        )
    )

    # Find the dataset in the training input channel.
    csv_files = list(data_dir.glob("*.csv"))

    if len(csv_files) != 1:
        raise ValueError(
            "Expected exactly one CSV dataset in the training "
            f"input directory. Found: {len(csv_files)}"
        )

    data_path = csv_files[0]

    print("=" * 65)
    print("HOTELOPS AI - SAGEMAKER TRAINING")
    print("=" * 65)

    print("Dataset:", data_path)
    print("Model version:", args.model_version)

    df = load_dataset(data_path)

    X = df["ticket_description"].astype(str)
    y = df["category"].astype(str)
    groups = df["template_id"].astype(str)

    print("Dataset size:", len(df))
    print("Categories:", sorted(y.unique()))
    print("Template groups:", groups.nunique())

    splits, metadata = create_group_splits(
        X,
        y,
        groups,
    )

    train_idx = splits["train"]
    val_idx = splits["validation"]
    test_idx = splits["test"]

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_val = X.iloc[val_idx]
    y_val = y.iloc[val_idx]

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    print("\nSplit information:")
    print(json.dumps(metadata, indent=4))

    print("\nTraining category distribution:")
    print(y_train.value_counts().sort_index())

    print("\nValidation category distribution:")
    print(y_val.value_counts().sort_index())

    print("\nTest category distribution:")
    print(y_test.value_counts().sort_index())

    print("\nTemplate leakage check: PASSED")

    model = create_model()

    print("\nTraining model...")

    model.fit(X_train, y_train)

    # Validation and test sets are not used for fitting.
    # They are retained for the separate evaluation step.
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = output_dir / "hotelops_model.joblib"

    joblib.dump(model, model_path)

    metadata.update({
        "experiment": "HotelOps_V4_nested_stratified_group_split",
        "model_version": args.model_version,
        "dataset_name": data_path.name,
        "dataset_size": len(df),
        "categories": sorted(y.unique()),
        "random_state": RANDOM_STATE,
        "model_type": "TF-IDF + Logistic Regression",
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "joblib_version": joblib.__version__,
        "training_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_file": model_path.name,

    })

    metadata_path = output_dir / "training_metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    split_path = output_dir / "split_indices.json"

    split_path.write_text(
        json.dumps(
            {
                name: indices.tolist()
                for name, indices in splits.items()
            },
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("SAGEMAKER TRAINING COMPLETED")
    print("=" * 65)

    print("Model saved:", model_path)
    print("Metadata saved:", metadata_path)
    print("Split indices saved:", split_path)


if __name__ == "__main__":
    main()
