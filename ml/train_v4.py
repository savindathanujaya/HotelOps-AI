
from pathlib import Path
import json
from datetime import datetime, timezone

import joblib
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path("data/synthetic_tickets_v4.csv")
MODEL_PATH = Path("models/hotel_ticket_classifier_v4.joblib")
METRICS_PATH = Path("models/metrics_v4.json")

RANDOM_STATE = 42

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

required_columns = {
    "ticket_description",
    "category",
    "template_id"
}

if not required_columns.issubset(df.columns):
    raise ValueError("Dataset is missing required columns.")

if df[list(required_columns)].isnull().any().any():
    raise ValueError("Dataset contains missing values.")

X = df["ticket_description"].astype(str)
y = df["category"].astype(str)
groups = df["template_id"].astype(str)

labels = sorted(y.unique())

print("=" * 65)
print("HOTELOPS AI - V4 TEMPLATE-INDEPENDENT TRAINING")
print("=" * 65)

print("Dataset size:", len(df))
print("Categories:", len(labels))
print("Template groups:", groups.nunique())

# --------------------------------------------------
# OUTER SPLIT: 80% DEVELOPMENT, 20% TEST
# --------------------------------------------------

outer_split = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

development_idx, test_idx = next(
    outer_split.split(X, y, groups)
)

X_dev = X.iloc[development_idx]
y_dev = y.iloc[development_idx]
groups_dev = groups.iloc[development_idx]

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]
groups_test = groups.iloc[test_idx]

# --------------------------------------------------
# INNER SPLIT: 75% TRAIN, 25% VALIDATION
# --------------------------------------------------

inner_split = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_idx, val_idx = next(
    inner_split.split(X_dev, y_dev, groups_dev)
)

X_train = X_dev.iloc[train_idx]
y_train = y_dev.iloc[train_idx]
groups_train = groups_dev.iloc[train_idx]

X_val = X_dev.iloc[val_idx]
y_val = y_dev.iloc[val_idx]
groups_val = groups_dev.iloc[val_idx]

# --------------------------------------------------
# VERIFY TEMPLATE SEPARATION
# --------------------------------------------------

train_groups = set(groups_train)
val_groups = set(groups_val)
test_groups = set(groups_test)

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

print("\n" + "=" * 65)
print("DATA SPLIT")
print("=" * 65)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

print("\nTemplate groups:")
print("Training:", len(train_groups))
print("Validation:", len(val_groups))
print("Testing:", len(test_groups))

print("\nTemplate leakage check: PASSED")

for name, split_labels in [
    ("Training", y_train),
    ("Validation", y_val),
    ("Testing", y_test)
]:
    print(f"\n{name} category distribution:")
    print(split_labels.value_counts().sort_index())

# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )
])

print("\nTraining model...")
model.fit(X_train, y_train)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

val_predictions = model.predict(X_val)

val_accuracy = accuracy_score(y_val, val_predictions)
val_macro_f1 = f1_score(
    y_val,
    val_predictions,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 65)
print("VALIDATION RESULTS")
print("=" * 65)

print(f"Accuracy: {val_accuracy:.4f}")
print(f"Macro F1: {val_macro_f1:.4f}")

# --------------------------------------------------
# FINAL TEST
# --------------------------------------------------

test_predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, test_predictions)

precision = precision_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 65)
print("FINAL TEST RESULTS - UNSEEN TEMPLATES")
print("=" * 65)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Macro F1:  {macro_f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    labels=labels,
    zero_division=0
))

print("\nConfusion Matrix:")
print(pd.DataFrame(
    confusion_matrix(
        y_test,
        test_predictions,
        labels=labels
    ),
    index=labels,
    columns=labels
))

# --------------------------------------------------
# SAVE MODEL AND METRICS
# --------------------------------------------------

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

metrics = {
    "experiment": "V4_stratified_group_split",
    "dataset": str(DATA_PATH),
    "dataset_size": len(df),
    "train_size": len(X_train),
    "validation_size": len(X_val),
    "test_size": len(X_test),
    "train_template_groups": len(train_groups),
    "validation_template_groups": len(val_groups),
    "test_template_groups": len(test_groups),
    "template_leakage_check": "passed",
    "random_state": RANDOM_STATE,
    "validation_accuracy": val_accuracy,
    "validation_macro_f1": val_macro_f1,
    "test_accuracy": accuracy,
    "test_macro_precision": precision,
    "test_macro_recall": recall,
    "test_macro_f1": macro_f1,
    "categories": labels,
    "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
    "note": "Synthetic dataset; template-independent evaluation."
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

print("\n" + "=" * 65)
print("V4 TRAINING COMPLETED")
print("=" * 65)

print("Model saved:", MODEL_PATH.resolve())
print("Metrics saved:", METRICS_PATH.resolve())
