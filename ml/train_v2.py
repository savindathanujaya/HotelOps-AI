
from pathlib import Path
import json
from datetime import datetime, timezone

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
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

DATA_PATH = Path("data/synthetic_tickets_v2_clean.csv")
MODEL_PATH = Path("models/hotel_ticket_classifier_v2.joblib")
METRICS_PATH = Path("models/metrics_v2.json")

RANDOM_STATE = 42

df = pd.read_csv(DATA_PATH)

X = df["ticket_description"].astype(str)
y = df["category"].astype(str)

print("=" * 60)
print("HOTELOPS AI - V2 MODEL TRAINING")
print("=" * 60)

print("Dataset size:", len(df))
print("Categories:", y.nunique())

# 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

# Split remaining 30% equally into validation and test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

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

# Validation evaluation
val_predictions = model.predict(X_val)

print("\n" + "=" * 60)
print("VALIDATION RESULTS")
print("=" * 60)

print("Accuracy:", round(accuracy_score(y_val, val_predictions), 4))
print(
    "Macro F1:",
    round(f1_score(y_val, val_predictions, average="macro"), 4)
)

# Final test evaluation
test_predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(
    y_test, test_predictions, average="macro", zero_division=0
)
recall = recall_score(
    y_test, test_predictions, average="macro", zero_division=0
)
macro_f1 = f1_score(
    y_test, test_predictions, average="macro", zero_division=0
)

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Macro F1:  {macro_f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, test_predictions, zero_division=0))

labels = sorted(y.unique())

print("\nConfusion Matrix:")
print(pd.DataFrame(
    confusion_matrix(y_test, test_predictions, labels=labels),
    index=labels,
    columns=labels
))

# Save model
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)

metrics = {
    "dataset": str(DATA_PATH),
    "dataset_size": len(df),
    "train_size": len(X_train),
    "validation_size": len(X_val),
    "test_size": len(X_test),
    "random_state": RANDOM_STATE,
    "accuracy": accuracy,
    "macro_precision": precision,
    "macro_recall": recall,
    "macro_f1": macro_f1,
    "categories": labels,
    "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
    "note": "Synthetic dataset; results are preliminary."
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

print("\n" + "=" * 60)
print("V2 TRAINING COMPLETED")
print("=" * 60)
print("Model saved:", MODEL_PATH.resolve())
print("Metrics saved:", METRICS_PATH.resolve())
