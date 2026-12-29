
import json
import joblib
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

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

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "synthetic_tickets.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

X = df["ticket_description"].astype(str)
y = df["category"]

print("=" * 55)
print("HOTEL OPS AI - TICKET CLASSIFICATION")
print("=" * 55)

print(f"Dataset size: {len(df)}")
print(f"Categories: {y.nunique()}")

# 2. Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# 3. Build ML pipeline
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
            random_state=42
        )
    )
])

# 4. Train model
print("\nTraining model...")

model.fit(X_train, y_train)

# 5. Generate predictions
y_pred = model.predict(X_test)

# 6. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)

recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)

f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

print("\n" + "=" * 55)
print("MODEL EVALUATION")
print("=" * 55)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Macro F1:  {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print(pd.DataFrame(
    cm,
    index=labels,
    columns=labels
))

# 7. Save trained model
model_path = MODEL_DIR / "hotel_ticket_classifier.joblib"

joblib.dump(model, model_path)

# 8. Save evaluation metrics
metrics = {
    "model_name": "hotel_ticket_classifier",
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1),
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "categories": sorted(y.unique().tolist()),
    "random_state": 42,
    "test_size": 0.20,
    "created_at": datetime.now(timezone.utc).isoformat()
}

metrics_path = MODEL_DIR / "metrics.json"

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)

print("\n" + "=" * 55)
print("TRAINING COMPLETED")
print("=" * 55)

print(f"Model saved: {model_path}")
print(f"Metrics saved: {metrics_path}")
