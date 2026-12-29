
from pathlib import Path
import json

import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

DATA_PATH = Path("data/synthetic_tickets_v4.csv")
OUTPUT_PATH = Path("models/metrics_v4_cv.json")

RANDOM_STATE = 42
N_SPLITS = 5

df = pd.read_csv(DATA_PATH)

X = df["ticket_description"].astype(str)
y = df["category"].astype(str)
groups = df["template_id"].astype(str)

splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

results = []

print("=" * 65)
print("HOTELOPS AI - V4 FIVE-FOLD GROUP CROSS-VALIDATION")
print("=" * 65)

for fold, (train_idx, test_idx) in enumerate(
    splitter.split(X, y, groups), start=1
):
    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    assert train_groups.isdisjoint(test_groups)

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

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    results.append({
        "fold": fold,
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
        "train_samples": len(train_idx),
        "test_samples": len(test_idx),
        "train_template_groups": len(train_groups),
        "test_template_groups": len(test_groups),
        "leakage_check": "passed"
    })

    print(f"\nFold {fold}")
    print("Training samples:", len(train_idx))
    print("Testing samples:", len(test_idx))
    print("Training templates:", len(train_groups))
    print("Testing templates:", len(test_groups))
    print("Accuracy:", f"{accuracy:.4f}")
    print("Macro F1:", f"{macro_f1:.4f}")
    print("Template leakage check: PASSED")

results_df = pd.DataFrame(results)

metric_columns = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1"
]

summary = {}

print("\n" + "=" * 65)
print("CROSS-VALIDATION SUMMARY")
print("=" * 65)

for metric in metric_columns:
    mean_value = results_df[metric].mean()
    std_value = results_df[metric].std(ddof=1)

    summary[metric] = {
        "mean": float(mean_value),
        "std": float(std_value)
    }

    print(f"{metric}: {mean_value:.4f} ± {std_value:.4f}")

output = {
    "experiment": "V4_5_fold_stratified_group_cv",
    "dataset": str(DATA_PATH),
    "dataset_size": len(df),
    "unique_template_groups": int(groups.nunique()),
    "n_splits": N_SPLITS,
    "random_state": RANDOM_STATE,
    "fold_results": results,
    "summary": summary,
    "note": "Synthetic dataset; group-separated cross-validation."
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(output, file, indent=4)

print("\nResults saved:", OUTPUT_PATH.resolve())
print("\nCross-validation completed.")
