
from pathlib import Path
import pandas as pd

INPUT_PATH = Path("data/synthetic_tickets_v2.csv")
OUTPUT_PATH = Path("data/synthetic_tickets_v2_clean.csv")

df = pd.read_csv(INPUT_PATH)

before = len(df)

# Remove leading/trailing whitespace
df["ticket_description"] = (
    df["ticket_description"].astype(str).str.strip()
)

# Remove empty descriptions
df = df[df["ticket_description"].ne("")]

# Remove exact duplicate descriptions
df = df.drop_duplicates(
    subset=["ticket_description"],
    keep="first"
).reset_index(drop=True)

df.to_csv(OUTPUT_PATH, index=False)

print("=" * 55)
print("HOTEL OPS AI - DATASET CLEANING")
print("=" * 55)

print("Original rows:", before)
print("Rows after cleaning:", len(df))
print("Removed rows:", before - len(df))

print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nUnique descriptions:", df["ticket_description"].nunique())
print("Remaining duplicates:", df["ticket_description"].duplicated().sum())

print("\nSaved to:", OUTPUT_PATH.resolve())
