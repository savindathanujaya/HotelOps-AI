
from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/synthetic_tickets_v2.csv")

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("HOTELOPS AI - DATASET QUALITY AUDIT")
print("=" * 60)

# Basic information
print("\n1. Dataset overview")
print("Total rows:", len(df))
print("Columns:", list(df.columns))

# Missing values
print("\n2. Missing values")
print(df.isnull().sum())

# Category distribution
print("\n3. Category distribution")
print(df["category"].value_counts())

# Exact duplicate descriptions
print("\n4. Duplicate descriptions")
duplicate_count = df["ticket_description"].duplicated().sum()
print("Exact duplicate descriptions:", duplicate_count)

# Unique descriptions
print("\n5. Unique descriptions")
print("Unique descriptions:", df["ticket_description"].nunique())

# Unique descriptions per category
print("\n6. Unique descriptions per category")
for category, group in df.groupby("category"):
    unique_count = group["ticket_description"].nunique()
    print(f"{category}: {unique_count} unique / {len(group)} total")

# Show examples of repeated descriptions, if any
duplicates = df[
    df["ticket_description"].duplicated(keep=False)
].sort_values("ticket_description")

if not duplicates.empty:
    print("\n7. Examples of duplicate descriptions")
    print(duplicates.head(10).to_string(index=False))
else:
    print("\n7. No exact duplicate descriptions found.")

# Basic validation
print("\n8. Validation checks")

required_columns = {"ticket_description", "category"}
print("Required columns present:", required_columns.issubset(df.columns))
print("Missing descriptions:", df["ticket_description"].isnull().sum())
print("Missing categories:", df["category"].isnull().sum())

print("\nAudit completed.")
