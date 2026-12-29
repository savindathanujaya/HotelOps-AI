
from pathlib import Path
import pandas as pd

PATH = Path("data/synthetic_tickets_v4.csv")

df = pd.read_csv(PATH)

print("=" * 60)
print("HOTELOPS AI - V4 DATASET AUDIT")
print("=" * 60)

required = {"ticket_description", "category", "template_id"}

print("\n1. Required columns")
print("Present:", required.issubset(df.columns))

if not required.issubset(df.columns):
    raise ValueError("Required columns are missing.")

print("\n2. Dataset size")
print("Rows:", len(df))
print("Unique descriptions:", df["ticket_description"].nunique())
print("Unique templates:", df["template_id"].nunique())

print("\n3. Missing values")
print(df[list(required)].isnull().sum())

print("\n4. Exact duplicate descriptions")
print(df["ticket_description"].duplicated().sum())

print("\n5. Category distribution")
print(df["category"].value_counts().sort_index())

print("\n6. Templates per category")
print(df.groupby("category")["template_id"].nunique().sort_index())

print("\n7. Examples per template")
print(df.groupby("template_id").size().value_counts().sort_index())

print("\n8. Templates assigned to multiple categories")
category_counts = df.groupby("template_id")["category"].nunique()
print("Problematic templates:", (category_counts > 1).sum())

print("\n9. Description length")
lengths = df["ticket_description"].str.split().str.len()
print(lengths.describe())

print("\n10. Sample descriptions by category")
for category, group in df.groupby("category"):
    print(f"\n{category}:")
    for description in group["ticket_description"].head(3):
        print("-", description)

print("\nAudit completed.")
