import pandas as pd
import os

path = r"data\ecoli_7000_amr\dataset_analysis\data\dataset_analysis\BVBRC_genome_amr_May31.csv"

print("=" * 60)
print("STEP 1: Inspect labels file")
print("=" * 60)
print("File:", path)
print("File size (MB):", round(os.path.getsize(path) / 1024 / 1024, 2))

# Read just the header first to get columns quickly
df_head = pd.read_csv(path, nrows=0)
print("\n--- COLUMNS ---")
for i, c in enumerate(df_head.columns):
    print(f"{i:3d}: {c}")

# Load full file
print("\nLoading full file (this may take a moment)...")
df = pd.read_csv(path)

print("\n--- SHAPE ---")
print("rows:", df.shape[0], "columns:", df.shape[1])

print("\n--- DTYPES ---")
print(df.dtypes.to_string())

print("\n--- MISSING VALUES PER COLUMN ---")
missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
if len(missing) == 0:
    print("No missing values in any column.")
else:
    print(missing.to_string())
    print("\nMissing % per column (for columns with missing):")
    print((missing / len(df) * 100).round(2).to_string())

print("\n--- FIRST 5 ROWS ---")
print(df.head().to_string())

print("\n--- UNIQUE COUNTS ---")
# guess likely column names
for col in df.columns:
    if 'strain' in col.lower() or 'genome' in col.lower() or 'name' in col.lower() or 'id' in col.lower():
        try:
            print(f"  unique values in '{col}': {df[col].nunique()}")
        except Exception as e:
            pass

# Find antibiotic and phenotype columns by inspecting object columns
print("\n--- OBJECT/CATEGORICAL COLUMNS (unique value samples) ---")
for col in df.columns:
    if df[col].dtype == 'object':
        nun = df[col].nunique()
        print(f"\n  Column '{col}': {nun} unique values")
        print("    sample:", df[col].dropna().astype(str).unique()[:10])

print("\n--- DONE ---")
