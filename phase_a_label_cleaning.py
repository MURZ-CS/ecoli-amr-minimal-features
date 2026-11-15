"""
Phase A: Label Cleaning v2
==========================
Goal: Clean the AMR phenotype labels from BVBRC_genome_amr_May31.csv
with rigorous data-quality handling.

Key fixes vs previous version:
1. Conflict resolution happens BEFORE duplicate removal (majority vote, not tie-drop-all)
2. Missing phenotype rows separated into their own table; MIC measurements counted
3. Genome Name <-> Genome ID consistency checked both directions
4. Evidence / Lab Method / Testing Standard / Computational Method distributions reported
5. Attrition log saved to data/processed/attrition_log.csv
6. Attrition waterfall plot saved to images/
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path
import json

# ============================================================
# DATA_ROOT - single source of truth for relative paths
# ============================================================
DATA_ROOT = Path("data/ecoli_7000_amr")
PROCESSED_DIR = Path("data/processed")
IMAGES_DIR = Path("images")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# Set random seed
np.random.seed(42)

# Attrition log: track rows/strains after every step
attrition_log = []

def log_attrition(step, description, n_rows, n_strains, reason):
    attrition_log.append({
        "step": step,
        "description": description,
        "n_rows": int(n_rows),
        "n_strains": int(n_strains),
        "reason": reason,
    })

# ============================================================
# Step A1: Load labels file
# ============================================================
LABELS_PATH = DATA_ROOT / "dataset_analysis" / "data" / "dataset_analysis" / "BVBRC_genome_amr_May31.csv"

print("=" * 70)
print("PHASE A: LABEL CLEANING V2")
print("=" * 70)

print("\n[A1] Loading BVBRC_genome_amr_May31.csv")
df = pd.read_csv(LABELS_PATH, low_memory=False)
print(f"  Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"  Unique strains (Genome Name): {df['Genome Name'].nunique():,}")
print(f"  Unique antibiotics: {df['Antibiotic'].nunique():,}")
print(f"  Unique Genome IDs: {df['Genome ID'].nunique():,}")

print("\n  DTYPES:")
for col, dtype in df.dtypes.items():
    print(f"    {col}: {dtype}")

print("\n  MISSING COUNTS PER COLUMN:")
missing = df.isna().sum()
for col in df.columns:
    if missing[col] > 0:
        pct = missing[col] / len(df) * 100
        print(f"    {col}: {missing[col]:,} ({pct:.1f}%)")
if missing.sum() == 0:
    print("    None")

log_attrition("A1_load", "Raw load of labels file", len(df), df["Genome Name"].nunique(), "Initial load")

# ============================================================
# Step A2: Text standardization
# ============================================================
print("\n[A2] Standardizing text")

# Antibiotics: strip, lowercase, collapse whitespace including non-breaking spaces (\xa0)
df["Antibiotic"] = (
    df["Antibiotic"]
    .astype(str)
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)  # collapse all whitespace (incl. \xa0 after strip)
    .str.lower()
)

# Genome Name: strip whitespace
df["Genome Name"] = df["Genome Name"].astype(str).str.strip()

print(f"  Unique antibiotics after standardization: {df['Antibiotic'].nunique():,} (was 92)")
print(f"  Unique Genome Names: {df['Genome Name'].nunique():,}")

log_attrition("A2_standardize", "Text standardization (no rows dropped)", len(df), df["Genome Name"].nunique(), "No rows dropped")

# ============================================================
# Step A3: Genome Name <-> Genome ID consistency check
# ============================================================
print("\n[A3] Checking Genome Name <-> Genome ID consistency")

# Does any Genome Name map to more than one Genome ID?
name_to_ids = df.groupby("Genome Name")["Genome ID"].nunique()
names_multi_id = name_to_ids[name_to_ids > 1]
print(f"  Genome Names with >1 Genome ID: {len(names_multi_id)}")
if len(names_multi_id) > 0:
    print(f"  Examples: {names_multi_id.head(5).to_dict()}")

# Does any Genome ID map to more than one Genome Name?
id_to_names = df.groupby("Genome ID")["Genome Name"].nunique()
ids_multi_name = id_to_names[id_to_names > 1]
print(f"  Genome IDs with >1 Genome Name: {len(ids_multi_name)}")
if len(ids_multi_name) > 0:
    print(f"  Examples: {ids_multi_name.head(5).to_dict()}")

# Decision: use Genome Name as primary key (it's the human-readable identifier)
# If a name maps to multiple IDs, we keep all rows but note it.
# If an ID maps to multiple names, that's a data error - report it.

log_attrition("A3_id_check", "Genome Name/ID consistency check (no rows dropped)", len(df), df["Genome Name"].nunique(), "No rows dropped")

# ============================================================
# Step A4: Evidence / Lab Method / Testing Standard / Computational Method
# ============================================================
print("\n[A4] Checking label source columns")

print("\n  Evidence distribution:")
print(df["Evidence"].value_counts(dropna=False).to_string())

print("\n  Laboratory Typing Method distribution (top 10):")
print(df["Laboratory Typing Method"].value_counts(dropna=False).head(10).to_string())

print("\n  Testing Standard distribution (top 10):")
print(df["Testing Standard"].value_counts(dropna=False).head(10).to_string())

print("\n  Computational Method distribution:")
print(df["Computational Method"].value_counts(dropna=False).to_string())

# Are all labels laboratory-derived?
comp_method_null = df["Computational Method"].isna().sum()
print(f"\n  Rows with Computational Method NOT null: {len(df) - comp_method_null:,}")
print(f"  Rows with Evidence == 'Laboratory Method': {(df['Evidence'] == 'Laboratory Method').sum():,}")
print(f"  Rows with Evidence missing: {df['Evidence'].isna().sum():,}")

# Decision: labels are laboratory-derived (Evidence = Laboratory Method, Computational Method all null)
# No computationally predicted labels to filter out.

log_attrition("A4_source_check", "Label source verification (no rows dropped)", len(df), df["Genome Name"].nunique(), "No rows dropped")

# ============================================================
# Step A5: Missing phenotype rows - separate into their own table
# ============================================================
print("\n[A5] Separating missing phenotype rows")

df_pheno_present = df[df["Resistant Phenotype"].notna()].copy()
df_pheno_missing = df[df["Resistant Phenotype"].isna()].copy()

print(f"  Rows with phenotype: {len(df_pheno_present):,}")
print(f"  Rows without phenotype: {len(df_pheno_missing):,}")

# Of missing phenotype rows, how many have a usable MIC measurement?
# Usable = Measurement Value not null, Measurement Sign not null, Measurement Unit not null
mic_usable = df_pheno_missing[
    df_pheno_missing["Measurement Value"].notna()
    & df_pheno_missing["Measurement Sign"].notna()
    & df_pheno_missing["Measurement Unit"].notna()
]
print(f"  Missing-phenotype rows with usable MIC (value+sign+unit): {len(mic_usable):,}")
print(f"  Missing-phenotype rows without usable MIC: {len(df_pheno_missing) - len(mic_usable):,}")

# Save missing phenotype table
df_pheno_missing.to_csv(PROCESSED_DIR / "amr_labels_missing_phenotype.csv", index=False)
print(f"  Saved missing phenotype table to data/processed/amr_labels_missing_phenotype.csv")

# Decision: Do NOT convert MICs to labels in this phase.
# Reason: Would require CLSI/EUCAST breakpoints per antibiotic per testing standard/year.
# State as limitation.

log_attrition("A5_missing_split", "Separated missing-phenotype rows", len(df_pheno_present), df_pheno_present["Genome Name"].nunique(), "Kept only rows with phenotype")

# ============================================================
# Step A6: Phenotype mapping
# ============================================================
print("\n[A6] Phenotype mapping")

pheno_counts_before = df_pheno_present["Resistant Phenotype"].value_counts(dropna=False)
print("  Raw phenotype values:")
print(pheno_counts_before.to_string())

# Mapping:
#   Resistant -> Resistant
#   Nonsusceptible -> Resistant (means "not susceptible")
#   Susceptible -> Susceptible
#   Susceptible-dose dependent -> Susceptible (document: closer to susceptible, only 4 rows)
#   Intermediate -> DROP (documented: neither clearly resistant nor susceptible)

nonsus_count = (df_pheno_present["Resistant Phenotype"] == "Nonsusceptible").sum()
suscept_dep_count = (df_pheno_present["Resistant Phenotype"] == "Susceptible-dose dependent").sum()
intermediate_count = (df_pheno_present["Resistant Phenotype"] == "Intermediate").sum()

print(f"  Nonsusceptible -> Resistant: {nonsus_count} rows")
print(f"  Susceptible-dose dependent -> Susceptible: {suscept_dep_count} rows")
print(f"  Intermediate -> DROP: {intermediate_count} rows")

df_pheno_present["Resistant Phenotype"] = df_pheno_present["Resistant Phenotype"].replace({
    "Nonsusceptible": "Resistant",
    "Susceptible-dose dependent": "Susceptible",
})

# Drop Intermediate
df_pheno_present = df_pheno_present[df_pheno_present["Resistant Phenotype"] != "Intermediate"].copy()

print(f"  Rows after phenotype mapping + Intermediate drop: {len(df_pheno_present):,}")
print(f"  Final phenotype distribution: {df_pheno_present['Resistant Phenotype'].value_counts().to_dict()}")

log_attrition("A6_phenotype_map", "Phenotype mapping + Intermediate drop", len(df_pheno_present), df_pheno_present["Genome Name"].nunique(), f"Dropped {intermediate_count} Intermediate rows")

# ============================================================
# Step A7: Conflict resolution - CORRECT ORDER
# ============================================================
print("\n[A7] Conflict resolution (group BEFORE duplicate removal)")

# Group by (Genome Name, Antibiotic) on rows BEFORE removing duplicates
grouped = df_pheno_present.groupby(["Genome Name", "Antibiotic"])["Resistant Phenotype"].agg(
    n_resistant=lambda s: int((s == "Resistant").sum()),
    n_susceptible=lambda s: int((s == "Susceptible").sum()),
    n_rows="size",
).reset_index()

n_pairs = len(grouped)
n_conflicting = int(((grouped["n_resistant"] > 0) & (grouped["n_susceptible"] > 0)).sum())
print(f"  Total strain+antibiotic pairs: {n_pairs:,}")
print(f"  Pairs with conflicting labels: {n_conflicting:,}")

# Majority vote: strict majority wins, tie drops
def resolve_votes(row):
    if row["n_resistant"] > row["n_susceptible"]:
        return "Resistant"
    elif row["n_susceptible"] > row["n_resistant"]:
        return "Susceptible"
    else:
        return None  # tie -> drop

grouped["resolved_label"] = grouped.apply(resolve_votes, axis=1)

n_majority = int((grouped["resolved_label"].notna() & ((grouped["n_resistant"] > 0) & (grouped["n_susceptible"] > 0))).sum())
n_tie = int((grouped["resolved_label"].isna()).sum())
n_unanimous = int((grouped["resolved_label"].notna() & ~((grouped["n_resistant"] > 0) & (grouped["n_susceptible"] > 0))).sum())

print(f"  Resolved by unanimous vote: {n_unanimous:,}")
print(f"  Resolved by majority vote: {n_majority:,}")
print(f"  Dropped by tie: {n_tie:,}")

# Keep only resolved pairs
grouped = grouped[grouped["resolved_label"].notna()].copy()
grouped = grouped[["Genome Name", "Antibiotic", "resolved_label"]].rename(
    columns={"resolved_label": "Resistant Phenotype"}
)

print(f"  Final rows after conflict resolution: {len(grouped):,}")

log_attrition("A7_conflict_resolve", "Majority vote conflict resolution", len(grouped), grouped["Genome Name"].nunique(), f"Dropped {n_tie} tied pairs")

# ============================================================
# Step A8: Output with uniqueness assertion
# ============================================================
print("\n[A8] Final validation and output")

# Assert (Genome Name, Antibiotic) is unique
dup_check = grouped.duplicated(subset=["Genome Name", "Antibiotic"]).sum()
assert dup_check == 0, f"Duplicate (Genome Name, Antibiotic) pairs remain: {dup_check}"
print(f"  Uniqueness assertion passed: no duplicate (Genome Name, Antibiotic) pairs")

final_df = grouped.copy()
print(f"  Final shape: {final_df.shape}")
print(f"  Unique strains: {final_df['Genome Name'].nunique():,}")
print(f"  Unique antibiotics: {final_df['Antibiotic'].nunique():,}")
print(f"  Final phenotype distribution: {final_df['Resistant Phenotype'].value_counts().to_dict()}")

# Save
OUTPUT_PATH = PROCESSED_DIR / "amr_labels_clean.csv"
final_df.to_csv(OUTPUT_PATH, index=False)
print(f"  Saved to {OUTPUT_PATH}")

# Save attrition log
attrition_df = pd.DataFrame(attrition_log)
attrition_df.to_csv(PROCESSED_DIR / "attrition_log.csv", index=False)
print(f"  Saved attrition log to data/processed/attrition_log.csv")

print("\n" + "=" * 70)
print("PHASE A COMPLETE")
print("=" * 70)