import pandas as pd
import os
import numpy as np

# ============================================================
# STEP 2: CLEAN THE AMR LABELS
# File: BVBRC_genome_amr_May31.csv
# Output: data/processed/amr_labels_clean.csv
# ============================================================

RAW_PATH = r"data\ecoli_7000_amr\dataset_analysis\data\dataset_analysis\BVBRC_genome_amr_May31.csv"
OUT_DIR = r"data\processed"
OUT_PATH = os.path.join(OUT_DIR, "amr_labels_clean.csv")

os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 70)
print("STEP 2: CLEAN THE AMR LABELS")
print("=" * 70)

# -----------------------------------------------------------
# 1. Load raw data and keep only key columns
# -----------------------------------------------------------
df = pd.read_csv(RAW_PATH, low_memory=False)
key_cols = ["Genome Name", "Antibiotic", "Resistant Phenotype"]
dfk = df[key_cols].copy()

print(f"\n[1] Raw load: {len(dfk):,} rows, {dfk['Genome Name'].nunique():,} unique strains, "
      f"{dfk['Antibiotic'].nunique():,} unique antibiotics")

# -----------------------------------------------------------
# 2. Standardize text
#    - Antibiotic: lower-case, strip whitespace incl. \xa0
#    - Genome Name: strip whitespace
# -----------------------------------------------------------
dfk["Antibiotic"] = dfk["Antibiotic"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True).str.lower()
dfk["Genome Name"] = dfk["Genome Name"].astype(str).str.strip()

print(f"\n[2] After text standardization:")
print(f"    Unique antibiotics: {dfk['Antibiotic'].nunique():,} (was 92)")

# -----------------------------------------------------------
# 3. Remove exact duplicate rows (same strain + antibiotic + phenotype)
# -----------------------------------------------------------
before_dedup = len(dfk)
dfk = dfk.drop_duplicates(subset=key_cols, keep="first")
after_dedup = len(dfk)
print(f"\n[3] Removed exact duplicates: {before_dedup - after_dedup:,} rows dropped "
      f"({after_dedup:,} remain)")

# -----------------------------------------------------------
# 4. Standardize phenotype values and keep only Resistant vs Susceptible
#    Decision rules (documented):
#      - "resistant"            -> Resistant (1)
#      - "nonsusceptible"       -> Resistant (1)   [only 6 rows; means not susceptible]
#      - "susceptible"          -> Susceptible (0)
#      - "susceptible-dose dependent" -> Susceptible (0) [only 4 rows; treat as susceptible]
#      - "intermediate"         -> DROPPED (neither clearly R nor S; 2,059 rows)
#      - NaN / missing          -> DROPPED (no label; 100,617 rows)
# -----------------------------------------------------------
phen_map = {
    "resistant": "Resistant",
    "nonsusceptible": "Resistant",
    "susceptible": "Susceptible",
    "susceptible-dose dependent": "Susceptible",
}
intermediate_count = (dfk["Resistant Phenotype"].astype(str).str.lower().str.strip() == "intermediate").sum()
nan_count = dfk["Resistant Phenotype"].isna().sum()

dfk["Resistant Phenotype"] = dfk["Resistant Phenotype"].astype(str).str.lower().str.strip().map(phen_map)

# Drop rows where phenotype could not be mapped (Intermediate, NaN, or anything else)
before_phen = len(dfk)
dfk = dfk[dfk["Resistant Phenotype"].notna()]
after_phen = len(dfk)

print(f"\n[4] Phenotype standardization:")
print(f"    Intermediate rows dropped: {intermediate_count:,}")
print(f"    Missing (NaN) rows dropped: {nan_count:,}")
print(f"    Rows kept after phenotype filter: {after_phen:,} (dropped {before_phen - after_phen:,})")
print(f"    Final phenotype distribution:")
print(dfk["Resistant Phenotype"].value_counts().to_string())

# -----------------------------------------------------------
# 5. Handle conflicting labels (same strain + antibiotic, different phenotype)
#    Rule: majority vote. If tied (1 Resistant vs 1 Susceptible), drop the combo.
# -----------------------------------------------------------
conflict_groups = dfk.groupby(["Genome Name", "Antibiotic"])["Resistant Phenotype"].nunique()
n_conflict_combos = int((conflict_groups > 1).sum())
print(f"\n[5] Conflicting strain+antibiotic combos: {n_conflict_combos:,}")

# For each strain+antibiotic group, count Resistant vs Susceptible
grp = dfk.groupby(["Genome Name", "Antibiotic"])["Resistant Phenotype"].agg(
    n_resistant=lambda s: int((s == "Resistant").sum()),
    n_susceptible=lambda s: int((s == "Susceptible").sum()),
    n_rows="size",
).reset_index()

# Decide: majority wins; tie -> drop
grp["label"] = np.where(
    grp["n_resistant"] > grp["n_susceptible"], "Resistant",
    np.where(grp["n_susceptible"] > grp["n_resistant"], "Susceptible", None)
)
grp = grp[grp["label"].notna()]

n_before_conflict = len(dfk)
dfk = grp[["Genome Name", "Antibiotic", "label"]].rename(columns={"label": "Resistant Phenotype"})
print(f"    Rows after conflict resolution: {len(dfk):,} (dropped {n_before_conflict - len(dfk):,})")

# -----------------------------------------------------------
# 6. Final summary
# -----------------------------------------------------------
print(f"\n" + "=" * 70)
print("FINAL CLEANED LABELS SUMMARY")
print("=" * 70)
print(f"Total rows: {len(dfk):,}")
print(f"Unique strains: {dfk['Genome Name'].nunique():,}")
print(f"Unique antibiotics: {dfk['Antibiotic'].nunique():,}")

print(f"\nPhenotype distribution (overall):")
print(dfk["Resistant Phenotype"].value_counts().to_string())

print(f"\nRows per antibiotic (top 20):")
print(dfk["Antibiotic"].value_counts().head(20).to_string())

print(f"\nPhenotype counts per antibiotic (top 20 by total rows):")
top_ab = dfk["Antibiotic"].value_counts().head(20).index
summary = dfk[dfk["Antibiotic"].isin(top_ab)].groupby(["Antibiotic", "Resistant Phenotype"]).size().unstack(fill_value=0)
summary["total"] = summary.sum(axis=1)
summary["resistant_rate"] = (summary.get("Resistant", 0) / summary["total"]).round(3)
print(summary.sort_values("total", ascending=False).to_string())

# Save
dfk.to_csv(OUT_PATH, index=False)
print(f"\nSaved cleaned labels to: {OUT_PATH}")
print(f"File size: {os.path.getsize(OUT_PATH) / 1024 / 1024:.2f} MB")

print("\nDone.")
