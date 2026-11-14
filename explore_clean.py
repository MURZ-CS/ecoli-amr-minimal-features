import pandas as pd
import re

path = r"data\ecoli_7000_amr\dataset_analysis\data\dataset_analysis\BVBRC_genome_amr_May31.csv"

print("=" * 70)
print("STEP 2: CLEAN THE LABELS - exploratory check before cleaning")
print("=" * 70)

df = pd.read_csv(path, low_memory=False)

# --- 1. Select key columns ---
key_cols = ["Genome Name", "Antibiotic", "Resistant Phenotype"]
dfk = df[key_cols].copy()
print(f"\nRows before any cleaning: {len(dfk):,}")
print(f"Unique strains: {dfk['Genome Name'].nunique():,}")
print(f"Unique antibiotics: {dfk['Antibiotic'].nunique():,}")

# --- 2. Check antibiotic name inconsistencies (case/spacing) ---
print("\n--- Antibiotic names: checking for case/spacing duplicates ---")
ab_lower = dfk["Antibiotic"].str.lower().str.strip()
ab_dupes = ab_lower[ab_lower.duplicated(keep=False)].unique()
print(f"Number of distinct antibiotics after lower()+strip(): {ab_lower.nunique():,}")
print(f"Original unique count: {dfk['Antibiotic'].nunique():,}")
if ab_lower.nunique() < dfk["Antibiotic"].nunique():
    print("=> There ARE case/spacing inconsistencies to fix.")
    # show examples
    mapping = {}
    for ab in dfk["Antibiotic"].unique():
        lk = ab.lower().strip()
        mapping.setdefault(lk, set()).add(ab)
    for lk, variants in sorted(mapping.items()):
        if len(variants) > 1:
            print(f"   '{lk}' <- {sorted(variants)}")
else:
    print("=> No case/spacing inconsistencies found.")

# --- 3. Check phenotype value inconsistencies ---
print("\n--- Resistant Phenotype: raw unique values ---")
print(dfk["Resistant Phenotype"].value_counts(dropna=False).to_string())

# --- 4. Missing values in key fields ---
print("\n--- Missing values in key fields ---")
for c in key_cols:
    print(f"  {c}: {dfk[c].isna().sum():,} missing ({dfk[c].isna().mean()*100:.1f}%)")

# --- 5. Exact duplicate rows ---
print("\n--- Exact duplicate rows (all 3 key cols identical) ---")
n_dupes = dfk.duplicated(subset=key_cols, keep=False).sum()
print(f"  Rows involved in exact duplicates: {n_dupes:,}")
print(f"  Unique duplicate combinations: {dfk.duplicated(subset=key_cols, keep=False).sum() - dfk.duplicated(subset=key_cols).sum():,}")
dup_example = dfk[dfk.duplicated(subset=key_cols, keep=False)].sort_values(key_cols)
if len(dup_example) > 0:
    print("  Example duplicate groups:")
    print(dup_example.head(10).to_string())

# --- 6. Conflicting labels (same strain+antibiotic, different phenotype) ---
print("\n--- Conflicting labels (same strain + antibiotic, different phenotype) ---")
conflict = dfk[dfk["Resistant Phenotype"].notna()].groupby(["Genome Name", "Antibiotic"])["Resistant Phenotype"].nunique()
conflicting_groups = conflict[conflict > 1]
print(f"  Strain+antibiotic combos with conflicting phenotypes: {len(conflicting_groups):,}")
if len(conflicting_groups) > 0:
    print("  Examples:")
    for (strain, ab), _ in list(conflicting_groups.items())[:5]:
        sub = dfk[(dfk["Genome Name"] == strain) & (dfk["Antibiotic"] == ab)]
        print(f"    {strain} | {ab} -> {sub['Resistant Phenotype'].tolist()}")

print("\nDone exploratory check.")
