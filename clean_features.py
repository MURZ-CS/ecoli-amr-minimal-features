import pandas as pd
import numpy as np
import os

# ============================================================
# STEP 6: CLEAN THE FEATURES
# ============================================================

MATRIX_PATH = r"data\processed\trimethoprim_feature_matrix.csv"
OUT_DIR = r"data\processed"
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 70)
print("STEP 6: CLEAN THE FEATURES")
print("=" * 70)

df = pd.read_csv(MATRIX_PATH, index_col=0)
feature_cols = [c for c in df.columns if c != "resistant"]
target = "resistant"

print(f"\n[START] Shape: {df.shape}  ({df.shape[0]} strains, {len(feature_cols)} variants + target)")

# --- 1. Missing data analysis per variant ---
missing_frac = df[feature_cols].isna().mean()
print(f"\n[1] Missingness per variant:")
print(f"   Variants with 0% missing:   {(missing_frac == 0).sum()}")
print(f"   Variants with <50% missing: {(missing_frac < 0.5).sum()}")
print(f"   Variants with >=50% missing: {(missing_frac >= 0.5).sum()}")
print(f"   Missingness range: {missing_frac.min():.3f} - {missing_frac.max():.3f}")

# --- 2. Missing data per strain ---
missing_per_strain = df[feature_cols].isna().sum(axis=1) / len(feature_cols)
print(f"\n[2] Missingness per strain:")
print(f"   Strains with <20% missing:  {(missing_per_strain < 0.2).sum()}")
print(f"   Strains with >=20% missing: {(missing_per_strain >= 0.2).sum()}")
print(f"   Missingness range: {missing_per_strain.min():.3f} - {missing_per_strain.max():.3f}")

# --- 3. DECISION on missing values ---
# Since VCF only stores variant sites, './.' at a variant position means
# the strain was not called as carrying the variant at that position.
# For a presence/absence resistance-variant matrix, we treat uncalled as 0 (reference allele).
# Justification: these are known variant positions in resistance genes;
# absence of an alt-allele call implies the reference (susceptible) allele.
print("\n[3] MISSING DATA DECISION")
print("   Treating './.' (missing) as 0 = reference allele (no alt variant carried).")
print("   Rationale: VCF lists only variant positions; an uncalled genotype at a known")
print("   resistance variant position means the strain did not carry the alt allele.")
print("   Alternative (drop all >50% missing) would remove all 144 variants - not viable.")

df[feature_cols] = df[feature_cols].fillna(0)
print(f"   After fillna(0): missing cells = {df[feature_cols].isna().sum().sum():,}")

# --- 4. Remove constant / nearly-constant variants ---
print("\n[4] Removing constant / near-constant variants...")
n_before = len(feature_cols)
# A variant is constant if all values are the same
constant_mask = df[feature_cols].nunique() <= 1
constant_cols = df[feature_cols].columns[constant_mask].tolist()
print(f"   Constant variants (1 unique value): {len(constant_cols)}")
if constant_cols:
    print(f"   Examples: {constant_cols[:5]}")

# Near-constant: minor allele present in <1% of strains
allele_freq = df[feature_cols].mean()  # fraction of strains with alt allele (since 0/1)
rare_mask = allele_freq < 0.01
rare_cols = df[feature_cols].columns[rare_mask].tolist()
print(f"   Near-constant variants (<1% alt allele): {len(rare_cols)}")

# Combined removal: constant OR <1% frequency
to_remove = set(constant_cols) | set(rare_cols)
df = df.drop(columns=list(to_remove))
feature_cols = [c for c in df.columns if c != target]
print(f"   Removed {len(to_remove)} variants. Remaining: {len(feature_cols)}")

# --- 5. Check duplicate columns ---
print("\n[5] Checking duplicate columns...")
col_arrays = df[feature_cols].values
dup_cols = []
seen = {}
for c in feature_cols:
    arr_bytes = df[c].values.tobytes()
    if arr_bytes in seen:
        dup_cols.append((c, seen[arr_bytes]))
    else:
        seen[arr_bytes] = c
print(f"   Duplicate column pairs: {len(dup_cols)}")
if dup_cols:
    print(f"   Examples: {dup_cols[:5]}")

# --- 6. Final shape ---
print("\n[6] FINAL SHAPE BEFORE/AFTER CLEANING")
print(f"   Before: 700 strains x 144 variants")
print(f"   After:  {df.shape[0]} strains x {len(feature_cols)} variants")
print(f"   Target distribution: {df[target].value_counts().to_dict()}")
print(f"   Variant allele frequency range: {df[feature_cols].mean().min():.4f} - {df[feature_cols].mean().max():.4f}")
print(f"   Variants with freq > 0.05: {(df[feature_cols].mean() > 0.05).sum()}")
print(f"   Variants with freq > 0.10: {(df[feature_cols].mean() > 0.10).sum()}")

# Save cleaned matrix
out_path = os.path.join(OUT_DIR, "trimethoprim_feature_matrix_clean.csv")
df.to_csv(out_path)
print(f"\n   Saved cleaned matrix to: {out_path}")

print("\nDone.")
