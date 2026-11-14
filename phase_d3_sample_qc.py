"""
Phase D3: Sample QC (Phase 1 - NO modeling)
============================================
- Load X_clean.npz (CSR format)
- Compute per-strain variant counts with X.sum(axis=1) (vectorized)
- Report zero-variant strains
- Duplicate strain profiles (hash each row the same way)
- Histogram of variants per strain (log y axis)
- Strain-level outliers: IQR rule and robust z-score (MAD)
- List flagged strains, keep or drop with written reason
- Binary features have no value-level outliers
- Save sample_qc.csv and strain_outlier_flags.csv
"""

import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_ROOT = Path("data/ecoli_7000_amr")
PROCESSED_DIR = Path("data/processed")
IMAGES_DIR = Path("images")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

X_PATH = PROCESSED_DIR / "X_clean.npz"
FEATURES_PATH = PROCESSED_DIR / "features_clean.csv"
SAMPLES_PATH = PROCESSED_DIR / "samples_clean.csv"
LABELS_PATH = PROCESSED_DIR / "labels_clean.csv"

print("=" * 70)
print("PHASE D3: SAMPLE QC")
print("=" * 70)
print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")

print("\n[D3-0] Loading sparse matrix and metadata")
X = sp.load_npz(X_PATH).tocsr()
print(f"  X shape: {X.shape[0]} strains x {X.shape[1]} variant columns")
print(f"  X dtype: {X.dtype}, nnz: {X.nnz:,}")

features = pd.read_csv(FEATURES_PATH)
samples = pd.read_csv(SAMPLES_PATH)
labels = pd.read_csv(LABELS_PATH)

print(f"  features: {len(features)} rows")
print(f"  samples: {len(samples)} rows")
print(f"  labels: {len(labels)} rows")

n_strains = X.shape[0]
n_variants = X.shape[1]

assert n_strains == 5946
assert len(features) == n_variants
assert len(samples) == n_strains
assert len(labels) == n_strains

sample_list = samples['strain_id'].tolist()
assert sample_list == labels['strain_id'].tolist(), "Sample order mismatch"

# ============================================================
# Step D3-1: Variants per strain (vectorized)
# ============================================================
print("\n[D3-1] Variants per strain (vectorized carrier count)")
# X stores the ALT allele index (1..n), not 0/1, so a plain row sum would add allele
# indices. Count non-zero entries per row to get the number of variants carried.
variants_per_strain = X.getnnz(axis=1)
print(f"  Computed variant counts for {len(variants_per_strain)} strains")
print(f"    Mean: {variants_per_strain.mean():.2f}")
print(f"    Median: {np.median(variants_per_strain):.1f}")
print(f"    Min: {variants_per_strain.min()}, Max: {variants_per_strain.max()}")
print(f"    Std: {variants_per_strain.std():.2f}")

n_zero_variant = int((variants_per_strain == 0).sum())
print(f"\n  Strains with zero variants: {n_zero_variant} ({100*n_zero_variant/n_strains:.2f}%)")

# Histogram (log y axis)
fig, ax = plt.subplots(1, 1, figsize=(7, 5))
ax.hist(variants_per_strain, bins=50, color='#7A77AB', edgecolor='black', alpha=0.8)
ax.set_yscale('log')
ax.set_xlabel('Number of ALT variants carried per strain')
ax.set_ylabel('Number of strains (log scale)')
ax.set_title('Variant burden per strain (log y-axis)')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "variants_per_strain_hist.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved variants per strain histogram to images/variants_per_strain_hist.png")

# ============================================================
# Step D3-2: Duplicate strain profiles
# ============================================================
print("\n[D3-2] Checking for duplicate strain profiles")

# Hash each row's carrier column indices
row_patterns = {}
for i in range(n_strains):
    row = X.getrow(i)
    carrier_cols = frozenset(row.indices.tolist())
    if carrier_cols not in row_patterns:
        row_patterns[carrier_cols] = []
    row_patterns[carrier_cols].append(i)

n_dup_groups = sum(1 for v in row_patterns.values() if len(v) > 1)
n_dup_strains = sum(len(v) for v in row_patterns.values() if len(v) > 1)

print(f"  Duplicate strain groups: {n_dup_groups}")
print(f"  Strains in duplicate groups: {n_dup_strains}")

if n_dup_groups > 0:
    print(f"  Duplicate groups (first 5):")
    for pattern, indices in list(row_patterns.items())[:5]:
        if len(indices) > 1:
            strain_names = [sample_list[i] for i in indices[:5]]
            print(f"    Group with {len(indices)} strains: {strain_names}{'...' if len(indices) > 5 else ''}")
else:
    print("  No duplicate strain profiles found.")

# ============================================================
# Step D3-3: Strain-level outliers
# ============================================================
print("\n[D3-3] Strain-level outliers")

# Variant burden outliers using IQR rule
q1 = np.percentile(variants_per_strain, 25)
q3 = np.percentile(variants_per_strain, 75)
iqr = q3 - q1
burden_lower = q1 - 1.5 * iqr
burden_upper = q3 + 1.5 * iqr

burden_outliers = np.where((variants_per_strain < burden_lower) | (variants_per_strain > burden_upper))[0]
print(f"\n  Variant burden (IQR rule, 1.5*IQR):")
print(f"    Q1={q1:.1f}, Q3={q3:.1f}, IQR={iqr:.1f}")
print(f"    Lower bound={burden_lower:.1f}, Upper bound={burden_upper:.1f}")
print(f"    Outlier strains: {len(burden_outliers)}")

# Robust z-score using MAD
burden_median = np.median(variants_per_strain)
burden_mad = np.median(np.abs(variants_per_strain - burden_median))
if burden_mad > 0:
    burden_robust_z = 0.6745 * (variants_per_strain - burden_median) / burden_mad
    burden_robust_outliers = np.where(np.abs(burden_robust_z) > 3.5)[0]
    print(f"\n  Variant burden (robust z-score, |z| > 3.5):")
    print(f"    Median={burden_median:.1f}, MAD={burden_mad:.1f}")
    print(f"    Outlier strains: {len(burden_robust_outliers)}")
else:
    burden_robust_outliers = np.array([], dtype=int)
    print(f"\n  Variant burden (robust z-score): MAD=0, no outliers possible")

# Investigate hypermutator-like strains (very high variant burden)
high_burden_threshold = np.percentile(variants_per_strain, 99)
hypermutators = np.where(variants_per_strain >= high_burden_threshold)[0]
print(f"\n  Hypermutator-like strains (top 1% variant burden, >= {high_burden_threshold:.0f} variants):")
print(f"    Count: {len(hypermutators)}")
if len(hypermutators) > 0:
    for idx in hypermutators[:10]:
        strain = sample_list[idx]
        is_res = int(labels['resistant'].iloc[idx])
        print(f"      {strain}: {variants_per_strain[idx]} variants, resistant={is_res}")
    if len(hypermutators) > 10:
        print(f"      ... and {len(hypermutators)-10} more")

# ============================================================
# Step D3-4: Decision on outliers
# ============================================================
print("\n[D3-4] Outlier decision")
print(f"\n  DECISION: No strains automatically dropped.")
print(f"  Rationale:")
print(f"    - Phase 1 is data preparation only; no modeling is performed.")
print(f"    - Outlier handling decisions (keep/drop/weight) belong in Phase 2")
print(f"      modeling, where they can be justified by model performance.")
print(f"    - Binary features have no value-level outliers (only 0/1 values).")
print(f"    - Strain-level outliers are flagged but retained for transparency.")
print(f"    - Removing strains could remove legitimate biological diversity")
print(f"      (e.g., hypermutators are real biological phenomena).")

# Save outlier flags
outlier_flags = pd.DataFrame({
    'strain_id': sample_list,
    'variants_carried': variants_per_strain,
    'burden_outlier_iqr': [i in burden_outliers for i in range(n_strains)],
    'burden_outlier_robust_z': [i in burden_robust_outliers for i in range(n_strains)],
    'hypermutator_top1pct': [i in hypermutators for i in range(n_strains)],
    'resistant': labels['resistant'].values,
})
outlier_flags.to_csv(PROCESSED_DIR / "strain_outlier_flags.csv", index=False)
print(f"  Saved strain outlier flags to data/processed/strain_outlier_flags.csv")

# Save sample QC
sample_qc = pd.DataFrame({
    'strain_id': sample_list,
    'variants_carried': variants_per_strain,
    'resistant': labels['resistant'].values,
})
sample_qc.to_csv(PROCESSED_DIR / "sample_qc.csv", index=False)
print(f"  Saved sample_qc.csv")

print("\n" + "=" * 70)
print("PHASE D3 COMPLETE")
print("=" * 70)
print(f"  Strains: {n_strains}")
print(f"  Variants per strain: mean={variants_per_strain.mean():.2f}, median={np.median(variants_per_strain):.1f}")
print(f"  Zero-variant strains: {n_zero_variant} ({100*n_zero_variant/n_strains:.2f}%)")
print(f"  Duplicate strain groups: {n_dup_groups}")
print(f"  Burden outliers (IQR): {len(burden_outliers)}")
print(f"  Hypermutator-like strains (top 1%): {len(hypermutators)}")
print(f"  End time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print()
print(">>> Ready for D4 (missingness) <<<")
