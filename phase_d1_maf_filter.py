"""
Phase D1: MAF filtering (Phase 1 - NO modeling)
================================================
- Load X_sparse.npz (CSR format)
- Compute per-variant ALT carrier counts in ONE vectorized call (X.sum(axis=0))
- Drop constant columns
- Keep columns with >= 10 carrier strains AND MAF between 0.5% and 99.5%
- MAF = n_alt / n_strains (missing treated as 0 = reference, conservative estimate)
- Print carrier counts at MAF thresholds 0.5, 1, 2, 5 percent
- Plot cumulative feature count vs threshold
- Verify gyrA S83L, gyrA D87N, parC S80I columns survive
- Save X_maf.npz and features_maf.csv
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

X_PATH = PROCESSED_DIR / "X_sparse.npz"
FEATURES_PATH = PROCESSED_DIR / "features.csv"
SAMPLES_PATH = PROCESSED_DIR / "samples.csv"
LABELS_PATH = PROCESSED_DIR / "labels.csv"

print("=" * 70)
print("PHASE D1: MAF FILTERING")
print("=" * 70)
print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")

print("\n[D1-0] Loading sparse matrix and metadata")
X = sp.load_npz(X_PATH).tocsr()  # CSR for row work, will convert to CSC for column work
print(f"  X shape: {X.shape[0]} strains x {X.shape[1]} variant columns")
print(f"  X dtype: {X.dtype}, nnz: {X.nnz:,}")
print(f"  Density: {100*X.nnz/(X.shape[0]*X.shape[1]):.4f}%")

features = pd.read_csv(FEATURES_PATH)
samples = pd.read_csv(SAMPLES_PATH)
labels = pd.read_csv(LABELS_PATH)

print(f"  features: {len(features)} rows")
print(f"  samples: {len(samples)} rows")
print(f"  labels: {len(labels)} rows")

n_strains = X.shape[0]
n_variants = X.shape[1]
n_resistant = int(labels['resistant'].sum())
n_susceptible = int((labels['resistant'] == 0).sum())

assert n_strains == 5946, f"Expected 5,946 strains, got {n_strains}"
assert n_resistant == 1286
assert n_susceptible == 4660

sample_list = samples['strain_id'].tolist()
assert sample_list == labels['strain_id'].tolist(), "Sample order mismatch"

print(f"  Labels: {n_resistant} resistant, {n_susceptible} susceptible")

# ============================================================
# Step D1-1: Per-variant ALT carrier counts (vectorized)
# ============================================================
print("\n[D1-1] Computing per-variant ALT carrier counts (vectorized)")
X_csc = X.tocsc()  # CSC for column work
col_nnz = np.diff(X_csc.indptr)  # nnz per column = ALT carrier count
print(f"  Computed carrier counts for {len(col_nnz)} variants")

# ============================================================
# Step D1-2: Drop constant columns
# ============================================================
print("\n[D1-2] Dropping constant columns")
n_constant = int((col_nnz == 0).sum())
print(f"  Constant columns (zero ALT carriers): {n_constant:,}")
non_constant_mask = col_nnz > 0
print(f"  Non-constant columns: {int(non_constant_mask.sum()):,}")

# ============================================================
# Step D1-3: MAF threshold analysis
# ============================================================
print("\n[D1-3] MAF threshold analysis")
# MAF = n_alt / n_strains (missing treated as reference = 0, conservative)
maf_array = col_nnz / n_strains
print(f"  MAF range: {maf_array.min():.6f} to {maf_array.max():.6f}")
print(f"  Mean MAF: {maf_array.mean():.6f}")
print(f"  Median MAF: {np.median(maf_array):.6f}")

maf_thresholds = [0.005, 0.01, 0.02, 0.05]
maf_results = []
for thresh in maf_thresholds:
    # Variants with MAF >= threshold AND at least 10 carrier strains
    mask = (maf_array >= thresh) & (col_nnz >= 10)
    n_remaining = int(mask.sum())
    maf_results.append({
        'maf_threshold': thresh,
        'min_carriers': 10,
        'n_remaining': n_remaining,
        'n_dropped': n_variants - n_remaining,
    })
    print(f"    MAF >= {thresh:.1%} AND >= 10 carriers: {n_remaining:,} variants remain ({n_variants - n_remaining:,} dropped)")

maf_df = pd.DataFrame(maf_results)
maf_df.to_csv(PROCESSED_DIR / "maf_threshold_results.csv", index=False)
print(f"  Saved MAF threshold results to data/processed/maf_threshold_results.csv")

# Plot cumulative features vs MAF threshold
fig, ax = plt.subplots(1, 1, figsize=(7, 5))
ax.plot(maf_df['maf_threshold'], maf_df['n_remaining'], 'o-', linewidth=2, markersize=8)
ax.set_xlabel('MAF threshold')
ax.set_ylabel('Number of variant columns remaining')
ax.set_title('Cumulative features vs MAF threshold (min 10 carriers)')
ax.set_xticks(maf_df['maf_threshold'])
ax.set_xticklabels([f'{t:.1%}' for t in maf_df['maf_threshold']])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "maf_threshold_plot.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved MAF threshold plot to images/maf_threshold_plot.png")

# Choose threshold: MAF >= 1% with >= 10 carriers
chosen_thresh = 0.01
chosen_mask = (maf_array >= chosen_thresh) & (col_nnz >= 10)
n_chosen = int(chosen_mask.sum())
print(f"\n  Chosen threshold: MAF >= 1.0% AND >= 10 carriers -> {n_chosen:,} variants remain")
print(f"  Justification: Standard GWAS filtering removes very rare variants that have")
print(f"  insufficient power for association testing and are prone to genotyping errors.")

chosen_variant_indices = np.where(chosen_mask)[0]

# ============================================================
# Step D1-4: Verify known resistance variants survive
# ============================================================
print("\n[D1-4] Verifying known resistance variants survive filtering")
features_subset = features.iloc[chosen_variant_indices].copy()

known_variants = [
    ('LMHECDEF_04343:248', 'gyrA S83L'),
    ('LMHECDEF_04343:259', 'gyrA D87N'),
    ('LMHECDEF_01124:239', 'parC S80I'),
]

for vid, name in known_variants:
    matches = features_subset[features_subset['variant_id'] == vid]
    if len(matches) > 0:
        m = matches.iloc[0]
        print(f"  {name} ({vid}): SURVIVES (gene={m['gene']}, protein_change={m['protein_change']})")
    else:
        print(f"  {name} ({vid}): LOST during filtering!")

# ============================================================
# Step D1-5: Save outputs
# ============================================================
print("\n[D1-5] Saving outputs")
X_maf = X[:, chosen_variant_indices].tocsr()
print(f"  X_maf shape: {X_maf.shape[0]} strains x {X_maf.shape[1]} variant columns")
print(f"  X_maf nnz: {X_maf.nnz:,}")
print(f"  X_maf density: {100*X_maf.nnz/(X_maf.shape[0]*X_maf.shape[1]):.4f}%")

X_MAF_PATH = PROCESSED_DIR / "X_maf.npz"
sp.save_npz(X_MAF_PATH, X_maf)
print(f"  Saved X_maf.npz")

features_maf = features.iloc[chosen_variant_indices].copy()
features_maf.to_csv(PROCESSED_DIR / "features_maf.csv", index=False)
print(f"  Saved features_maf.csv ({len(features_maf)} rows)")

# Save chosen indices for reproducibility
np.save(PROCESSED_DIR / "chosen_variant_indices.npy", chosen_variant_indices)
print(f"  Saved chosen_variant_indices.npy")

print("\n" + "=" * 70)
print("PHASE D1 COMPLETE")
print("=" * 70)
print(f"  Final matrix: {X_maf.shape[0]} strains x {X_maf.shape[1]} variant columns")
print(f"  End time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print()
print(">>> Ready for D2 (duplicate column removal) <<<")
