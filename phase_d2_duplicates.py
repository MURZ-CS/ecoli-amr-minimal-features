"""
Phase D2: Duplicate column removal (Phase 1 - NO modeling)
============================================================
- Load X_maf.npz (CSR format)
- Convert to CSC for column work
- For each column j, take row indices from CSC arrays (indices[indptr[j]:indptr[j+1]])
- Convert to bytes and use as dictionary key to find identical columns
- Keep one representative per group
- Save group mapping to feature_groups.csv
- Save X_clean.npz and features_clean.csv
- Verify gyrA/parC variants still present
"""

import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path

DATA_ROOT = Path("data/ecoli_7000_amr")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

X_PATH = PROCESSED_DIR / "X_maf.npz"
FEATURES_PATH = PROCESSED_DIR / "features_maf.csv"
SAMPLES_PATH = PROCESSED_DIR / "samples.csv"
LABELS_PATH = PROCESSED_DIR / "labels.csv"

print("=" * 70)
print("PHASE D2: DUPLICATE COLUMN REMOVAL")
print("=" * 70)
print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")

print("\n[D2-0] Loading sparse matrix and metadata")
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

# ============================================================
# Step D2-1: Group columns by identical carrier pattern
# ============================================================
print("\n[D2-1] Grouping columns by identical carrier pattern (hashing, no pairwise comparison)")

# Convert to CSC for efficient column access
X_csc = X.tocsc()
indptr = X_csc.indptr
indices = X_csc.indices

col_patterns = {}  # bytes key -> list of column indices
for j in range(n_variants):
    # Get row indices of non-zero entries in column j
    carrier_rows = indices[indptr[j]:indptr[j+1]]
    # Convert to bytes for hashing
    key = carrier_rows.tobytes()
    if key not in col_patterns:
        col_patterns[key] = []
    col_patterns[key].append(j)

n_groups = len(col_patterns)
n_representatives = n_groups
n_reduced = n_variants - n_representatives

print(f"  Original variants: {n_variants:,}")
print(f"  Unique carrier patterns (groups): {n_groups:,}")
print(f"  Redundant columns removed: {n_reduced:,}")
print(f"  Reduction: {100*n_reduced/n_variants:.2f}%")

# ============================================================
# Step D2-2: Select one representative per group
# ============================================================
print("\n[D2-2] Selecting one representative per group")

chosen_indices = []
for group_id, (key, col_indices) in enumerate(col_patterns.items()):
    # Keep the first column as representative
    chosen_indices.append(col_indices[0])

chosen_indices = sorted(chosen_indices)
print(f"  Representative columns: {len(chosen_indices):,}")

# ============================================================
# Step D2-3: Verify gyrA/parC variants still present
# ============================================================
print("\n[D2-3] Verifying gyrA/parC variants survive deduplication")

chosen_features = features.iloc[chosen_indices].copy()
chosen_features['variant_idx'] = chosen_indices

rep_variants = set(chosen_features['variant_id'].tolist())

# Check known variants
known_checks = [
    ('LMHECDEF_04343:248', 'gyrA S83L'),
    ('LMHECDEF_04343:259', 'gyrA D87N'),
    ('LMHECDEF_01124:239', 'parC S80I'),
]

for vid, name in known_checks:
    if vid in rep_variants:
        m = chosen_features[chosen_features['variant_id'] == vid].iloc[0]
        print(f"  {name} ({vid}): PRESENT as representative (gene={m['gene']}, protein_change={m['protein_change']})")
    else:
        # Check if it's in a group (non-representative)
        all_variants = set(features['variant_id'].tolist())
        if vid in all_variants:
            print(f"  {name} ({vid}): Present but NOT representative (merged into a group)")
        else:
            print(f"  {name} ({vid}): NOT FOUND in features!")

# Check all gyrA and parC variants
gyra_variants = features[(features['gene'] == 'gyrA') | (features['locus_id'] == 'EBOMLEIB_03869')]['variant_id'].tolist()
parc_variants = features[(features['gene'] == 'parC') | (features['locus_id'] == 'EBOMLEIB_01026')]['variant_id'].tolist()

gyra_present = [v for v in gyra_variants if v in rep_variants]
parc_present = [v for v in parc_variants if v in rep_variants]

print(f"\n  gyrA variants after dedup: {len(gyra_present)} / {len(gyra_variants)}")
print(f"  parC variants after dedup: {len(parc_present)} / {len(parc_variants)}")

# ============================================================
# Step D2-4: Save outputs
# ============================================================
print("\n[D2-4] Saving outputs")

# Build representative DataFrame
rep_feature_rows = []
for group_id, (key, col_indices) in enumerate(col_patterns.items()):
    rep_col_idx = col_indices[0]
    rep_variant_id = features.iloc[rep_col_idx]['variant_id']
    rep_alt = features.iloc[rep_col_idx]['alt']
    rep_gene = features.iloc[rep_col_idx]['gene']
    rep_effect = features.iloc[rep_col_idx]['effect']
    rep_pc = features.iloc[rep_col_idx]['protein_change']
    rep_feature_rows.append({
        'variant_id': rep_variant_id,
        'alt': rep_alt,
        'gene': rep_gene,
        'effect': rep_effect,
        'protein_change': rep_pc,
        'variant_idx': rep_col_idx,
        'group_id': group_id,
        'n_strains_carrying': int(indptr[rep_col_idx + 1] - indptr[rep_col_idx]),  # strains carrying this variant
        'n_duplicate_columns': len(col_indices),  # number of original columns merged into this one
    })

clean_features = pd.DataFrame(rep_feature_rows)
clean_features.to_csv(PROCESSED_DIR / "features_clean.csv", index=False)
print(f"  Saved features_clean.csv ({len(clean_features)} rows)")

# Save feature groups (all columns -> group mapping)
feature_groups_rows = []
for group_id, (key, col_indices) in enumerate(col_patterns.items()):
    rep_variant_id = features.iloc[col_indices[0]]['variant_id']
    # every column in a group shares one carrier pattern, so use the representative's count
    n_carriers = int(indptr[col_indices[0] + 1] - indptr[col_indices[0]])
    for col_idx in col_indices:
        vid = features.iloc[col_idx]['variant_id']
        feature_groups_rows.append({
            'variant_id': vid,
            'group_id': group_id,
            'is_representative': vid == rep_variant_id,
            'n_strains_carrying': n_carriers,
        })

feature_groups_df = pd.DataFrame(feature_groups_rows)
feature_groups_df.to_csv(PROCESSED_DIR / "feature_groups.csv", index=False)
print(f"  Saved feature_groups.csv ({len(feature_groups_df)} rows)")

# Save X_clean
X_clean = X[:, chosen_indices].tocsr()
X_CLEAN_PATH = PROCESSED_DIR / "X_clean.npz"
sp.save_npz(X_CLEAN_PATH, X_clean)
print(f"  Saved X_clean.npz: shape={X_clean.shape}, nnz={X_clean.nnz:,}")

# Save samples and labels (unchanged)
samples.to_csv(PROCESSED_DIR / "samples_clean.csv", index=False)
labels.to_csv(PROCESSED_DIR / "labels_clean.csv", index=False)
print(f"  Saved samples_clean.csv and labels_clean.csv")

# Attrition
attrition = pd.DataFrame([
    {'step': 'Raw variants', 'n_variants': n_variants, 'n_strains': n_strains, 'reason': 'Initial VCF parse'},
    {'step': 'MAF >= 1% + >= 10 carriers', 'n_variants': n_variants, 'n_strains': n_strains, 'reason': 'MAF filtering (done in D1)'},
    {'step': 'Remove identical columns', 'n_variants': len(chosen_indices), 'n_strains': n_strains, 'reason': 'Column deduplication'},
])
attrition.to_csv(PROCESSED_DIR / "attrition_log_phase_d.csv", index=False)
print(f"  Saved attrition log to data/processed/attrition_log_phase_d.csv")

print("\n" + "=" * 70)
print("PHASE D2 COMPLETE")
print("=" * 70)
print(f"  Final matrix: {X_clean.shape[0]} strains x {X_clean.shape[1]} variant columns")
print(f"  Original: {n_variants:,} -> After MAF + dedup: {X_clean.shape[1]:,}")
print(f"  End time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print()
print(">>> Ready for D3 (sample QC) <<<")
