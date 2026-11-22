"""
Step 1: Lineage-aware train/test split.
TruncatedSVD -> KMeans clustering -> StratifiedGroupKFold (single 80/20 split).
"""
import time, numpy as np, pandas as pd, scipy.sparse as sp
from pathlib import Path
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold

t0 = time.time()
P = Path("data/processed")

X = sp.load_npz(P / "X_clean.npz")
labels = pd.read_csv(P / "labels.csv")
y = labels["resistant"].values
print(f"Loaded X {X.shape}, y {len(y)} (R={y.sum()}, S={len(y)-y.sum()})")

# TruncatedSVD for lineage embedding
svd = TruncatedSVD(n_components=50, random_state=42)
X_svd = svd.fit_transform(X)
print(f"SVD explained variance: {svd.explained_variance_ratio_.sum():.3f}")

# KMeans clustering for lineage groups
km = KMeans(n_clusters=20, random_state=42, n_init=10)
groups = km.fit_predict(X_svd)
print(f"KMeans groups: {len(np.unique(groups))} clusters")
print(f"Group sizes: {dict(zip(*np.unique(groups, return_counts=True)))}")

# Check class distribution across groups
for g in sorted(np.unique(groups)):
    mask = groups == g
    r = y[mask].sum()
    s = mask.sum() - r
    print(f"  Group {g:2d}: n={mask.sum():5d}  R={r:4d}  S={s:4d}  R%={100*r/mask.sum():.1f}")

# StratifiedGroupKFold: single 80/20 split (take 1st fold of 5-fold)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
for fold_idx, (train_idx, test_idx) in enumerate(sgkf.split(X, y, groups)):
    break  # take fold 0

print(f"\nSplit: train={len(train_idx)}, test={len(test_idx)}")
print(f"Train R={y[train_idx].sum()}, S={len(train_idx)-y[train_idx].sum()}")
print(f"Test  R={y[test_idx].sum()}, S={len(test_idx)-y[test_idx].sum()}")

# Verify no group overlap
train_groups = set(groups[train_idx])
test_groups = set(groups[test_idx])
overlap = train_groups & test_groups
print(f"Group overlap: {len(overlap)} (must be 0)")
assert len(overlap) == 0, f"Group leak! Overlap: {overlap}"

# Save
split_df = pd.DataFrame({
    "strain_id": labels["strain_id"],
    "resistant": y,
    "group": groups,
    "split": "none"
})
split_df.loc[train_idx, "split"] = "train"
split_df.loc[test_idx, "split"] = "test"
split_df.to_csv(P / "split.csv", index=False)
print(f"\nSaved split.csv ({len(split_df)} rows)")
print(f"Time: {time.time()-t0:.1f}s")
