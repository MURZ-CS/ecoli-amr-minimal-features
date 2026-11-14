import pandas as pd
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================================================
# PHASE 2 STEP 1: Load data + stratified train/test split
# ============================================================

OUT_DIR = os.path.join("data", "processed")
MATRIX = os.path.join(OUT_DIR, "trimethoprim_feature_matrix_clean.csv")
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(MATRIX, index_col=0)
feature_cols = [c for c in df.columns if c != "resistant"]
X = df[feature_cols].values
y = df["resistant"].values

print("=" * 70)
print("PHASE 2 STEP 1: LOAD DATA + STRATIFIED SPLIT")
print("=" * 70)
print(f"Feature matrix: {df.shape[0]} strains x {len(feature_cols)} variants")
print(f"Target distribution: {np.bincount(y)} "
      f"({y.mean()*100:.1f}% resistant)")
print(f"Features are binary: {set(np.unique(X)) <= {0, 1}}")

# Stratified split: 80% train, 20% test
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain: {len(y_train)} strains ({y_train.mean()*100:.1f}% resistant)")
print(f"Test : {len(y_test)} strains ({y_test.mean()*100:.1f}% resistant)")

# Save split indices so results are reproducible & aligned across models
np.save(os.path.join(OUT_DIR, "phase2_idx_train.npy"), idx_train)
np.save(os.path.join(OUT_DIR, "phase2_idx_test.npy"), idx_test)
pd.DataFrame({"resistant": y_train}, index=idx_train).to_csv(
    os.path.join(OUT_DIR, "phase2_y_train.csv")
)
pd.DataFrame({"resistant": y_test}, index=idx_test).to_csv(
    os.path.join(OUT_DIR, "phase2_y_test.csv")
)

# Scaling note: binary 0/1 features -> no scaling needed (documented in Phase 1).
# We keep a scaler fitted on train only in case continuous features are added later.
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
np.save(os.path.join(OUT_DIR, "phase2_X_train_scaled.npy"), X_train_s)
np.save(os.path.join(OUT_DIR, "phase2_X_test_scaled.npy"), X_test_s)

# Also save raw (unscaled) splits for tree models
np.save(os.path.join(OUT_DIR, "phase2_X_train_raw.npy"), X_train)
np.save(os.path.join(OUT_DIR, "phase2_X_test_raw.npy"), X_test)

print("\nSaved train/test splits to data/processed/")
print("Done.")
