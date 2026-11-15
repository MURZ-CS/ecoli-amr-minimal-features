import pandas as pd
import os

# ============================================================
# STEP 8: SCALING / NORMALIZATION DECISION
# ============================================================

MATRIX_PATH = r"data\processed\trimethoprim_feature_matrix_clean.csv"
OUT_DIR = r"data\processed"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(MATRIX_PATH, index_col=0)
feature_cols = [c for c in df.columns if c != "resistant"]

print("=" * 70)
print("STEP 8: SCALING / NORMALIZATION DECISION")
print("=" * 70)

print("\nFeature value ranges:")
print(df[feature_cols].describe().loc[["min", "max", "mean"]].round(4).to_string())

print("\n--- DECISION ---")
print("No scaling applied. Rationale:")
print("  1. All features are binary 0/1 (presence/absence of a variant allele).")
print("  2. Binary features are already on the same scale (0 to 1).")
print("  3. Logistic Regression (L1), Random Forest, and XGBoost all handle")
print("     binary 0/1 features natively without standardization.")
print("  4. Scaling binary features would not change model performance for these")
print("     algorithms, and would reduce interpretability (coefficients no longer")
print("     directly represent effect of carrying vs not carrying the variant).")
print()
print("If continuous features (e.g. sequencing depth, genome size) were added later,")
print("we would apply StandardScaler (fit on training data only) before modeling.")

# Confirm no missing values remain
print(f"\nMissing values in features: {df[feature_cols].isna().sum().sum()}")
print(f"Feature values are all 0 or 1: {set(df[feature_cols].values.flatten()) <= {0, 1}}")

# Save a marker file documenting the decision
with open(os.path.join(OUT_DIR, "scaling_decision.txt"), "w") as f:
    f.write("SCALING DECISION: No scaling applied.\n")
    f.write("Features are binary 0/1 variant presence/absence.\n")
    f.write("Binary features are already on a common 0-1 scale.\n")
    f.write("Logistic Regression (L1), Random Forest, XGBoost handle binary natively.\n")

print("\nSaved scaling decision note to data/processed/scaling_decision.txt")
print("\nDone.")
