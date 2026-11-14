import numpy as np
import pandas as pd
import os
import json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    confusion_matrix, classification_report
)

# ============================================================
# PHASE 2 STEP 2: BASELINE MODELS (no feature selection)
# ============================================================

PROC = os.path.join("data", "processed")
OUT = PROC
RESULTS = {}

X_train = np.load(os.path.join(PROC, "phase2_X_train_raw.npy"))
X_test  = np.load(os.path.join(PROC, "phase2_X_test_raw.npy"))
y_train = pd.read_csv(os.path.join(PROC, "phase2_y_train.csv"),
                      index_col=0)["resistant"].values
y_test  = pd.read_csv(os.path.join(PROC, "phase2_y_test.csv"),
                      index_col=0)["resistant"].values

feature_cols = [c for c in pd.read_csv(
    os.path.join(PROC, "trimethoprim_feature_matrix_clean.csv"), index_col=0
).columns if c != "resistant"]

print("=" * 70)
print("PHASE 2 STEP 2: BASELINE MODELS (no feature selection)")
print("=" * 70)

def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    res = {
        "model": name,
        "f1": f1_score(y_te, y_pred),
        "precision": precision_score(y_te, y_pred),
        "recall": recall_score(y_te, y_pred),
        "roc_auc": roc_auc_score(y_te, y_prob),
        "n_train": len(y_tr),
        "n_test": len(y_te),
    }
    print(f"\n{name}:")
    print(f"  F1      = {res['f1']:.4f}")
    print(f"  Precision = {res['precision']:.4f}")
    print(f"  Recall    = {res['recall']:.4f}")
    print(f"  ROC-AUC   = {res['roc_auc']:.4f}")
    print("  Confusion matrix:")
    print(confusion_matrix(y_te, y_pred))
    RESULTS[name] = res
    return model, res

# --- 1. Logistic Regression (L1) ---
# L1 performs embedded feature selection. liblinear handles small binary data.
lr = LogisticRegression(penalty="l1", solver="liblinear",
                        C=1.0, class_weight="balanced", random_state=42,
                        max_iter=1000)
lr, res_lr = evaluate("Logistic Regression (L1)", lr, X_train, y_train, X_test, y_test)
n_selected_lr = int((lr.coef_ != 0).sum())
print(f"  L1 selected {n_selected_lr} of {X_train.shape[1]} features")

# --- 2. Random Forest ---
rf = RandomForestClassifier(n_estimators=300, max_depth=None,
                            class_weight="balanced", random_state=42, n_jobs=-1)
rf, res_rf = evaluate("Random Forest", rf, X_train, y_train, X_test, y_test)

# --- 3. XGBoost ---
# scale_pos_weight to handle any residual imbalance
spw = (y_train == 0).sum() / (y_train == 1).sum()
xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                    scale_pos_weight=spw, random_state=42, n_jobs=-1,
                    eval_metric="logloss", use_label_encoder=False)
xgb, res_xgb = evaluate("XGBoost", xgb, X_train, y_train, X_test, y_test)

# Save results summary
summary = pd.DataFrame([
    {k: v for k, v in r.items() if k != "model"} | {"model": r["model"]}
    for r in [res_lr, res_rf, res_xgb]
])
summary = summary[["model", "f1", "precision", "recall", "roc_auc"]]
summary.to_csv(os.path.join(OUT, "phase2_baseline_results.csv"), index=False)
print("\n" + "=" * 70)
print("BASELINE RESULTS SUMMARY")
print("=" * 70)
print(summary.round(4).to_string(index=False))
print("\nSaved to data/processed/phase2_baseline_results.csv")

# Save trained models for later comparison
import joblib
joblib.dump(lr, os.path.join(OUT, "phase2_model_lr.pkl"))
joblib.dump(rf, os.path.join(OUT, "phase2_model_rf.pkl"))
joblib.dump(xgb, os.path.join(OUT, "phase2_model_xgb.pkl"))
print("Saved models to data/processed/")
print("\nDone.")
