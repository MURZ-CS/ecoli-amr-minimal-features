import numpy as np
import pandas as pd
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
import joblib

# ============================================================
# PHASE 2 STEP 3: FEATURE SELECTION COMPARISON
# Methods: Filter (SelectKBest chi2/MI), Embedded (L1 LR, XGB imp), PCA baseline
# ============================================================

PROC = os.path.join("data", "processed")
OUT = PROC

X_train = np.load(os.path.join(PROC, "phase2_X_train_raw.npy"))
X_test  = np.load(os.path.join(PROC, "phase2_X_test_raw.npy"))
y_train = pd.read_csv(os.path.join(PROC, "phase2_y_train.csv"),
                      index_col=0)["resistant"].values
y_test  = pd.read_csv(os.path.join(PROC, "phase2_y_test.csv"),
                      index_col=0)["resistant"].values

feature_cols = [c for c in pd.read_csv(
    os.path.join(PROC, "trimethoprim_feature_matrix_clean.csv"), index_col=0
).columns if c != "resistant"]

spw = (y_train == 0).sum() / (y_train == 1).sum()

print("=" * 70)
print("PHASE 2 STEP 3: FEATURE SELECTION COMPARISON")
print("=" * 70)

def evaluate_model(model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    return {
        "f1": f1_score(y_te, y_pred),
        "precision": precision_score(y_te, y_pred),
        "recall": recall_score(y_te, y_pred),
        "roc_auc": roc_auc_score(y_te, y_prob),
    }

results = []

models = {
    "Logistic Regression (L1)": LogisticRegression(penalty="l1", solver="liblinear",
                                                   C=1.0, class_weight="balanced",
                                                   random_state=42, max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                            random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                             scale_pos_weight=spw, random_state=42, n_jobs=-1,
                             eval_metric="logloss"),
}

results = []

# -----------------------------------------------------------
# A. FILTER: SelectKBest with chi2 and mutual info, vary k
# -----------------------------------------------------------
print("\n--- A. FILTER METHOD (SelectKBest) ---")
for score_name, score_func in [("chi2", chi2), ("mutual_info", mutual_info_classif)]:
    for k in [3, 5, 7, 10, 13]:
        selector = SelectKBest(score_func=score_func, k=k)
        Xtr_s = selector.fit_transform(X_train, y_train)
        Xte_s = selector.transform(X_test)
        # get selected feature names
        mask = selector.get_support()
        sel_feats = [feature_cols[i] for i in range(len(feature_cols)) if mask[i]]
        for mname, model in models.items():
            res = evaluate_model(model, Xtr_s, y_train, Xte_s, y_test)
            results.append({
                "method": f"Filter ({score_name}, k={k})",
                "model": mname,
                "n_features": k,
                "selected_features": ", ".join(sel_feats),
                **res,
            })
        print(f"  Filter({score_name}, k={k}) + {mname}: "
              f"F1={res['f1']:.3f} ROC-AUC={res['roc_auc']:.3f}")

# -----------------------------------------------------------
# B. EMBEDDED: L1 Logistic Regression with different C
# -----------------------------------------------------------
print("\n--- B. EMBEDDED METHOD (L1 Logistic Regression) ---")
for C in [0.01, 0.1, 1.0, 10.0]:
    lr = LogisticRegression(penalty="l1", solver="liblinear", C=C,
                            class_weight="balanced", random_state=42, max_iter=1000)
    lr.fit(X_train, y_train)
    mask = lr.coef_[0] != 0
    n_sel = int(mask.sum())
    if n_sel == 0:
        continue
    Xtr_s = X_train[:, mask]
    Xte_s = X_test[:, mask]
    sel_feats = [feature_cols[i] for i in range(len(feature_cols)) if mask[i]]
    # Re-evaluate with each model on the L1-selected features
    model_results = {}
    for mname, model in models.items():
        res = evaluate_model(model, Xtr_s, y_train, Xte_s, y_test)
        results.append({
            "method": f"Embedded (L1 LR, C={C})",
            "model": mname,
            "n_features": n_sel,
            "selected_features": ", ".join(sel_feats),
            **res,
        })
        model_results[mname] = res
    print(f"  L1 LR (C={C}): {n_sel} features selected")
    for mname, res in model_results.items():
        print(f"    + {mname}: F1={res['f1']:.3f} ROC-AUC={res['roc_auc']:.3f}")

# Also XGBoost feature importance thresholding
print("\n  XGBoost feature importance (embedded):")
xgb_imp = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                        scale_pos_weight=spw, random_state=42, n_jobs=-1,
                        eval_metric="logloss")
xgb_imp.fit(X_train, y_train)
importances = xgb_imp.feature_importances_
feat_imp = list(zip(feature_cols, importances))
feat_imp.sort(key=lambda x: -x[1])
for f, imp in feat_imp:
    print(f"    {f}: {imp:.4f}")

# -----------------------------------------------------------
# C. PCA BASELINE
# -----------------------------------------------------------
print("\n--- C. PCA BASELINE ---")
for n_comp in [2, 4, 6, 8, 10, 12]:
    pca = PCA(n_components=n_comp, random_state=42)
    Xtr_p = pca.fit_transform(X_train)
    Xte_p = pca.transform(X_test)
    var_exp = pca.explained_variance_ratio_.sum()
    print(f"  PCA (n={n_comp}, var={var_exp:.2f}):")
    for mname, model in models.items():
        res = evaluate_model(model, Xtr_p, y_train, Xte_p, y_test)
        results.append({
            "method": f"PCA (n={n_comp})",
            "model": mname,
            "n_features": n_comp,
            "selected_features": f"PCA components (var explained={var_exp:.2f})",
            **res,
        })
        print(f"    {mname.split(' ')[0]}: F1={res['f1']:.3f} ROC-AUC={res['roc_auc']:.3f}")

# -----------------------------------------------------------
# D. NO FEATURE SELECTION (all 13) - baseline reference
# -----------------------------------------------------------
print("\n--- D. ALL FEATURES (no selection) - reference ---")
for mname, model in models.items():
    res = evaluate_model(model, X_train, y_train, X_test, y_test)
    results.append({
        "method": "All features (none)",
        "model": mname,
        "n_features": 13,
        "selected_features": "all 13",
        **res,
    })
    print(f"  {mname}: F1={res['f1']:.3f} ROC-AUC={res['roc_auc']:.3f}")

# -----------------------------------------------------------
# Save and summarize
# -----------------------------------------------------------
res_df = pd.DataFrame(results)
res_df = res_df[["method", "model", "n_features", "f1", "precision", "recall", "roc_auc", "selected_features"]]
res_df = res_df.sort_values(["method", "model"], kind="stable")
res_df.to_csv(os.path.join(OUT, "phase2_feature_selection_results.csv"), index=False)

print("\n" + "=" * 70)
print("FEATURE SELECTION SUMMARY (best F1 per method)")
print("=" * 70)
best = res_df.loc[res_df.groupby("method")["f1"].idxmax()]
print(best[["method", "model", "n_features", "f1", "precision", "recall", "roc_auc"]]
      .round(4).to_string(index=False))

print("\n" + "=" * 70)
print("OVERALL BEST (by F1)")
print("=" * 70)
overall_best = res_df.loc[res_df["f1"].idxmax()]
for col in ["f1", "precision", "recall", "roc_auc"]:
    overall_best[col] = round(overall_best[col], 4)
print(overall_best.to_string())

print("\nSaved to data/processed/phase2_feature_selection_results.csv")
print("Done.")
