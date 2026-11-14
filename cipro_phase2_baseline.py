"""
Phase 2 (ciprofloxacin): known-mutation rule and full-feature baselines
=======================================================================
Uses the Phase D output (5,946 strains x 15,346 variant columns, 21.6% resistant).

1. Known-mutation rule: predict resistant if a strain carries any of gyrA S83L,
   gyrA D87N or parC S80I. Nothing is fitted, so it is scored on the held-out
   test strains and, for reference, on all strains.
2. Full-feature models: L1 logistic regression, random forest and XGBoost on all
   15,346 columns. Hyper-parameters are fixed except the L1 strength, which is
   chosen by 5-fold CV F1 on the training strains only. The test strains are only
   used for the final scores.

Outputs (data/processed/):
    phase2_cipro_idx_train.npy, phase2_cipro_idx_test.npy
    phase2_cipro_baseline_results.csv
    phase2_cipro_top_features.csv

Run from the repository root:  python cipro_phase2_baseline.py
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from cipro_phase2_common import (
    PROC,
    RANDOM_STATE,
    feature_label,
    known_site_columns,
    load_cipro_data,
    score,
    stratified_split,
)

print("=" * 70)
print("PHASE 2 (CIPROFLOXACIN): BASELINES")
print("=" * 70)

X, y, features = load_cipro_data()
idx_train, idx_test = stratified_split(y)
X_train, X_test = X[idx_train], X[idx_test]
y_train, y_test = y[idx_train], y[idx_test]

np.save(os.path.join(PROC, "phase2_cipro_idx_train.npy"), idx_train)
np.save(os.path.join(PROC, "phase2_cipro_idx_test.npy"), idx_test)

print(f"Matrix: {X.shape[0]} strains x {X.shape[1]} variant columns")
print(f"Train: {len(y_train)} ({y_train.mean():.1%} resistant) | Test: {len(y_test)} ({y_test.mean():.1%} resistant)")

rows = []

# ------------------------------------------------------------------
# 1. Known-mutation rule (no fitting)
# ------------------------------------------------------------------
print("\n--- Known-mutation rule ---")
known = known_site_columns(features)


def rule_prediction(matrix, columns):
    """1 if the strain carries the ALT allele at any of the given columns."""
    return (np.asarray(matrix[:, columns].sum(axis=1)).ravel() > 0).astype(int)


rules = {"Rule: any of 3 known": list(known.values())}
rules.update({f"Rule: {name} only": [col] for name, col in known.items()})

for rule_name, cols in rules.items():
    pred_test = rule_prediction(X_test, cols)
    res = score(y_test, pred_test, pred_test)
    rows.append({"model": rule_name, "n_features_used": len(cols),
                 "cv_f1_mean": np.nan, "cv_f1_std": np.nan, **res, "notes": "test strains, no fitting"})
    print(f"  {rule_name:<28} F1={res['f1']:.3f} P={res['precision']:.3f} R={res['recall']:.3f}")

pred_all = rule_prediction(X, rules["Rule: any of 3 known"])
res_all = score(y, pred_all, pred_all)
rows.append({"model": "Rule: any of 3 known (all strains)", "n_features_used": 3,
             "cv_f1_mean": np.nan, "cv_f1_std": np.nan, **res_all,
             "notes": "all 5,946 strains, for reference"})
print(f"  {'Rule: any of 3 (all strains)':<28} F1={res_all['f1']:.3f} P={res_all['precision']:.3f} R={res_all['recall']:.3f}")

# ------------------------------------------------------------------
# 2. Full-feature models
# ------------------------------------------------------------------
print("\n--- Full-feature models (15,346 columns) ---")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
spw = (y_train == 0).sum() / (y_train == 1).sum()
top_feature_rows = []


def record(name, model, cv_mean, cv_std, importances, notes=""):
    """Score a fitted model on the test strains and store its top features."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    res = score(y_test, y_pred, y_prob)
    n_used = int((importances != 0).sum())
    rows.append({"model": name, "n_features_used": n_used, "cv_f1_mean": cv_mean,
                 "cv_f1_std": cv_std, **res, "notes": notes})
    print(f"  {name:<26} CV F1={cv_mean:.3f}+/-{cv_std:.3f} | test F1={res['f1']:.3f} "
          f"P={res['precision']:.3f} R={res['recall']:.3f} AUC={res['roc_auc']:.3f} | {n_used} features used")
    for rank, col in enumerate(np.argsort(-np.abs(importances))[:20], start=1):
        if importances[col] == 0:
            break
        top_feature_rows.append({"model": name, "rank": rank, "column": int(col),
                                 "feature": feature_label(features, col),
                                 "importance": float(importances[col]),
                                 "is_known_site": int(col) in known.values()})


# Logistic regression (L1): choose C by CV F1 on the training strains
t0 = time.time()
lr_search = GridSearchCV(
    LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced",
                       max_iter=1000, random_state=RANDOM_STATE),
    param_grid={"C": [0.01, 0.03, 0.1, 0.3, 1.0]},
    scoring="f1", cv=cv, n_jobs=1,  # in-process so the warning filter in cipro_phase2_common applies
)
lr_search.fit(X_train, y_train)
best = lr_search.best_index_
record("Logistic Regression (L1)", lr_search.best_estimator_,
       lr_search.cv_results_["mean_test_score"][best], lr_search.cv_results_["std_test_score"][best],
       lr_search.best_estimator_.coef_[0], notes=f"C={lr_search.best_params_['C']} chosen by CV")
print(f"    ({time.time() - t0:.0f}s)")

# Random forest
t0 = time.time()
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                            random_state=RANDOM_STATE, n_jobs=-1)
rf_cv = cross_val_score(rf, X_train, y_train, cv=cv, scoring="f1")
rf.fit(X_train, y_train)
record("Random Forest", rf, rf_cv.mean(), rf_cv.std(), rf.feature_importances_)
print(f"    ({time.time() - t0:.0f}s)")

# XGBoost
t0 = time.time()
xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, scale_pos_weight=spw,
                    tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, eval_metric="logloss")
xgb_cv = cross_val_score(xgb, X_train, y_train, cv=cv, scoring="f1")
xgb.fit(X_train, y_train)
record("XGBoost", xgb, xgb_cv.mean(), xgb_cv.std(), xgb.feature_importances_)
print(f"    ({time.time() - t0:.0f}s)")

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------
results = pd.DataFrame(rows)[["model", "n_features_used", "cv_f1_mean", "cv_f1_std",
                              "f1", "precision", "recall", "roc_auc", "notes"]]
results.to_csv(os.path.join(PROC, "phase2_cipro_baseline_results.csv"), index=False)
pd.DataFrame(top_feature_rows).to_csv(os.path.join(PROC, "phase2_cipro_top_features.csv"), index=False)

print("\n" + "=" * 70)
print("RESULTS (test strains unless noted)")
print("=" * 70)
print(results.drop(columns="notes").round(3).to_string(index=False))

print("\nTop 5 XGBoost features:")
for r in [r for r in top_feature_rows if r["model"] == "XGBoost"][:5]:
    print(f"  {r['rank']}. {r['feature']}  importance={r['importance']:.3f}"
          f"{'  <- known site' if r['is_known_site'] else ''}")
print("\nSaved phase2_cipro_baseline_results.csv and phase2_cipro_top_features.csv to data/processed/")
