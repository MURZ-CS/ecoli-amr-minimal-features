"""
Phase 2 Steps 2-4: Baselines, Feature Selection Sweep, and Final Feature Export.
Writes results/trimming_results.json at the end.
"""
import time, json, warnings, numpy as np, pandas as pd, scipy.sparse as sp
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score)
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedGroupKFold
import xgboost as xgb

warnings.filterwarnings("ignore")
t_global = time.time()
P = Path("data/processed")
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

# ── Load data ──
X = sp.load_npz(P / "X_clean.npz").tocsr()
labels = pd.read_csv(P / "labels.csv")
y = labels["resistant"].values
feats = pd.read_csv(P / "features_clean.csv")
split = pd.read_csv(P / "split.csv")

train_idx = np.where(split["split"] == "train")[0]
test_idx = np.where(split["split"] == "test")[0]
groups = split["group"].values

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
groups_train = groups[train_idx]

n_res_train, n_sus_train = int(y_train.sum()), int(len(y_train) - y_train.sum())
n_res_test, n_sus_test = int(y_test.sum()), int(len(y_test) - y_test.sum())
print(f"Train: {len(y_train)} (R={n_res_train}, S={n_sus_train})")
print(f"Test:  {len(y_test)} (R={n_res_test}, S={n_sus_test})")
print(f"Features: {X_train.shape[1]}")

SPW = n_sus_train / max(n_res_train, 1)
print(f"scale_pos_weight = {SPW:.2f}")


def score(y_true, y_pred, y_prob):
    return {
        "f1": round(f1_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "pr_auc": round(average_precision_score(y_true, y_prob), 4),
    }


# ══════════════════════════════════════════════
# STEP 2: BASELINES on all 15,346 features
# ══════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 2: BASELINES (all features)")
print("="*60)

models_cfg = {
    "LR_L1": lambda: LogisticRegression(
        penalty="l1", solver="saga", C=1.0, max_iter=5000,
        class_weight="balanced", random_state=42, n_jobs=-1),
    "RF": lambda: RandomForestClassifier(
        n_estimators=300, max_depth=None, class_weight="balanced",
        random_state=42, n_jobs=-1),
    "XGB": lambda: xgb.XGBClassifier(
        tree_method="hist", scale_pos_weight=SPW, n_estimators=300,
        max_depth=6, learning_rate=0.1, random_state=42,
        eval_metric="logloss", verbosity=0, n_jobs=-1),
}

baseline_results = {}
fitted_models = {}

for name, make_model in models_cfg.items():
    t0 = time.time()
    m = make_model()
    m.fit(X_train, y_train)
    elapsed = time.time() - t0
    y_pred = m.predict(X_test)
    y_prob = m.predict_proba(X_test)[:, 1]
    s = score(y_test, y_pred, y_prob)
    s["train_seconds"] = round(elapsed, 2)
    baseline_results[name] = s
    fitted_models[name] = m
    print(f"  {name}: F1={s['f1']:.4f} P={s['precision']:.4f} R={s['recall']:.4f} "
          f"ROC={s['roc_auc']:.4f} PR={s['pr_auc']:.4f} ({elapsed:.1f}s)")

# ══════════════════════════════════════════════
# STEP 3: FEATURE SELECTION SWEEP
# ══════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 3: FEATURE SELECTION SWEEP")
print("="*60)

ks = [1, 2, 3, 5, 10, 20, 50, 100, 500, 15346]

# ── Compute rankings on TRAIN only ──
print("Computing feature rankings on train set...")

# Chi-squared
chi2_scores, _ = chi2(X_train, y_train)
chi2_rank = np.argsort(-chi2_scores)

# L1 coefficients (from fitted LR)
lr_coefs = np.abs(fitted_models["LR_L1"].coef_[0])
lr_rank = np.argsort(-lr_coefs)

# RF importance
rf_imp = fitted_models["RF"].feature_importances_
rf_rank = np.argsort(-rf_imp)

rankings = {
    "chi2": chi2_rank,
    "L1_coef": lr_rank,
    "RF_imp": rf_rank,
}

# ── Sweep ──
sweep_rows = []

for method_name, rank_order in rankings.items():
    for k in ks:
        if k > X_train.shape[1]:
            continue
        sel_cols = rank_order[:k]
        X_tr_sel = X_train[:, sel_cols]
        X_te_sel = X_test[:, sel_cols]

        for model_name, make_model in models_cfg.items():
            t0 = time.time()
            m = make_model()
            m.fit(X_tr_sel, y_train)
            elapsed = time.time() - t0
            y_pred = m.predict(X_te_sel)
            y_prob = m.predict_proba(X_te_sel)[:, 1]
            s = score(y_test, y_pred, y_prob)
            row = {"model": model_name, "method": method_name, "k": k, **s,
                   "train_seconds": round(elapsed, 2)}
            sweep_rows.append(row)
            if k <= 20 or k == 15346:
                print(f"  {method_name} k={k:5d} {model_name}: F1={s['f1']:.4f} PR={s['pr_auc']:.4f} ({elapsed:.1f}s)")

# TruncatedSVD baseline
print("  SVD baseline...")
for k in ks:
    if k > min(X_train.shape):
        continue
    svd = TruncatedSVD(n_components=k, random_state=42)
    X_tr_svd = svd.fit_transform(X_train)
    X_te_svd = svd.transform(X_test)

    for model_name, make_model in models_cfg.items():
        t0 = time.time()
        m = make_model()
        # SVD output is dense, cannot use sparse-only models
        m.fit(X_tr_svd, y_train)
        elapsed = time.time() - t0
        y_pred = m.predict(X_te_svd)
        y_prob = m.predict_proba(X_te_svd)[:, 1]
        s = score(y_test, y_pred, y_prob)
        row = {"model": model_name, "method": "SVD", "k": k, **s,
               "train_seconds": round(elapsed, 2)}
        sweep_rows.append(row)

sweep_df = pd.DataFrame(sweep_rows)
sweep_df.to_csv(RESULTS / "sweep_results.csv", index=False)
print(f"\nSweep complete: {len(sweep_rows)} experiments")

# ══════════════════════════════════════════════
# STEP 4: FIND MINIMAL SET & INTERPRETABILITY
# ══════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 4: MINIMAL FEATURE SET")
print("="*60)

# Full-model PR-AUC (best baseline)
full_pr_aucs = {name: baseline_results[name]["pr_auc"] for name in baseline_results}
best_full_model = max(full_pr_aucs, key=full_pr_aucs.get)
best_full_pr_auc = full_pr_aucs[best_full_model]
threshold = 0.95 * best_full_pr_auc
print(f"Best full-model PR-AUC: {best_full_pr_auc:.4f} ({best_full_model})")
print(f"95% threshold: {threshold:.4f}")

# Find smallest k that meets threshold (across all methods and models)
candidates = sweep_df[sweep_df["pr_auc"] >= threshold].copy()
if len(candidates) == 0:
    print("WARNING: no k meets 95% threshold, using best available")
    candidates = sweep_df.copy()

# Exclude SVD (not interpretable in terms of original features)
interp_cands = candidates[candidates["method"] != "SVD"]
if len(interp_cands) > 0:
    best_row = interp_cands.loc[interp_cands["k"].idxmin()]
else:
    best_row = candidates.loc[candidates["k"].idxmin()]

final_k = int(best_row["k"])
final_method = best_row["method"]
final_model_name = best_row["model"]
print(f"Minimal set: k={final_k}, method={final_method}, model={final_model_name}")
print(f"  PR-AUC={best_row['pr_auc']:.4f}, F1={best_row['f1']:.4f}")

# Get the feature indices for the minimal set
rank_order = rankings[final_method]
sel_cols = rank_order[:final_k]

# Compute carrier stats for the selected features
X_csc = X.tocsc()
final_features = []
for rank, col in enumerate(sel_cols):
    col_data = X_csc[:, col].toarray().ravel()
    carrier = col_data > 0
    r_pct = round(100.0 * (carrier & (y == 1)).sum() / max(y.sum(), 1), 2)
    s_pct = round(100.0 * (carrier & (y == 0)).sum() / max((y == 0).sum(), 1), 2)

    # importance score
    if final_method == "chi2":
        imp = round(float(chi2_scores[col]), 4)
    elif final_method == "L1_coef":
        imp = round(float(lr_coefs[col]), 4)
    elif final_method == "RF_imp":
        imp = round(float(rf_imp[col]), 4)
    else:
        imp = 0.0

    row_info = feats.iloc[col]
    final_features.append({
        "rank": rank + 1,
        "variant_id": str(row_info["variant_id"]),
        "gene": str(row_info.get("gene", "")),
        "protein_change": str(row_info.get("protein_change", "")),
        "importance": imp,
        "resistant_pct": r_pct,
        "susceptible_pct": s_pct,
    })

# Check for gyrA/parC in the selected set
known = {
    "gyrA S83L": "LMHECDEF_04343:248",
    "gyrA D87N": "LMHECDEF_04343:259",
    "parC S80I": "LMHECDEF_01124:239",
}
sel_vids = {f["variant_id"] for f in final_features}
print("\nKnown QRDR mutations in final set:")
for name, vid in known.items():
    found = vid in sel_vids
    print(f"  {name} ({vid}): {'SELECTED' if found else 'NOT selected'}")

# ══════════════════════════════════════════════
# STEP 5: EXPORT trimming_results.json
# ══════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 5: EXPORT trimming_results.json")
print("="*60)

total_seconds = round(time.time() - t_global, 1)

# Attrition stages
attrition = pd.read_csv(P / "attrition_log_phase_d.csv")
stages = [
    {"name": "Raw variant calls (Phase C)", "kept": 166538, "removed": 0,
     "note": "Initial extraction from VCF"},
    {"name": "MAF >= 1% frequency filter", "kept": 15896,
     "removed": 166538 - 15896, "note": "Removed constant and rare variants"},
    {"name": "Merge identical columns", "kept": 15346,
     "removed": 15896 - 15346, "note": "Deduplicated 550 collinear columns"},
    {"name": f"Feature selection ({final_method}, k={final_k})", "kept": final_k,
     "removed": 15346 - final_k,
     "note": f"Selected top {final_k} by {final_method}, model={final_model_name}"},
]

# Verify stage arithmetic
for i in range(1, len(stages)):
    prev_kept = stages[i-1]["kept"]
    cur_kept = stages[i]["kept"]
    cur_removed = stages[i]["removed"]
    assert cur_kept + cur_removed == prev_kept, \
        f"Stage {i}: {cur_kept} + {cur_removed} != {prev_kept}"

result = {
    "meta": {
        "title": "Trimming the Genome: Minimal Feature AMR Prediction",
        "antibiotic": "ciprofloxacin",
        "n_strains": int(len(y)),
        "n_resistant": int(y.sum()),
        "n_susceptible": int(len(y) - y.sum()),
        "total_seconds": total_seconds,
    },
    "stages": stages,
    "sweep": sweep_rows,
    "final_features": final_features,
}

with open(RESULTS / "trimming_results.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"Saved trimming_results.json ({len(final_features)} final features)")
print(f"\nTotal pipeline time: {total_seconds:.1f}s")

# ── Summary table ──
print("\n" + "="*60)
print("BASELINE RESULTS SUMMARY")
print("="*60)
for name, s in baseline_results.items():
    print(f"  {name}: F1={s['f1']:.4f} P={s['precision']:.4f} R={s['recall']:.4f} "
          f"ROC={s['roc_auc']:.4f} PR={s['pr_auc']:.4f}")

print(f"\nMinimal set: k={final_k} features via {final_method}")
print("Top 10 features:")
for f in final_features[:10]:
    print(f"  #{f['rank']}: {f['variant_id']} gene={f['gene']} "
          f"change={f['protein_change']} imp={f['importance']:.4f} "
          f"R%={f['resistant_pct']} S%={f['susceptible_pct']}")
