"""
Phase 2 (ciprofloxacin): how few features are enough?
=====================================================
Ranks the 15,346 variant columns using the TRAINING strains only, then trains
models on the top-k columns and scores them on the held-out test strains.

Two rankings:
    xgb_importance - gain importance from an XGBoost model fitted on the training strains
    chi2           - chi-squared score against the label (training strains)
Two models per ranking: L1 logistic regression and XGBoost.

The curve is descriptive: k is not tuned on the test strains. Reference lines
show the 3-mutation known rule and the full-feature XGBoost model.

Outputs:
    data/processed/phase2_cipro_minimal_features_results.csv
    images/cipro_minimal_features_curve.png

Run from the repository root (after cipro_phase2_baseline.py):
    python cipro_phase2_minimal_features.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from cipro_phase2_common import (
    IMAGES,
    PROC,
    RANDOM_STATE,
    known_site_columns,
    load_cipro_data,
    score,
    stratified_split,
)

KS = [1, 2, 3, 5, 10, 20, 50, 100, 500, 1000]

print("=" * 70)
print("PHASE 2 (CIPROFLOXACIN): MINIMAL FEATURE SWEEP")
print("=" * 70)

X, y, features = load_cipro_data()
idx_train, idx_test = stratified_split(y)
X_train, X_test = X[idx_train], X[idx_test]
y_train, y_test = y[idx_train], y[idx_test]
known_cols = set(known_site_columns(features).values())
spw = (y_train == 0).sum() / (y_train == 1).sum()


def make_xgb():
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, scale_pos_weight=spw,
                         tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, eval_metric="logloss")


def make_lr():
    return LogisticRegression(penalty="l1", solver="liblinear", C=1.0, class_weight="balanced",
                              max_iter=1000, random_state=RANDOM_STATE)


MODELS = {"XGBoost": make_xgb, "Logistic Regression (L1)": make_lr}

# ------------------------------------------------------------------
# Rank columns on the training strains only
# ------------------------------------------------------------------
print("\nRanking columns on the training strains...")
xgb_rank_model = make_xgb().fit(X_train, y_train)
chi2_scores = np.nan_to_num(chi2(X_train, y_train)[0], nan=-np.inf)
rankings = {
    "xgb_importance": np.argsort(-xgb_rank_model.feature_importances_, kind="stable"),
    "chi2": np.argsort(-chi2_scores, kind="stable"),
}
for name, order in rankings.items():
    print(f"  {name}: top-3 columns {order[:3].tolist()} "
          f"(known sites in top-10: {len(known_cols & set(order[:10].tolist()))}/3)")

# ------------------------------------------------------------------
# Sweep k
# ------------------------------------------------------------------
rows = []
for ranking, order in rankings.items():
    for k in KS:
        cols = order[:k]
        for model_name, factory in MODELS.items():
            model = factory().fit(X_train[:, cols], y_train)
            res = score(y_test, model.predict(X_test[:, cols]), model.predict_proba(X_test[:, cols])[:, 1])
            rows.append({"ranking": ranking, "model": model_name, "k": k,
                         "known_sites_included": len(known_cols & set(cols.tolist())), **res})
        last = [r for r in rows if r["ranking"] == ranking and r["k"] == k]
        print(f"  {ranking:<15} k={k:<5} " + " | ".join(f"{r['model'].split(' ')[0]} F1={r['f1']:.3f}" for r in last))

results = pd.DataFrame(rows)
results.to_csv(os.path.join(PROC, "phase2_cipro_minimal_features_results.csv"), index=False)

# Reference points
known_pred = (np.asarray(X_test[:, sorted(known_cols)].sum(axis=1)).ravel() > 0).astype(int)
rule_f1 = score(y_test, known_pred, known_pred)["f1"]
full_xgb = make_xgb().fit(X_train, y_train)
full_f1 = score(y_test, full_xgb.predict(X_test), full_xgb.predict_proba(X_test)[:, 1])["f1"]
print(f"\nReference: known 3-mutation rule F1={rule_f1:.3f} | full-feature XGBoost F1={full_f1:.3f}")

# ------------------------------------------------------------------
# Plot (light-mode palette, validated with the dataviz validator:
# blue/orange adjacent-pair CVD dE 24.7, normal-vision dE 33.6)
# ------------------------------------------------------------------
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
MODEL_COLOR = {"XGBoost": "#2a78d6", "Logistic Regression (L1)": "#eb6834"}
RANK_STYLE = {"xgb_importance": ("-", "o", "XGBoost-ranked"), "chi2": ("--", "s", "chi2-ranked")}

fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
for (ranking, model_name), grp in results.groupby(["ranking", "model"]):
    ls, marker, rank_label = RANK_STYLE[ranking]
    grp = grp.sort_values("k")
    ax.plot(grp["k"], grp["f1"], ls=ls, marker=marker, lw=2, ms=6,
            color=MODEL_COLOR[model_name], markeredgecolor=SURFACE, markeredgewidth=1.5,
            label=f"{model_name.split(' (')[0]}, {rank_label}")
Y_MIN = 0.86  # zoomed: every curve sits in 0.94-0.97, so a 0-1 axis would hide the differences
ax.axhline(rule_f1, color=INK2, lw=1.2, ls=":")
ax.annotate(f"known 3-mutation rule ({rule_f1:.3f})", (KS[-1], rule_f1), xytext=(0, -5),
            textcoords="offset points", ha="right", va="top", fontsize=9, color=INK2)
ax.axhline(full_f1, color=MUTED, lw=1.2, ls=":")
ax.annotate(f"all 15,346 features, XGBoost ({full_f1:.3f})", (KS[0], full_f1), xytext=(0, 14),
            textcoords="offset points", ha="left", va="bottom", fontsize=9, color=INK2)

ax.set_xscale("log")
ax.set_xticks(KS)
ax.set_xticklabels([str(k) for k in KS])
ax.minorticks_off()
ax.set_ylim(Y_MIN, 1.0)
ax.set_xlabel("Number of features (top-k, ranked on training strains)", color=INK2)
ax.set_ylabel(f"Test F1, resistant class (axis starts at {Y_MIN})", color=INK2)
ax.set_title("Ciprofloxacin: test F1 vs number of variant features", loc="left", color=INK, fontsize=12)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(AXIS)
ax.tick_params(colors=MUTED)
legend = ax.legend(loc="lower center", ncol=2, frameon=False, fontsize=9, handlelength=3.5)
for text in legend.get_texts():
    text.set_color(INK2)

os.makedirs(IMAGES, exist_ok=True)
fig.tight_layout()
fig.savefig(os.path.join(IMAGES, "cipro_minimal_features_curve.png"), dpi=150, facecolor=SURFACE)
plt.close(fig)

print("\nSaved phase2_cipro_minimal_features_results.csv and images/cipro_minimal_features_curve.png")
