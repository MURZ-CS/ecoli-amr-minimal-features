# Phase 2 Notes -- AMR Prediction Modeling

**Target:** ciprofloxacin resistance in *E. coli*  
**Data:** 5,946 strains × 15,346 binary variant features  
**Split:** 80/20 stratified (4,756 train / 1,190 test)  
**Due:** 28 Nov 2026

---

## Baseline models

Ran three baseline classifiers on the full feature set, no selection yet.

| Model | F1 | Precision | Recall | ROC-AUC |
|-------|-----|-----------|--------|---------|
| Logistic Regression (L1) | 0.653 | 0.598 | 0.721 | 0.657 |
| Random Forest | 0.671 | 0.628 | 0.721 | 0.684 |
| XGBoost | 0.671 | 0.628 | 0.721 | 0.687 |

Models saved to `data/processed/phase2_model_*.pkl`.

## Feature selection comparison

Tried three approaches against each model:

- **Filter:** chi2 / mutual_info_classif, k in {3, 5, 7, 10, 13}
- **Embedded:** L1 Logistic (C in {0.01, 0.1, 1.0, 10.0}), XGBoost importances
- **PCA baseline:** n components in {2, 4, 6, 8, 10, 12} then model

Full results in `data/processed/phase2_feature_selection_results.csv`.

**Findings so far:**
- With only 13 trimethoprim features, feature selection barely moves the needle
- Best F1: PCA n=10 + XGBoost (0.676) -- essentially tied with the all-features baseline
- XGBoost importances are concentrated: LMHECDEF_03475:50 gets ~44% weight
- The known trimethoprim gene (dfrD) shows near-zero importance, matches Phase 1 EDA finding

## Performance notes

F1 around 0.65-0.68, ROC-AUC 0.66-0.69. Expected given:
- weak variant-phenotype signal (max freq difference ~7%)
- susceptible strains actually carry slightly more variants than resistant ones
- very small feature set (13 features)

## Reproducibility

All seeds fixed at 42. Split indices saved to `data/processed/phase2_idx_*.npy`.

Re-run order:
1. `phase2_split.py` -- train/test split
2. `phase2_baseline.py` -- baseline models
3. `phase2_featureselect.py` -- feature selection sweep

---
*Note: These results are for the old trimethoprim pipeline (now superseded). Phase 2 will re-run on ciprofloxacin using the pipeline in the main notebooks.*
