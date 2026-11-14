# Phase 2 Summary — Ciprofloxacin

Companion to `PHASE2_SUMMARY.md` (trimethoprim). Phase B selected ciprofloxacin as the
primary antibiotic because its resistance is SNP-driven (gyrA / parC), so this is the
dataset on which "minimal features" can be tested properly.

**Target:** ciprofloxacin resistance in *E. coli* (1 = resistant)
**Data:** 5,946 strains × 15,346 variant columns (Phase D output, `X_clean.npz`), 1,286 resistant / 4,660 susceptible (21.6%)
**Split:** 4,756 train / 1,190 test (stratified, seed 42; 257 resistant strains in the test set)
**Features:** `X_clean.npz` stores the ALT allele index, so it is collapsed to 0/1 (strain carries the ALT allele or not) before modeling.

## How to reproduce

Run from the repository root with the Phase D files in `data/processed/`:

```
python cipro_phase2_baseline.py          # rule + full-feature models
python cipro_phase2_minimal_features.py  # top-k sweep and plot
```

`cipro_phase2_common.py` holds the loader, split and metric helpers. Each script runs in
roughly a minute on a laptop. Requires `xgboost` and `scikit-learn` (see `requirements.txt`).

## 1. Baselines

Hyper-parameters are fixed except the L1 strength (`C = 0.1`, chosen by 5-fold CV F1 on
the training strains). CV is on the training strains only; test scores are on the held-out 20%.

| Model | Features used | CV F1 (train) | Test F1 | Precision | Recall | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression (L1) | 60 | 0.961 ± 0.010 | 0.955 | 0.964 | 0.946 | 0.989 |
| Random Forest | 13,076 | 0.934 ± 0.014 | 0.941 | 0.991 | 0.895 | 0.980 |
| XGBoost | 807 | 0.963 ± 0.011 | 0.957 | 0.968 | 0.946 | 0.989 |

## 2. Known-mutation rules (nothing fitted)

Predict resistant if the strain carries the substitution. Scored on the test strains.

| Rule | F1 | Precision | Recall |
|---|---|---|---|
| parC S80I only | 0.958 | 0.984 | 0.934 |
| gyrA D87N only | 0.945 | 0.983 | 0.911 |
| gyrA S83L only | 0.890 | 0.818 | 0.977 |
| any of the three | 0.884 | 0.807 | 0.977 |

gyrA S83L is carried by about 6% of susceptible strains (293 of 4,660), which is why it
adds recall but costs precision. D87N and S80I are rare in susceptible strains (about 0.5–0.6%).
"Any of three" is therefore worse than a single well-chosen site.

## 3. How few features are enough?

Columns are ranked on the training strains only (XGBoost gain importance or chi²), then a
model is trained on the top-k columns and scored on the test strains
(`phase2_cipro_minimal_features_results.csv`, `images/cipro_minimal_features_curve.png`).

- **A single feature matches the full model.** The top-ranked column under both rankings is
  parC S80I (`LMHECDEF_01124:239>T`): test F1 0.958 with k = 1, against 0.957 for XGBoost on all
  15,346 columns. Chi² ranking then holds F1 at 0.962 for k = 3 to 20.
- The L1 model's three largest coefficients are gyrA S83L, parC S80I and gyrA D87N
  (`phase2_cipro_top_features.csv`), so the models recover the known resistance sites
  without being told about them.
- Adding more features does not help: test F1 stays within 0.94–0.964 from k = 1 to k = 1000.

## 4. Caveats — read before quoting these numbers

- **Differences are within noise.** With 257 resistant test strains, F1 has a standard error
  of roughly ±0.01–0.015. The spread between 0.94 and 0.964 is not meaningful; the finding is
  that nothing beats a single feature by a margin larger than noise.
- **Random split, related strains.** Resistant and susceptible strains come from clonal
  lineages, and a random split puts close relatives in both train and test. Scores are probably
  optimistic for genuinely new lineages. A lineage-aware split (for example grouping strains by
  clustering on the variant matrix) is the next robustness check.
- **Single split.** There is no repeated or nested CV for the top-k sweep; k is not tuned on
  the test set, but the sweep is descriptive, not a selection procedure.
- **Missing genotypes are treated as reference.** `notebooks/06_eda.ipynb` reports missingness
  balanced between classes (about 75.5% vs 75.6%), which supports but does not prove this assumption.
- **Multi-allelic sites** have one column per ALT allele, so collapsing the stored allele
  index to 0/1 still records which allele a strain carries.
- Trimethoprim results in `PHASE2_SUMMARY.md` are unchanged. That data came from a different
  VCF and feature set and is not comparable number-for-number.

## Files

| File | Content |
|---|---|
| `cipro_phase2_common.py` | loader, split, known-site columns, metrics |
| `cipro_phase2_baseline.py` | rule + full-feature models |
| `cipro_phase2_minimal_features.py` | top-k sweep and plot |
| `data/processed/phase2_cipro_baseline_results.csv` | table in sections 1–2 |
| `data/processed/phase2_cipro_minimal_features_results.csv` | top-k sweep |
| `data/processed/phase2_cipro_top_features.csv` | top 20 features per model |
| `data/processed/phase2_cipro_idx_{train,test}.npy` | split indices |
| `images/cipro_minimal_features_curve.png` | F1 vs k |
