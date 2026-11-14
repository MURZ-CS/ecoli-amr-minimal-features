# Known issues and limitations

Found while reviewing the repository. Items marked **fixed** are resolved on the branch
named in the status column; the rest are open.

## Data and pipeline

| # | Issue | Detail | Status |
|---|---|---|---|
| 1 | `X_clean.npz` is not binary | Multi-allelic sites store the ALT allele index (max 5); about 1.43M of 6.96M non-zero entries are greater than 1. The "binary features, no scaling" decision in the notes only holds after collapsing to 0/1. | open; `cipro_phase2_common.py` collapses to 0/1 before modeling |
| 2 | Gene annotation is mostly empty | Only 337 of 166,538 rows in `features.csv` have `gene` / `protein_change`. `phase_c_feature_matrix.py` fills them only for sites that fail the allele-frequency prefilter, so common variants such as gyrA D87N (`LMHECDEF_04343:259`) are unannotated. | open |
| 3 | `n_strains_carrying` was the merged-column count | `features_clean.csv` and `feature_groups.csv` held the number of duplicate columns merged (usually 1), not the carrier count. | **fixed** on `bugfix/phase-c-d-pipeline-fixes` |
| 4 | Per-strain burden summed allele indices | `phase_d3_sample_qc.py` used `X.sum(axis=1)` (mean about 1415) instead of the carrier count (mean about 1170). | script **fixed**; committed `sample_qc.csv`, `strain_outlier_flags.csv` and `images/variants_per_strain_hist.png` predate the fix, so re-run D3 to refresh them |
| 5 | Step C7 could not run | `cipro_col_to_row` was undefined and parC S80I was listed at position 240 (the p.Ser80Arg site) instead of 239. | **fixed** on `bugfix/phase-c-d-pipeline-fixes` |
| 6 | Monolithic Phase D script is broken | `phase_d_feature_cleaning.py` uses `cipro_strains` and a `variant_idx` column that are never defined. Superseded by D1–D4. | documented in the script docstring |
| 7 | Raw data is not in the repository | Phases A–D and the trimethoprim feature build need the Zenodo download in `data/ecoli_7000_amr/`. | by design |
| 8 | Windows-only paths in Phase 1 scripts | `clean_labels.py`, `choose_antibiotic.py`, `link_labels.py`, `build_features.py`, `clean_features.py`, `eda.py`, `scaling.py`, `execute_notebooks.py`, `check_data.py`, `check_nb.py` and several other diagnostic scripts use `data\...` or `C:\Users\...` paths. | open for these scripts; Phase 2 scripts **fixed** on `bugfix/phase2-portable-paths` |

## Modeling

| # | Issue | Detail |
|---|---|---|
| 9 | Trimethoprim evaluation is optimistic | One 80/20 split of 700 strains (140 test); the "best" configuration is picked from about 60 configurations by test F1; differences of 0.02 F1 are a few samples. The README mentions stratified CV, but the scripts do not use it. |
| 10 | Trimethoprim feature selection is not fully reproducible | `mutual_info_classif` is not seeded in `phase2_featureselect.py`, so re-running changes the mutual-information rows (12 of 60 rows differed in a re-run) and the "random states fixed at 42" statement does not cover it. One PCA row also differed slightly with a newer scikit-learn. Baseline results and splits reproduce exactly. |
| 11 | Ciprofloxacin results use a random split | Related strains from the same lineage can sit in both train and test. See `PHASE2_CIPRO_SUMMARY.md` for the caveats and the suggested lineage-aware check. |
| 12 | Trimethoprim signal is weak by construction | The 13-feature matrix comes from the small resistance-gene VCF. Trimethoprim resistance is mostly driven by acquired *dfr* genes (presence/absence), which SNP calls against one reference do not capture. Phase B rejected it for this reason. |

## Documentation

| # | Issue | Detail |
|---|---|---|
| 13 | `README.md` describes only the trimethoprim pipeline | It reports 88,260 cleaned label rows (the current file has 88,368 after Phase A v2) and does not mention the ciprofloxacin pipeline or notebook 06. |
| 14 | `notebooks/06_eda.ipynb` heading | The class-balance section is titled "Trimethoprim" but shows ciprofloxacin data (78.4% susceptible / 21.6% resistant); the metadata section is marked pending. |
| 15 | `requirements.txt` is unpinned | Library versions differ between machines (for example, scikit-learn 1.8+ deprecates `penalty=` in `LogisticRegression`). |
