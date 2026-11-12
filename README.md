# ecoli-amr-minimal-features

## Problem statement
Predict antibiotic resistance in *Escherichia coli* directly from its genome using as few genomic features as possible.

Lab-based antibiotic susceptibility testing is slow (culture-based, takes days). Predicting resistance from genome sequence would be much faster, but most studies feed millions of genetic variants into black-box models. Our goal: find the **minimal set of genomic features** that still gives useful predictive performance, keeping the model interpretable and cheap.

## Project phases
| Phase | Content | Due | Status |
|-------|---------|-----|--------|
| **Phase 1** | Data cleaning, EDA, visualizations, written insights, scaling decision. **No modeling.** | 10 Nov 2026 | ✅ Done |
| **Phase 2** | Train Logistic Regression (L1), Random Forest, XGBoost; compare filter/embedded/PCA feature selection; evaluate F1, precision, recall, ROC-AUC. | 28 Nov 2026 | ✅ Done |
| Stretch goal | External validation on another *E. coli* dataset | — | ⚠️ Not feasible (no external phenotype+variant dataset available) |

## Phase 2 results (trimethoprim, 700 strains × 13 variants, 560 train / 140 test)

| Model | F1 | Precision | Recall | ROC-AUC |
|-------|-----|-----------|--------|---------|
| Logistic Regression (L1) | 0.653 | 0.598 | 0.721 | 0.657 |
| Random Forest | 0.671 | 0.628 | 0.721 | 0.684 |
| XGBoost | 0.671 | 0.628 | 0.721 | 0.687 |

**Feature selection:** Filter (chi2/MI), Embedded (L1 LR, XGB importance), PCA baseline — little improvement over all-features baseline (only 13 features). Best: PCA n=10 + XGBoost (F1 0.676) and Embedded L1 C=1.0 + RF/XGB (F1 0.676).

**Top XGBoost features:** LMHECDEF_03475:50 (0.44), LMHECDEF_03475:46 (0.17), LMHECDEF_03475:374 (0.12). drfD variants show no importance.

Performance is modest (weak signal, as expected from Phase 1). Details: `PHASE2_SUMMARY.md`, `data/processed/phase2_*_results.csv`.

## Dataset
- **Source:** Arcadia Science dataset — Zenodo DOI [10.5281/zenodo.12692732](https://doi.org/10.5281/zenodo.12692732)
- **Scale:** 7,000+ *E. coli* strains, ~2.4 million variants, antibiotic resistance phenotypes for ~50+ antibiotics
- **Raw data:** Too large for GitHub (git-ignored). Extracted locally under `data/ecoli_7000_amr/`
- **Download:** [Zenodo 10.5281/zenodo.12692732](https://doi.org/10.5281/zenodo.12692732)

## Key input files (raw, git-ignored)
| File | Description |
|------|-------------|
| `data/ecoli_7000_amr/dataset_analysis/data/dataset_analysis/BVBRC_genome_amr_May31.csv` (~30 MB) | AMR labels per strain × antibiotic |
| `data/ecoli_7000_amr/dataset_analysis/data/antimicrobial_resistance_analysis/SRA_to_genome_name.csv` | SRA accession → genome name mapping |
| `data/ecoli_7000_amr/dataset_analysis/data/antimicrobial_resistance_analysis/resistance_output.non_silent.vcf.gz` (~0.3 MB) | Non-silent variants in known resistance genes |
| `data/ecoli_7000_amr/dataset_generation/results/vcf/output.non_silent.vcf.gz` (~315 MB) | All non-silent variants (not used in Phase 1) |

## Repo structure
```
data/                  Raw + processed data (git-ignored except processed small CSVs)
  processed/           Cleaned, model-ready CSV files (committed)
    amr_labels_clean.csv          Cleaned AMR labels (88,260 rows)
    trimethoprim_labels.csv       Trimethoprim labels (1,204 strains)
    trimethoprim_linked.csv       Linked VCF + label strains (700 strains)
    trimethoprim_feature_matrix_clean.csv  Final feature matrix (700 × 13 variants)
    scaling_decision.txt          Scaling decision note
images/                EDA plots (committed)
notebooks/             Jupyter notebooks (committed)
  01_cleaning.ipynb    Label cleaning
  02_eda.ipynb         Antibiotic choice + class balance
  03_preprocessing.ipynb Feature matrix build + cleaning
venv/                  Python virtual environment (git-ignored)
requirements.txt       Python dependencies
.gitignore             Git ignore rules
README.md              This file
```

## Cleaning summary (Phase 1)
1. **Labels:** 195,795 raw rows → 88,260 cleaned rows (8,803 strains, 77 antibiotics). Removed exact duplicates, missing phenotypes, `Intermediate` values, and resolved conflicting labels by majority vote (ties dropped).
2. **Antibiotic chosen:** trimethoprim — most balanced split (528 Resistant / 676 Susceptible = 43.9% resistant) among antibiotics with 1,000+ labeled strains.
3. **Feature matrix:** Parsed 144 resistance-gene variants from VCF, linked to 700 strains with trimethoprim labels. Removed constant/near-constant variants → **13 binary 0/1 features**, 0% missing, well-balanced target (48.7% resistant).
4. **Scaling:** Not applied — binary features are already on a common 0–1 scale; Logistic Regression (L1), Random Forest, and XGBoost handle them natively.

## How to run the notebooks
1. Activate the environment:
   ```
   venv\Scripts\Activate.ps1
   ```
2. Install dependencies (already in `requirements.txt`):
   ```
   pip install -r requirements.txt
   ```
3. Run the notebooks in order:
   - `notebooks/01_cleaning.ipynb` — produces `data/processed/amr_labels_clean.csv`
   - `notebooks/02_eda.ipynb` — produces `data/processed/trimethoprim_labels.csv`
   - `notebooks/03_preprocessing.ipynb` — produces `data/processed/trimethoprim_feature_matrix_clean.csv`

All notebooks are pre-executed so outputs are visible directly.

## Key findings (Phase 1)
- Trimethoprim target is well balanced (48.7% resistant) — suitable for a first classification model.
- After cleaning, only **13 variant features** remain for 700 strains (features << samples — low overfitting risk, good for interpretable modeling).
- Mean variants per strain: 1.00. Surprisingly, susceptible strains carry slightly more variants (1.19) than resistant strains (0.80).
- The top resistance-associated variant (FCDKFLAE_04147:572, tet_3 gene) shows only a +7.3% frequency difference — weak individual signal, motivating the Phase 2 model comparison.
- drfD variants (the known trimethoprim resistance gene) show **no** resistance association in this subset — present equally in resistant and susceptible strains.

## Next steps (Phase 2)
- Train Logistic Regression (L1), Random Forest, XGBoost on the 13-feature matrix
- Compare filter / embedded / PCA baseline feature selection
- Evaluate with F1, precision, recall, ROC-AUC using stratified cross-validation
