# Trimming the Genome: A Minimal Feature Approach to Predicting Antibiotic Resistance in *E. coli*

**Course:** Data Science (Semester 7)  
**Phase:** Phase 1 -- Data Engineering & EDA (no model training)  

**Group Members:**
- Abdul Moiz Ahmed (23L-2528)
- Abdul Rehman (23L-0787)

---

## What this project is about

Antibiotic resistance is a growing clinical problem. Lab tests that check whether a bacterial isolate is resistant can take 24-48 hours -- slow when you need to treat a patient. If you can predict resistance from the genome instead, you can get an answer much faster.

The idea here is to take *E. coli* whole-genome sequencing data and try to predict whether a strain is resistant or susceptible to ciprofloxacin using its genomic variants (SNPs and small indels). The interesting question is Phase 2: **how many features do you actually need?** If 20 variants are as predictive as 15,000, the model is cheaper to run and much easier to explain clinically.

**Research question:** Can a small, interpretable set of genomic variants retain most of the predictive accuracy of a full-genome model for ciprofloxacin resistance in *E. coli*?

---

## Dataset

We used the Arcadia Science E. coli WGS dataset ([Zenodo DOI: 10.5281/zenodo.12692732](https://doi.org/10.5281/zenodo.12692732)), which provides a large multi-drug-resistant cohort with matched phenotypes. The dataset includes:

- ~6.1 GB compressed (315 MB VCF + metadata files)
- 7,057 whole-genome sequenced strains
- Variants called against a pangenome reference
- Phenotype labels pulled from BV-BRC (BVBRC_genome_amr_May31.csv)

After linking genomes to phenotypes and filtering for ciprofloxacin:
- **5,946 strains** with linked genomes and clean phenotype labels
- **15,346 variant features** after quality filtering
- **1,286 Resistant (21.6%)** and **4,660 Susceptible (78.4%)**

---

## Why ciprofloxacin?

We initially looked at trimethoprim too, but dropped it. Only 700 of its 1,204 labeled strains had a matching genome in the VCF (41.9% loss), and the main resistance mechanism is plasmid-carried *dfr* genes rather than chromosomal SNPs -- which means variant calling doesn't capture the actual resistance driver. The correlation between variants and phenotype was essentially zero.

Ciprofloxacin works because:
- 5,946 strains linked (much better coverage)
- Resistance is driven by well-characterized point mutations in *gyrA* and *parC* -- exactly what SNP calling picks up
- The known mutations show up with 15-174x enrichment in resistant vs. susceptible strains (see face validity below)

---

## Pipeline overview

Phase 1 runs in four stages (implemented as `phase_a/b/c/d` scripts, described in the notebooks):

**Phase A -- Label cleaning** (`phase_a_label_cleaning.py`, `notebooks/01_label_cleaning.ipynb`)  
Load 195,795 raw phenotype rows, standardize text, resolve conflicts by majority vote before deduplication, drop Intermediate records, save one clean label per (strain, antibiotic) pair.

**Phase B -- Genome linking & antibiotic selection** (`phase_b_linking_and_selection.py`, `notebooks/02_linking_and_antibiotic_selection.ipynb`)  
Read VCF header to get sample IDs, map through SRA->genome name table, evaluate which antibiotics have enough linked strains for modeling, choose ciprofloxacin.

**Phase C -- Feature matrix** (`phase_c_feature_matrix.py`, `notebooks/03_feature_matrix_from_vcf.ipynb`)  
Stream through the 315 MB VCF, pre-filter by allele count (AF >= 1%), split multi-allelic sites into binary columns, encode genotypes as 0/1. Output: 5,946 x 166,538 sparse matrix.

**Phase D -- Cleaning & QC** (`phase_d1-4_*.py`, `notebooks/04_feature_cleaning_and_sample_qc.ipynb`)  
Remove constant columns, apply MAF >= 1% filter, deduplicate identical columns by hashing, run sample QC. Output: 5,946 x 15,346 matrix.

---

## Notebooks

All notebooks are in `notebooks/`. Run them in order. Each one has markdown explaining what each step does and why.

| Notebook | What it does |
|----------|-------------|
| `01_label_cleaning.ipynb` | Loads raw phenotype file, cleans and deduplicates, resolves conflicts |
| `02_linking_and_antibiotic_selection.ipynb` | Maps genomes to VCF samples, selects ciprofloxacin as target |
| `03_feature_matrix_from_vcf.ipynb` | Documents VCF structure and loads the precomputed feature matrix |
| `04_feature_cleaning_and_sample_qc.ipynb` | MAF filter, deduplication, sample QC |
| `05_eda.ipynb` | Full EDA: class balance, variant distributions, population structure, known mutation validation |
| `06_scaling_and_insights.ipynb` | Scaling decision, class imbalance plan, final assertions and verification table |

> **Note:** Notebooks 01, 02, 04, 05, 06 re-run their computations live. Notebook 03 loads the cached matrix because the VCF parse takes ~30 min.

---

## Key findings from Phase 1

**The known resistance mutations are clearly visible in the data:**

| Mutation | Coordinate | Resistant (N=1,286) | Susceptible (N=4,660) | Enrichment |
|----------|-----------|--------------------|-----------------------|------------|
| gyrA S83L | LMHECDEF_04343:248 C>T | 1,259 (97.9%) | 293 (6.3%) | 15.6x |
| gyrA D87N | LMHECDEF_04343:259 G>A | 1,183 (92.0%) | 27 (0.6%) | 158.9x |
| parC S80I | LMHECDEF_01124:239 G>T | 1,198 (93.2%) | 25 (0.5%) | 173.6x |

Over 90.8% of resistant strains carry two or more of these simultaneously. This is consistent with what the literature says -- gyrA S83L is the first step, and high-level resistance needs an additional hit.

**Population structure is a problem for modeling:**  
The TruncatedSVD projection shows clear clonal clustering. Resistant strains concentrate in specific phylogroups (the pandemic ST131 clade). Random train/test splits will leak clonal relatives and inflate results. Phase 2 needs lineage-aware cross-validation.

**No scaling needed:**  
All 15,346 features are binary (0/1). Scaling them would break sparsity and distort log-odds interpretation. The feature matrix is stored as a compressed sparse row matrix (CSR).

---

## Numbers that should match (Phase 1 verification)

| Quantity | Expected | Computed in notebooks |
|----------|----------|----------------------|
| Raw phenotype rows | 195,795 | 01: row 1 |
| Raw strains | 12,747 | 01 |
| Raw antibiotics | 92 | 01 |
| VCF samples | 7,057 | 02 |
| Mapped samples | 6,962 | 02 |
| Unmapped | 95 | 02 |
| Ciprofloxacin labeled | 7,366 | 02 |
| Ciprofloxacin linked | 5,946 | 02 |
| Resistant | 1,286 | 02 |
| Susceptible | 4,660 | 02 |
| Raw features | 166,538 | 03/04 |
| After MAF filter | 15,896 | 04 |
| After deduplication | 15,346 | 04 |
| Zero-variant strains | 0 | 04 |
| IQR outliers (kept) | 262 | 04 |

All 23 expected values are verified in `notebooks/06_scaling_and_insights.ipynb` (see the "claimed vs computed" table at the end).

---

## Related work

- Wan et al. (2026) -- AMR prediction using whole-genome features in *E. coli*, Frontiers in Microbiology: https://www.frontiersin.org/journals/microbiology/articles/10.3389/fmicb.2026.1842717/full  
- Horvath et al. (2026) -- ReGAIN: Regression-based Genomic AMR Inference, Bioinformatics: https://academic.oup.com/bioinformatics/article/42/7/btag505/8729053  
- Mets & Morin (2024) -- 7,000-strain E. coli genotype-phenotype dataset, Arcadia Science / Zenodo: https://doi.org/10.5281/zenodo.12692732

---

## Project structure

```
ecoli-amr-minimal-features/
├── notebooks/              # Jupyter notebooks (main deliverables)
│   ├── 01_label_cleaning.ipynb
│   ├── 02_linking_and_antibiotic_selection.ipynb
│   ├── 03_feature_matrix_from_vcf.ipynb
│   ├── 04_feature_cleaning_and_sample_qc.ipynb
│   ├── 05_eda.ipynb
│   ├── 06_scaling_and_insights.ipynb
│   ├── images/             # Plots saved by notebooks
│   └── archive/            # Earlier notebook versions kept for reference
├── data/
│   ├── ecoli_7000_amr/     # Raw dataset (not committed, download from Zenodo)
│   └── processed/          # Cleaned outputs (committed where < 50 MB)
├── images/                 # Top-level copy of key plots
├── phase_a_label_cleaning.py
├── phase_b_linking_and_selection.py
├── phase_c_feature_matrix.py       # Big VCF parser (~30 min, run once)
├── phase_d1_maf_filter.py
├── phase_d2_duplicates.py
├── phase_d3_sample_qc.py
├── phase_d4_missingness.py
├── phase2_baseline.py              # Phase 2 scripts (in progress)
├── phase2_split.py
├── phase2_featureselect.py
├── INSIGHTS.md                     # Phase 1 findings and notes
├── PHASE2_SUMMARY.md               # Phase 2 early results (trimethoprim, superseded)
├── requirements.txt
└── .gitignore
```

---

## Setup & reproduction

```bash
# Clone the repo
git clone https://github.com/MURZ-CS/ecoli-amr-minimal-features.git
cd ecoli-amr-minimal-features

# Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Linux/Mac

pip install -r requirements.txt

# Download the dataset from Zenodo (doi: 10.5281/zenodo.12692732)
# and extract to data/ecoli_7000_amr/

# Run the pipeline scripts (only needed if data/processed/ is empty)
python phase_a_label_cleaning.py
python phase_b_linking_and_selection.py
python phase_c_feature_matrix.py      # slow (~30 min)
python phase_d1_maf_filter.py
python phase_d2_duplicates.py
python phase_d3_sample_qc.py
python phase_d4_missingness.py

# Then open and run the notebooks in order
```

---

## What's coming in Phase 2

- Baseline models: Logistic Regression, Random Forest, XGBoost on all 15,346 features
- Feature selection: filter methods, L1 regularization, embedded importances
- Minimal feature sweep: how few features before accuracy drops?
- Lineage-aware cross-validation to avoid clonal leakage
- Final comparison: full model vs. minimal model (interpretability vs. accuracy tradeoff)
