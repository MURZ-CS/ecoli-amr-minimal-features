# Trimming the Genome: A Minimal Feature Approach to Predicting Antibiotic Resistance in *E. coli*

**Course:** Data Science  
**Deliverable:** Phase 1 (data cleaning, EDA, insights, scaling decision; no model training)  
**Repository:** https://github.com/MURZ-CS/ecoli-amr-minimal-features  
**Group members:**
- Muneeb Ur Rehman (23L-0511)
- Abdul Moiz Ahmed (23L-2528)
- Abdul Rehman (23L-0787)

---

## 1. What this project is about

Lab tests that check whether a bacterial strain is resistant to an antibiotic usually take from one to several days. If resistance can be predicted from the bacterial genome instead, a result could come much sooner. Machine-learning studies on this task usually feed in huge numbers of genetic variants, which makes the models hard to explain and expensive to use.

Our project asks a different question: **how few genomic features do we actually need?** We predict whether an *E. coli* strain is resistant or susceptible to **ciprofloxacin** from its genomic variants, and in Phase 2 we will test how far the feature set can shrink before prediction quality drops.

**Phase 1 (this repo)** covers everything done on the data before modeling: cleaning, EDA, written insights, and the scaling decision.

## 2. Problem statement and research question

Genome-based resistance prediction normally uses very large feature sets (thousands to millions of variants for a few thousand strains). That is costly, easy to overfit, and hard to interpret.

**Research question:** can a small, interpretable set of genomic variants keep most of the predictive performance of the full variant set for ciprofloxacin resistance in *E. coli*?

## 3. Dataset

- **Source:** Arcadia Science 7,000-strain *E. coli* genotype-phenotype dataset on Zenodo, DOI [10.5281/zenodo.12692732](https://doi.org/10.5281/zenodo.12692732). The download is a single zip of about 6.1 GB.
- **Genomes:** variant calls (VCF) for 7,057 sequenced strains, called against a pangenome reference. We use the non-silent variants file (`output.non_silent.vcf.gz`, 315 MB).
- **Phenotypes:** resistance labels from BV-BRC (`BVBRC_genome_amr_May31.csv`, 195,795 rows, 12,747 strains, 92 antibiotic names).
- **Target variable:** ciprofloxacin phenotype, Resistant = 1, Susceptible = 0.
- **Features:** presence/absence (0/1) of a variant allele. Each alternate allele at a multi-allelic site is its own column.
- **Final Phase 1 dataset:** **5,946 strains x 15,346 variant features** (sparse), with **1,286 resistant (21.6%)** and **4,660 susceptible (78.4%)** strains.

## 4. Repository structure

```
ecoli-amr-minimal-features/
├── data/
│   ├── ecoli_7000_amr/          RAW dataset (not on GitHub; download from Zenodo, see section 11)
│   └── processed/               CLEANED data produced by our scripts and notebooks
├── notebooks/                   Phase 1 notebooks, run in order 01 to 06
│   ├── 01_label_cleaning.ipynb
│   ├── 02_linking_and_antibiotic_selection.ipynb
│   ├── 03_feature_matrix_from_vcf.ipynb
│   ├── 04_feature_cleaning_and_sample_qc.ipynb
│   ├── 05_eda.ipynb
│   └── 06_scaling_and_insights.ipynb
├── images/                      Saved plots (see section 9)
├── phase_a_label_cleaning.py    Label cleaning
├── phase_b_linking_and_selection.py   Genome linking and antibiotic choice
├── phase_c_feature_matrix.py    Parses the big VCF into a sparse matrix (heavy step)
├── phase_d1_maf_filter.py       Constant and rare-variant filtering
├── phase_d2_duplicates.py       Merges identical columns
├── phase_d3_sample_qc.py        Strain-level QC and outliers
├── phase_d4_missingness.py      Missing-genotype analysis
├── phase2_wip/                  Early Phase 2 experiments (NOT part of Phase 1, superseded)
├── INSIGHTS.md                  Findings, assumptions and limitations
├── requirements.txt
└── README.md
```

## 5. Where the raw data is

Raw files are **not uploaded to GitHub** (the zip is about 6.1 GB). After downloading and extracting, they live under `data\ecoli_7000_amr\`. The files we use:

| File (under `data\ecoli_7000_amr\`) | What it contains |
|---|---|
| `dataset_analysis\data\dataset_analysis\BVBRC_genome_amr_May31.csv` (30.5 MB) | Antibiotic resistance labels per strain (195,795 rows) |
| `dataset_analysis\data\dataset_analysis\BVBRC_genome_May31.csv` | Strain metadata |
| `dataset_analysis\data\antimicrobial_resistance_analysis\SRA_to_genome_name.csv` (0.4 MB) | Maps sequencing sample IDs (SRA) to strain names |
| `dataset_analysis\data\antimicrobial_resistance_analysis\resistance_output.non_silent.vcf.gz` (0.3 MB) | Small VCF with variants in known resistance-related genes (used first, then replaced by the big VCF) |
| `dataset_generation\results\vcf\output.non_silent.vcf.gz` (315 MB) | Main variant file: non-silent variants for 7,057 strains |

## 6. Where the cleaned data is

Everything we produce goes into `data\processed\`. Run `git ls-files data/processed` to see which files are tracked on GitHub. Files over 50 MB are git-ignored and regenerated by the scripts.

| File | What it is |
|---|---|
| `amr_labels_clean.csv` | Clean labels: one row per (strain, antibiotic) |
| `amr_labels_missing_phenotype.csv` | Rows set aside because they had no Resistant/Susceptible label |
| `antibiotic_selection_stats.csv` | Per-antibiotic table of labeled and linked strains, resistant rate |
| `attrition_log.csv` | Row and strain counts after each label-cleaning step |
| `X_clean.npz` | **Final feature matrix** (sparse, 5,946 x 15,346) |
| `features_clean.csv` | Description of each of the 15,346 variant columns |
| `samples_clean.csv` | Strain IDs, same order as the rows of `X_clean.npz` |
| `labels_clean.csv` | Ciprofloxacin labels (0/1), same order |
| `feature_groups.csv` | Which identical columns were merged into one representative |
| `attrition_log_phase_d.csv` | Feature counts after each Phase D step |
| `maf_threshold_results.csv` | Number of features kept at each frequency threshold |
| `sample_qc.csv`, `strain_missing_stats.csv`, `strain_outlier_flags.csv` | Strain-level QC results |
| `scaling_decision.txt` | Note on why no scaling is applied |

## 7. Cleaning summary (step by step)

**A. Labels** (`01_label_cleaning.ipynb`)
- Standardized text: lowercase, trimmed spaces, removed hidden non-breaking spaces (92 antibiotic names became 91).
- 100,617 rows had no Resistant/Susceptible label. They were set aside; 70,184 of them have an MIC measurement. We did **not** convert MICs to labels (this would need breakpoint tables that differ by standard and year).
- Mapped `nonsusceptible` to Resistant and `susceptible-dose dependent` to Susceptible. Dropped 2,059 `intermediate` rows.
- Conflicting labels: votes are counted **before** removing duplicates. 149 strain-antibiotic pairs conflicted; 108 were resolved by strict majority and 41 ties were dropped.
- Result: 88,368 clean (strain, antibiotic) pairs, 8,803 strains, 77 antibiotics.

**B. Linking genomes and choosing the antibiotic** (`02_linking_and_antibiotic_selection.ipynb`)
- 7,057 genome samples in the VCF; 6,962 matched a strain name (1:1 mapping), 95 did not.
- For each antibiotic we counted how many labeled strains have a genome. We required enough linked strains, a minority class of at least 15% and at least 150 strains, and a resistance mechanism that variant calls can capture.
- **Chosen: ciprofloxacin** (7,366 labeled, 5,946 linked, 1,286 resistant, 4,660 susceptible). Backup: ampicillin.
- **Rejected: trimethoprim.** Only 700 of 1,204 labeled strains had a genome, its resistance comes mostly from acquired *dfr* genes rather than point mutations, and in our first EDA the signal was weak and not tied to the expected resistance genes.

**C. Feature matrix** (`phase_c_feature_matrix.py`, `03_feature_matrix_from_vcf.ipynb`)
- Streamed the big VCF and kept variants carried by at least 1% of samples (always keeping the *gyrA* and *parC* loci).
- Genotype coding: reference = 0, any alternate allele = 1 (bacteria carry one copy of each gene), no-call = missing.
- Multi-allelic sites were split into one column per alternate allele.
- Bugs found and fixed: 1,420 empty rows from strains without genomes, alternate alleles merged into one column, a wrong position used for *parC* S80I, and wrong percentage denominators.
- Result: 5,946 strains x 166,538 variant-allele columns.

**D. Feature cleaning and strain QC** (`phase_d*.py`, `04_feature_cleaning_and_sample_qc.ipynb`)
- Kept columns with minor-allele frequency of at least 1% and at least 10 carrier strains: 166,538 down to 15,896 (150,642 removed in total, including 17,398 constant columns).
- Merged 550 identical columns (found by hashing): 15,896 down to **15,346**.
- Strain QC: 0 strains with no variants; 1 pair of strains with identical profiles; 262 strains flagged as high-variant-count outliers by the 1.5 x IQR rule.
- **Outliers were kept.** A high variant count in *E. coli* usually means a strain from a lineage far from the reference, not a data error, and an IQR rule on a skewed count always flags some strains. Binary features have no value-level outliers.

**Attrition overview**

| Stage | Before | After |
|---|---|---|
| Label rows | 195,795 | 88,368 clean (strain, antibiotic) pairs |
| Ciprofloxacin strains with a label | 7,366 | 5,946 with a genome |
| Variant-allele columns | 166,538 | 15,896 after frequency filter |
| After merging identical columns | 15,896 | 15,346 |

## 8. Key findings

1. **The known resistance mutations separate the classes clearly.** This is our sanity check that labels and genomes are linked correctly (counts are among the 5,946 linked strains):

| Mutation | Resistant (N = 1,286) | Susceptible (N = 4,660) |
|---|---|---|
| *gyrA* S83L | 1,259 (97.9%) | 293 (6.3%) |
| *gyrA* D87N | 1,183 (92.0%) | 27 (0.6%) |
| *parC* S80I | 1,198 (93.2%) | 25 (0.5%) |

2. **Classes are imbalanced:** 21.6% resistant (ratio about 3.6 susceptible to 1 resistant).
3. **Large feature space:** 15,346 candidate features for 5,946 strains, so Phase 2 has real room to reduce features.
4. **Missingness is similar in both classes:** mean per-strain missing rate is 75.46% for resistant and 75.58% for susceptible strains, a negligible difference.
5. **Features are binary**, so no scaling is needed (`scaling_decision.txt`).

**Hypotheses to test in Phase 2 (not yet shown):** how many resistant strains carry two or three of the key mutations together; whether strains cluster into related lineages (the SVD plot looks structured, but we did not assign sequence types); whether a handful of variants is enough to match the full model.

## 9. Graphs

All plots are saved in `images\`, and each one is also shown in the notebooks.

| File | What it shows |
|---|---|
| `label_attrition_waterfall.png` | How many label rows remain after each cleaning step |
| `antibiotic_selection_scatter.png` | Linked strains vs resistant rate per antibiotic, used to choose ciprofloxacin |
| `class_balance.png` | Resistant vs susceptible counts for ciprofloxacin |
| `variants_per_strain_hist.png` | Distribution of variant counts per strain (log scale) |
| `variant_burden_boxplot.png` | Variant counts for resistant vs susceptible strains |
| `missing_rate_by_label.png` | Per-strain missing-genotype rate by phenotype |
| `variant_frequency_spectrum.png` | How common each variant is (log scale) |
| `known_mutations_face_validity.png` | Share of resistant vs susceptible strains carrying *gyrA* S83L, D87N and *parC* S80I |
| `clustermap_top40.png` | Correlation structure of the 40 most frequent variants |
| `svd_population_structure.png` | 2-D projection of strains showing population structure |
| `metadata_resistance_trends.png` | Resistance rate by year, country or host, where metadata exists |

## 10. Limitations and assumptions

- **Missing genotype = no variant (reference).** This is an assumption. Evidence for it: missingness is about the same in both classes, and at the three known sites missing means no variant call. It may be wrong in low-coverage regions.
- **Intermediate labels were dropped**, which loses information near the breakpoint.
- **Rows with an MIC value but no label were not converted** to labels.
- **Labels come from many laboratories** with different methods and standards, and breakpoints have changed over time.
- **Clonal population structure.** *E. coli* strains are related; a random train/test split would leak close relatives, so Phase 2 needs a lineage-aware split.
- **One antibiotic only**, and the 1% frequency filter removes rare variants that might matter.

## 11. How to run

**Environment (PowerShell):**
```powershell
git clone https://github.com/MURZ-CS/ecoli-amr-minimal-features.git
cd ecoli-amr-minimal-features
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Download and extract the data** (the zip contains the folder `ecoli_7000_amr`, so extract into `data`):
```powershell
New-Item -ItemType Directory -Force data
curl.exe -L -C - -o data\ecoli_7000_amr.zip "https://zenodo.org/records/12692732/files/ecoli_7000_amr.zip?download=1"
Get-FileHash data\ecoli_7000_amr.zip -Algorithm MD5     # expected: 545F528EA3133892A471E40E88CEA7E2
Expand-Archive -Path data\ecoli_7000_amr.zip -DestinationPath data
```

**Run the pipeline** (only needed if `data\processed` is missing files; run in this order):
```powershell
python phase_a_label_cleaning.py
python phase_b_linking_and_selection.py
python phase_c_feature_matrix.py        # heavy step: parses the 315 MB VCF, takes several minutes
python phase_d1_maf_filter.py
python phase_d2_duplicates.py
python phase_d3_sample_qc.py
python phase_d4_missingness.py
```

**Run the notebooks in order 01 to 06.** Notebooks 01, 02, 04, 05 and 06 re-compute their results from the saved data. Notebook 03 explains the VCF parsing and loads the matrix saved by `phase_c_feature_matrix.py`; it does not re-parse the VCF.

## 12. Phase 2 plan

- Train Logistic Regression (L1), Random Forest and XGBoost on all 15,346 features.
- Compare feature-selection methods (filter, embedded, and a PCA baseline).
- Sweep the number of features to find where performance starts to drop.
- Evaluate with F1, precision, recall, ROC-AUC and PR-AUC, using class weights and a lineage-aware split.

## 13. References

1. Bring Horvath, E. R., Stein, M. G., Mulvey, M. A., Hernandez, E. J., & Winter, J. M. (2026). ReGAIN: a bioinformatics platform for assessing probabilistic co-occurrence between resistance genes in bacterial pathogens. *Bioinformatics*, 42(7), btag505. https://academic.oup.com/bioinformatics/article/42/7/btag505/8729053 (a Bayesian-network tool showing how resistance, virulence and stress-response genes co-occur; background for the idea that a compact gene set may carry much of the signal, not a prediction method).
2. Wan, F., Tong, W., Wu, W., et al. (2026). Utilizing whole genome sequencing data for machine learning driven prediction of antibiotic resistance in *Escherichia coli*. *Frontiers in Microbiology*, 17, 1842717. https://www.frontiersin.org/journals/microbiology/articles/10.3389/fmicb.2026.1842717/full (closest related work: ML prediction of resistance from *E. coli* genomes using gene, SNP and k-mer features).
3. Mets, D. G., & Morin, M. (2024). Creating a 7,000 strains genotype-phenotype dataset of *E. coli* and antimicrobial resistance phenotypes [Data set]. Zenodo. https://doi.org/10.5281/zenodo.12692732 (Arcadia Science).