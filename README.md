# Trimming the Genome: A Minimal Feature Approach to Predicting Antibiotic Resistance in *E. coli*

**Course:** Data Science (Semester 7)  
**Phase:** Phase 1 — Data Cleaning, EDA, Insights & Scaling Decision  
**Repository:** [ecoli-amr-minimal-features](https://github.com/MURZ-CS/ecoli-amr-minimal-features)

**Group Members:**
- Muneeb Ur Rehman (23L-0511)
- Abdul Moiz Ahmed (23L-2528)
- Abdul Rehman (23L-0787)

---

## 1. What This Project Is About

Laboratory tests used to determine whether a bacterial strain is resistant to an antibiotic can take one to several days. Predicting antibiotic resistance directly from bacterial genomic data could potentially provide results much sooner.

Machine-learning approaches to antibiotic resistance prediction often rely on thousands or even millions of genomic features. Such large feature sets can make models computationally expensive, difficult to interpret, and more susceptible to overfitting.

Our project explores a different approach: **how few genomic features do we actually need?**

We aim to predict whether an *E. coli* strain is resistant or susceptible to **ciprofloxacin** using its genomic variants. Rather than relying on the entire genomic feature space, our longer-term objective is to identify a smaller, more interpretable set of variants that retains most of the predictive performance.

**Research Question:** Can a small, interpretable set of genomic variants retain most of the predictive performance of the full variant set for ciprofloxacin resistance in *E. coli*?

**Phase 1** focuses entirely on data preparation and understanding the dataset. It covers label cleaning, genome linking, feature extraction, feature cleaning, exploratory data analysis, research insights, and the scaling decision. Model training and feature selection are planned for Phase 2.

---

## 2. Dataset

We use the [Arcadia Science 7,000-strain *E. coli* genotype-phenotype dataset](https://doi.org/10.5281/zenodo.12692732), available on Zenodo.

The dataset provides whole-genome sequencing information alongside antimicrobial resistance phenotypes collected from BV-BRC.

### Dataset Overview

| Component | Description |
|---|---|
| Source | Arcadia Science / Zenodo |
| Organism | *Escherichia coli* |
| Sequenced strains | 7,057 |
| Genome reference | Pangenome reference |
| Phenotype source | BV-BRC |
| Phenotype records | 195,795 |
| Antibiotics | 92 original antibiotic names |
| Main variant file | `output.non_silent.vcf.gz` |

### Final Phase 1 Dataset

After cleaning phenotype labels, linking genomes, and applying feature-quality filters, the resulting dataset contains:

| Metric | Result |
|---|---:|
| Linked strains | 5,946 |
| Variant features | 15,346 |
| Resistant strains | 1,286 (21.6%) |
| Susceptible strains | 4,660 (78.4%) |
| Feature representation | Binary (0/1) |
| Matrix format | Sparse |

**Target Variable:** Ciprofloxacin resistance phenotype.

- Resistant = 1
- Susceptible = 0

**Features:** Presence or absence of genomic variant alleles. Each alternate allele at a multi-allelic site is represented as a separate feature.

---

## 3. Why Ciprofloxacin?

During antibiotic selection, we evaluated different antibiotics based on genome availability, class distribution, and whether their known resistance mechanisms could be captured by our genomic variant data.

**Ciprofloxacin was selected** because its resistance is strongly associated with well-characterized mutations in the chromosomal genes `gyrA` and `parC`.

| Selection Criterion | Ciprofloxacin |
|---|---:|
| Labeled strains | 7,366 |
| Linked strains | 5,946 |
| Resistant strains | 1,286 |
| Susceptible strains | 4,660 |
| Resistant class proportion | 21.6% |

### Why We Rejected Trimethoprim

Trimethoprim was initially considered but eventually rejected.

- Only 700 of its 1,204 labeled strains had a matching genome.
- Its resistance mechanism is largely associated with acquired `dfr` genes rather than chromosomal point mutations.
- These acquired resistance mechanisms are not adequately represented by our selected variant-calling approach.
- Initial exploratory analysis showed weak variant-phenotype associations.

Ciprofloxacin provided substantially better genome coverage and a more suitable biological basis for genomic variant-based prediction.

---

## 4. Data Processing Pipeline

Phase 1 is divided into four major stages, implemented through Python scripts and corresponding Jupyter notebooks.

### Phase A — Phenotype Label Cleaning

**Script:** `phase_a_label_cleaning.py`  
**Notebook:** `01_label_cleaning.ipynb`

- Loaded and standardized the raw phenotype records.
- Normalized antibiotic names and removed hidden whitespace characters.
- Standardized resistance categories.
- Mapped `nonsusceptible` to Resistant and `susceptible-dose dependent` to Susceptible.
- Removed Intermediate records.
- Resolved conflicting labels through majority voting before duplicate removal.
- Set aside records without Resistant/Susceptible phenotype labels.

**Results:**
- 195,795 original records.
- 100,617 records without usable resistance labels were set aside.
- 149 conflicting strain-antibiotic pairs were identified.
- 108 conflicts were resolved through majority voting.
- 41 tied conflicts were dropped.
- Final result: 88,368 clean strain-antibiotic pairs across 8,803 strains and 77 antibiotics.

MIC measurements without corresponding categorical labels were not converted because this would require appropriate breakpoint tables accounting for different standards and years.

### Phase B — Genome Linking & Antibiotic Selection

**Script:** `phase_b_linking_and_selection.py`  
**Notebook:** `02_linking_and_antibiotic_selection.ipynb`

- Extracted genome sample identifiers from the VCF file.
- Linked sequencing sample IDs to strain names using the SRA-to-genome mapping file.
- Evaluated genome availability for different antibiotics.
- Compared class distributions and resistance mechanisms.
- Selected ciprofloxacin as the prediction target.

**Results:**
- 7,057 genome samples identified.
- 6,962 successfully matched to strain names.
- 95 samples remained unmatched.
- 5,946 ciprofloxacin-labeled strains had corresponding genomes.

### Phase C — Genomic Feature Matrix Construction

**Script:** `phase_c_feature_matrix.py`  
**Notebook:** `03_feature_matrix_from_vcf.ipynb`

This stage converts genomic variant information into a machine-learning-ready feature matrix.

- Streamed through the main non-silent VCF file.
- Initially retained variants carried by at least 1% of samples, while preserving the `gyrA` and `parC` loci.
- Encoded reference alleles as 0 and alternate alleles as 1.
- Represented no-call genotypes as missing values.
- Split multi-allelic sites into separate alternate-allele columns.
- Constructed a sparse feature matrix.

**Result:** 5,946 strains × 166,538 variant-allele features.

Several implementation issues were also identified and corrected, including empty rows from unmatched strains, incorrectly merged alternate alleles, an incorrect position for `parC` S80I, and incorrect percentage denominators.

### Phase D — Feature Cleaning & Sample Quality Control

**Scripts:** `phase_d1_maf_filter.py` through `phase_d4_missingness.py`  
**Notebook:** `04_feature_cleaning_and_sample_qc.ipynb`

The initial feature matrix contained many constant, rare, or redundant variants.

The following operations were performed:

1. **Frequency filtering:** Retained variants with a minor allele frequency of at least 1% and at least 10 carrier strains.
2. **Duplicate detection:** Identified identical feature columns using hashing and merged them into representative features.
3. **Sample quality control:** Examined variant counts per strain and identified potential outliers.
4. **Missingness analysis:** Evaluated missing genotype distributions across strains and resistance classes.

**Feature Reduction:**

| Processing Stage | Number of Features |
|---|---:|
| Initial feature matrix | 166,538 |
| After frequency filtering | 15,896 |
| After duplicate merging | 15,346 |

A total of 550 identical columns were merged.

**Sample QC Results:**
- No strains had zero variants.
- One pair of strains had identical variant profiles.
- 262 strains were flagged as high-variant-count outliers using the 1.5 × IQR rule.
- These outliers were retained because high variant counts can reflect genuine genetic differences between *E. coli* lineages rather than data errors.

---

## 5. Exploratory Data Analysis & Key Findings

The EDA examines class distributions, variant frequencies, missingness, known resistance mutations, and population structure.

### 5.1 Known Resistance Mutations

The three well-characterized ciprofloxacin resistance mutations showed strong separation between resistant and susceptible strains.

| Mutation | Resistant (N = 1,286) | Susceptible (N = 4,660) |
|---|---:|---:|
| `gyrA` S83L | 1,259 (97.9%) | 293 (6.3%) |
| `gyrA` D87N | 1,183 (92.0%) | 27 (0.6%) |
| `parC` S80I | 1,198 (93.2%) | 25 (0.5%) |

These observations provide an important biological sanity check that the phenotype labels and genomic variants have been linked correctly.

### 5.2 Class Imbalance

The dataset contains:

- 21.6% resistant strains.
- 78.4% susceptible strains.
- Approximately 3.6 susceptible strains for every resistant strain.

This imbalance will need to be considered during model training and evaluation in Phase 2.

### 5.3 Large Feature Space

The final dataset contains 15,346 candidate genomic features for 5,946 strains.

This provides an opportunity to investigate whether a much smaller feature subset can achieve performance comparable to the full feature set.

### 5.4 Missing Genotype Analysis

Mean per-strain missing genotype rates:

| Class | Mean Missing Rate |
|---|---:|
| Resistant | 75.46% |
| Susceptible | 75.58% |

The difference is negligible, suggesting that missingness is not substantially different between the two phenotype classes.

### 5.5 Population Structure

The TruncatedSVD projection indicates structure within the strain population.

Since *E. coli* strains are genetically related, randomly splitting the dataset into training and testing sets could place closely related strains in both sets, potentially inflating model performance.

Phase 2 will therefore require a lineage-aware evaluation strategy.

---

## 6. Scaling Decision

**No feature scaling is applied.**

All 15,346 features in the final dataset are binary presence/absence indicators (0 or 1).

Applying standard scaling or normalization would not provide meaningful benefits for these features and could interfere with sparse matrix representation.

The final feature matrix is stored in compressed sparse row (CSR) format.

See `scaling_decision.txt` and `06_scaling_and_insights.ipynb` for the detailed decision and supporting analysis.

---

## 7. Repository Structure

```text
ecoli-amr-minimal-features/
│
├── data/
│   ├── ecoli_7000_amr/          # Raw dataset (not committed)
│   └── processed/               # Cleaned and processed data
│
├── notebooks/
│   ├── 01_label_cleaning.ipynb
│   ├── 02_linking_and_antibiotic_selection.ipynb
│   ├── 03_feature_matrix_from_vcf.ipynb
│   ├── 04_feature_cleaning_and_sample_qc.ipynb
│   ├── 05_eda.ipynb
│   └── 06_scaling_and_insights.ipynb
│
├── images/                      # EDA plots and visualizations
│
├── phase_a_label_cleaning.py
├── phase_b_linking_and_selection.py
├── phase_c_feature_matrix.py
├── phase_d1_maf_filter.py
├── phase_d2_duplicates.py
├── phase_d3_sample_qc.py
├── phase_d4_missingness.py
│
├── phase2_wip/                  # Early Phase 2 experiments
├── INSIGHTS.md                  # Findings and research insights
├── requirements.txt
└── README.md
```

---

## 8. Processed Data Files

All cleaned outputs are stored in `data/processed/`.

| File | Description |
|---|---|
| `amr_labels_clean.csv` | Cleaned phenotype labels |
| `amr_labels_missing_phenotype.csv` | Records without usable phenotype labels |
| `antibiotic_selection_stats.csv` | Antibiotic selection statistics |
| `attrition_log.csv` | Label cleaning progress and counts |
| `X_clean.npz` | Final sparse feature matrix (5,946 × 15,346) |
| `features_clean.csv` | Descriptions of genomic variant features |
| `samples_clean.csv` | Strain identifiers corresponding to matrix rows |
| `labels_clean.csv` | Ciprofloxacin resistance labels (0/1) |
| `feature_groups.csv` | Groups of identical columns merged into representatives |
| `attrition_log_phase_d.csv` | Feature counts after cleaning stages |
| `maf_threshold_results.csv` | Feature counts at different frequency thresholds |
| `sample_qc.csv` | Strain-level quality control results |
| `strain_missing_stats.csv` | Missing genotype statistics |
| `strain_outlier_flags.csv` | Strain-level outlier flags |
| `scaling_decision.txt` | Explanation of the scaling decision |

Files exceeding GitHub's tracking limits are excluded and regenerated through the processing scripts.

---

## 9. Visualizations

All generated plots are saved in the `images/` directory and are also available within the corresponding notebooks.

| Visualization | Description |
|---|---|
| `label_attrition_waterfall.png` | Label records remaining after each cleaning stage |
| `antibiotic_selection_scatter.png` | Genome-linked strains versus resistance rate across antibiotics |
| `class_balance.png` | Resistant and susceptible strain distribution |
| `variants_per_strain_hist.png` | Distribution of genomic variant counts per strain |
| `variant_burden_boxplot.png` | Variant counts across resistance classes |
| `missing_rate_by_label.png` | Missing genotype rates by phenotype |
| `variant_frequency_spectrum.png` | Distribution of genomic variant frequencies |
| `known_mutations_face_validity.png` | Known resistance mutation frequencies across classes |
| `clustermap_top40.png` | Correlation structure of the 40 most frequent variants |
| `svd_population_structure.png` | Two-dimensional projection of strain population structure |
| `metadata_resistance_trends.png` | Resistance trends across available metadata |

---

## 10. Limitations & Assumptions

The following limitations and assumptions are important when interpreting the Phase 1 results:

- **Missing genotype assumption:** Missing genotype calls are treated as the absence of an alternate variant. This is supported by similar missingness rates across classes and observations at known resistance sites, but may be incorrect in low-coverage genomic regions.
- **Intermediate labels:** Intermediate phenotype records were excluded, resulting in some information loss near susceptibility breakpoints.
- **MIC measurements:** Records containing MIC values without categorical resistance labels were not converted because appropriate breakpoint tables were not incorporated.
- **Laboratory variation:** Phenotype labels originate from different laboratories, which may use different testing methods and interpretive standards.
- **Population structure:** Genetic similarities between strains can cause data leakage during random train/test splitting. A lineage-aware split is needed.
- **Single antibiotic:** The current study focuses only on ciprofloxacin.
- **Rare variants:** The 1% frequency threshold may remove rare variants that could still contribute to antibiotic resistance.

---

## 11. Setup & Reproduction

### Prerequisites

- Python
- Git
- Jupyter Notebook or VS Code
- The Arcadia Science *E. coli* dataset

### Step 1 — Clone the Repository

```bash
git clone https://github.com/MURZ-CS/ecoli-amr-minimal-features.git

cd ecoli-amr-minimal-features
```

### Step 2 — Create a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv venv

venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv venv

source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Download the Dataset

The raw dataset is available on Zenodo:

[Download Arcadia Science E. coli Dataset](https://zenodo.org/records/12692732)

Extract the downloaded archive into the `data/` directory so that the resulting structure is:

```text
data/
└── ecoli_7000_amr/
```

### Step 5 — Run the Processing Pipeline

Run the following scripts in order. This is only necessary if the processed data is missing or needs to be regenerated.

```bash
python phase_a_label_cleaning.py

python phase_b_linking_and_selection.py

python phase_c_feature_matrix.py

python phase_d1_maf_filter.py

python phase_d2_duplicates.py

python phase_d3_sample_qc.py

python phase_d4_missingness.py
```

The feature matrix construction stage processes the main VCF file and may take several minutes.

### Step 6 — Run the Notebooks

Open the `notebooks/` directory and execute notebooks in the following order:

1. `01_label_cleaning.ipynb`
2. `02_linking_and_antibiotic_selection.ipynb`
3. `03_feature_matrix_from_vcf.ipynb`
4. `04_feature_cleaning_and_sample_qc.ipynb`
5. `05_eda.ipynb`
6. `06_scaling_and_insights.ipynb`

Notebooks 01, 02, 04, 05, and 06 reproduce their computations using the saved data. Notebook 03 loads the precomputed feature matrix rather than parsing the VCF again.

---

## 12. Phase 2 — Planned Work

Phase 2 will focus on machine-learning experiments and identifying a minimal set of genomic features for ciprofloxacin resistance prediction.

Planned activities include:

1. **Baseline Models:** Train Logistic Regression with L1 regularization, Random Forest, and XGBoost using all 15,346 features.
2. **Feature Selection:** Experiment with filter-based, embedded, and dimensionality-reduction approaches.
3. **Feature Reduction:** Gradually reduce the number of features and evaluate when predictive performance begins to decline.
4. **Class Imbalance:** Investigate class weighting and other appropriate strategies.
5. **Lineage-Aware Evaluation:** Use lineage-aware data splitting and cross-validation to reduce the risk of clonal data leakage.
6. **Performance Evaluation:** Compare models using F1-score, precision, recall, ROC-AUC, and PR-AUC.
7. **Final Comparison:** Compare full-feature and minimal-feature models to evaluate the trade-off between predictive performance, computational efficiency, and interpretability.

**The ultimate objective is to determine how much the genomic feature space can be reduced while retaining most of the predictive performance.**

---

## 13. References & Related Work

1. **Wan et al. (2026).** *Utilizing whole genome sequencing data for machine learning driven prediction of antibiotic resistance in Escherichia coli.* Frontiers in Microbiology, 17, 1842717.  
   [Read Research Paper](https://www.frontiersin.org/journals/microbiology/articles/10.3389/fmicb.2026.1842717/full)

2. **Horvath et al. (2026).** *ReGAIN: a bioinformatics platform for assessing probabilistic co-occurrence between resistance genes in bacterial pathogens.* Bioinformatics, 42(7), btag505.  
   [Read Research Paper](https://academic.oup.com/bioinformatics/article/42/7/btag505/8729053)

3. **Mets & Morin (2024).** *Creating a 7,000 strains genotype-phenotype dataset of E. coli and antimicrobial resistance phenotypes.* Arcadia Science.  
   [Access Dataset on Zenodo](https://doi.org/10.5281/zenodo.12692732)

---

**Project Repository:** [GitHub — ecoli-amr-minimal-features](https://github.com/MURZ-CS/ecoli-amr-minimal-features)

**Dataset:** [Arcadia Science — E. coli Genotype-Phenotype Dataset](https://zenodo.org/records/12692732)