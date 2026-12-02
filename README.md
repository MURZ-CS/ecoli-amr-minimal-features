# Trimming the Genome: A Minimal Feature Approach to Predicting Antibiotic Resistance in *E. coli*

**Course:** Data Science (Semester 7)  
**Status:** Phase 1 (data preparation) and Phase 2 (modeling and web app) complete  
**Repository:** [ecoli-amr-minimal-features](https://github.com/MURZ-CS/ecoli-amr-minimal-features)  
**Live website:** not deployed. The web app runs locally; see [Setup and Reproduction](#15-setup-and-reproduction).

**Group Members:**
- Muneeb Ur Rehman (23L-0511)
- Abdul Moiz 
- Abdul Rehman

---

## 1. Overview

### Problem statement

Laboratory tests that tell whether a bacterial strain is resistant to an antibiotic usually take one to several days. Predicting resistance directly from the bacterial genome could give an answer much sooner.

Machine-learning approaches usually feed in thousands or even millions of genomic features. That makes models expensive, hard to interpret and prone to overfitting. A second problem is that *E. coli* strains are related to each other, so a random train/test split can put close relatives in both sets and inflate the results.

### Research question

Can a small, interpretable set of genomic variants keep most of the predictive performance of the full variant set for ciprofloxacin resistance in *E. coli*, when tested on strains from genotype clusters the model has not seen?

### What we did

- **Phase 1:** cleaned the phenotype labels, linked them to genomes, built a sparse strain-by-variant matrix, cleaned the features, checked strain quality, ran EDA and decided on scaling.
- **Phase 2:** built a lineage-aware train/test split, trained three models on all features, ran a 117-experiment feature-trimming sweep, identified a minimal 3-feature model, analyzed its errors, and built a Streamlit demo app.

### Headline result

A logistic regression using only **3 variants** (*parC* S80I, *gyrA* D87N, *gyrA* S83L) reaches a test PR-AUC of **0.9367**. That is **97.55%** of the best full-feature model (XGBoost, 0.9602) with 15,343 fewer features. It is a small drop in PR-AUC, not zero. See [Phase 2 results](#7-phase-2-modeling-and-results) for the full comparison and its limits.

---

## 2. Dataset

We use the [Arcadia Science 7,000-strain *E. coli* genotype-phenotype dataset](https://doi.org/10.5281/zenodo.12692732) (Zenodo). It provides whole-genome variant calls together with antimicrobial resistance phenotypes from BV-BRC.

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

### Final dataset used for modeling

| Metric | Result |
|---|---:|
| Linked strains | 5,946 |
| Variant features | 15,346 |
| Resistant strains | 1,286 (21.6%) |
| Susceptible strains | 4,660 (78.4%) |
| Feature representation | Binary (0/1) |
| Matrix format | Sparse (CSR) |

**Target:** ciprofloxacin phenotype (Resistant = 1, Susceptible = 0).  
**Features:** presence or absence of a genomic variant allele. Each alternate allele at a multi-allelic site is its own feature.

---

## 3. Why Ciprofloxacin?

We compared antibiotics by genome availability, class balance, and whether their known resistance mechanism can be captured by variant data.

**Ciprofloxacin was selected** because its resistance is strongly associated with well-characterized point mutations in the chromosomal genes *gyrA* and *parC*.

| Selection Criterion | Ciprofloxacin |
|---|---:|
| Labeled strains | 7,366 |
| Linked strains | 5,946 |
| Resistant strains | 1,286 |
| Susceptible strains | 4,660 |
| Resistant class proportion | 21.6% |

**Trimethoprim was rejected:**
- Only 700 of its 1,204 labeled strains had a matching genome.
- Its resistance comes mostly from acquired *dfr* genes, not chromosomal point mutations, and our variant data represents these poorly.
- Early exploratory analysis showed a weak variant-phenotype signal.

---

## 4. Phase 1 Summary: Data Processing Pipeline

Phase 1 has four stages, each implemented as a Python script and a notebook.

### Phase A: Phenotype label cleaning
**Script:** `phase_a_label_cleaning.py` | **Notebook:** `01_label_cleaning.ipynb`

- Standardized text and antibiotic names, and removed hidden whitespace characters.
- Mapped `nonsusceptible` to Resistant and `susceptible-dose dependent` to Susceptible.
- Removed Intermediate records.
- Resolved conflicting labels by majority vote **before** removing duplicates.
- Set aside records without a Resistant/Susceptible label.

**Results:** 195,795 original records; 100,617 records without a usable label set aside; 149 conflicting strain-antibiotic pairs, of which 108 were resolved by majority vote and 41 ties were dropped. Final: **88,368 clean strain-antibiotic pairs** across 8,803 strains and 77 antibiotics.

MIC measurements without a categorical label were not converted, because that needs breakpoint tables for each testing standard and year.

### Phase B: Genome linking and antibiotic selection
**Script:** `phase_b_linking_and_selection.py` | **Notebook:** `02_linking_and_antibiotic_selection.ipynb`

- Read the sample IDs from the VCF header and linked them to strain names through the SRA-to-genome mapping file.
- Compared antibiotics by genome availability, class distribution and resistance mechanism, then chose ciprofloxacin.

**Results:** 7,057 genome samples; 6,962 matched a strain name; 95 did not; 5,946 ciprofloxacin-labeled strains have a genome.

### Phase C: Feature matrix construction
**Script:** `phase_c_feature_matrix.py` | **Notebook:** `03_feature_matrix_from_vcf.ipynb`

- Streamed the main non-silent VCF and kept variants carried by at least 1% of samples, always preserving the *gyrA* and *parC* loci.
- Encoded reference alleles as 0, alternate alleles as 1 and no-calls as missing.
- Split multi-allelic sites into one column per alternate allele.

**Result:** 5,946 strains x 166,538 variant-allele features (sparse).

Implementation problems found and fixed: empty rows from unmatched strains, alternate alleles merged into one column, a wrong position for *parC* S80I, and wrong percentage denominators.

### Phase D: Feature cleaning and sample quality control
**Scripts:** `phase_d1_maf_filter.py` to `phase_d4_missingness.py` | **Notebook:** `04_feature_cleaning_and_sample_qc.ipynb`

1. **Frequency filter:** kept variants with minor allele frequency of at least 1% and at least 10 carrier strains.
2. **Duplicate columns:** found identical columns by hashing and merged them into representatives.
3. **Sample QC:** looked at variant counts per strain and flagged outliers.
4. **Missingness:** compared missing genotype rates across classes.

| Processing Stage | Number of Features |
|---|---:|
| Initial feature matrix | 166,538 |
| After frequency filtering | 15,896 |
| After duplicate merging | 15,346 |

A total of 550 identical columns were merged. Sample QC found no strain with zero variants, one pair of strains with identical profiles, and 262 high-variant-count strains (1.5 x IQR rule). The outliers were kept, because high variant counts often reflect genuinely distant lineages and not errors.

---

## 5. Phase 1 EDA and Key Findings

### 5.1 Known resistance mutations
The three well-characterized ciprofloxacin resistance mutations separate the classes strongly:

| Mutation | Resistant (N = 1,286) | Susceptible (N = 4,660) | Enrichment |
|---|---:|---:|---:|
| *gyrA* S83L | 1,259 (97.9%) | 293 (6.3%) | 15.6x |
| *gyrA* D87N | 1,183 (92.0%) | 27 (0.6%) | 158.8x |
| *parC* S80I | 1,198 (93.2%) | 25 (0.5%) | 173.6x |

Enrichment is the share of resistant strains carrying the variant divided by the share of susceptible strains carrying it. This is a sanity check that labels and genomes were linked correctly.

### 5.2 Class imbalance
21.6% resistant, 78.4% susceptible (about 3.6 susceptible strains per resistant one).

### 5.3 Large feature space
15,346 candidate features for 5,946 strains, which leaves room to test how many are needed.

### 5.4 Missing genotypes
Mean per-strain missing rate is 75.46% in resistant and 75.58% in susceptible strains. The difference is negligible.

### 5.5 Population structure
The TruncatedSVD projection shows structure in the strain population. Because related strains can leak between a random train/test split, Phase 2 uses a lineage-aware split.

---

## 6. Scaling Decision

**No feature scaling is applied.** All 15,346 features are binary (0/1). Scaling would not help and could interfere with the sparse representation. See `data/processed/scaling_decision.txt` and `06_scaling_and_insights.ipynb`.

---

## 7. Phase 2: Modeling and Results

### 7.1 Lineage-aware split

To stop close relatives from appearing in both sets, strains were grouped into 20 genotype clusters using TruncatedSVD (50 components) and KMeans (k = 20, random_state = 42). The clusters are a proxy for lineages. No sequence types were assigned. A fixed 80/20 split was made with `StratifiedGroupKFold`.

| Set | Strains | Resistant | Susceptible | Resistance rate | Clusters |
|---|---:|---:|---:|---:|---:|
| Train | 4,810 | 1,111 | 3,699 | 23.1% | 16 |
| Test | 1,136 | 175 | 961 | 15.4% | 4 |

No cluster appears in both sets (`data/processed/split.csv`). The test set has a lower resistant share than the full data, so a model guessing at random would score a PR-AUC of about **0.154** on it (not 0.216).

### 7.2 Baselines on all 15,346 features

All models were fitted on the training set only and scored on the held-out test set.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train time |
|---|---:|---:|---:|---:|---:|---:|
| L1 Logistic Regression (SAGA, C = 1.0) | 0.9808 | 0.8743 | 0.9245 | 0.9775 | 0.9491 | 130.9 s |
| Random Forest (300 trees, balanced) | 1.0000 | 0.0457 | 0.0874 | 0.9689 | 0.9125 | 3.0 s |
| XGBoost (hist, scale_pos_weight = 3.33) | 0.9730 | 0.8229 | 0.8916 | 0.9787 | **0.9602** | 4.5 s |

XGBoost has the best PR-AUC (0.9602), so the success target was set at 95% of it: **PR-AUC of at least 0.9122**.

The Random Forest ranks strains well (ROC-AUC 0.9689) but its recall is only 0.0457 at the default 0.5 cutoff. That pattern points to a decision-threshold problem, not poor ranking. Its probabilities and threshold were not tuned.

### 7.3 Feature-trimming sweep

Features were ranked **on the training data only** with four methods: chi-squared (`chi2`), L1 logistic regression coefficients (`L1_coef`), Random Forest importance (`RF_imp`) and TruncatedSVD components (`SVD`). Test performance was recorded for k = 1, 2, 3, 5, 10, 20, 50, 100, 500 and 15,346 across three model families, giving **117 experiments** (`results/sweep_results.csv`).

Chi-squared ranking with L1 logistic regression:

| k features | ROC-AUC | PR-AUC | Meets 95% target (PR-AUC >= 0.9122)? |
|---:|---:|---:|:---:|
| 1 | 0.8973 | 0.8182 | No |
| 2 | 0.9267 | 0.8896 | No |
| **3** | **0.9778** | **0.9367** | **Yes** |
| 5 | 0.9780 | 0.9401 | Yes |
| 10 | 0.9780 | 0.9388 | Yes |
| 20 | 0.9842 | 0.9520 | Yes |
| 15,346 (no selection) | 0.9775 | 0.9491 | Reference |

Precision, recall and F1 for every experiment are in `results/sweep_results.csv`. The plot is `images/phase2_feature_sweep_prauc.png`.

### 7.4 The minimal 3-feature model

The smallest feature set that reaches the target is **k = 3**: a 99.98% reduction from the 15,346 cleaned features (99.998% from the 166,538 raw ones).

| Metric | Minimal 3-feature model |
|---|---:|
| Precision | 0.9750 |
| Recall | 0.8914 |
| F1 | 0.9313 |
| ROC-AUC | 0.9778 |
| PR-AUC | 0.9367 (97.55% of XGBoost's 0.9602) |

The three features are the known quinolone-resistance mutations:

| Rank | Variant ID | Gene | Protein change | Chi-squared | Resistant | Susceptible | Coefficient | Odds multiplier |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | `LMHECDEF_01124:239` | *parC* | p.Ser80Ile | 3,406.27 | 93.16% | 0.54% | +3.1471 | about 23.3 |
| 2 | `LMHECDEF_04343:259` | *gyrA* | p.Asp87Asn | 3,373.25 | 91.99% | 0.58% | +3.0189 | about 20.5 |
| 3 | `LMHECDEF_04343:248` | *gyrA* | p.Ser83Leu | 2,629.31 | 97.90% | 6.29% | +2.9721 | about 19.5 |

**The model in one line:**

`log-odds of resistance = -3.789 + 3.1471 x (parC S80I) + 3.0189 x (gyrA D87N) + 2.9721 x (gyrA S83L)`

| Mutations carried | Predicted resistance probability |
|---|---:|
| None | 2.2% |
| *gyrA* S83L only | 30.6% |
| All three | 99.5% |

Each marker multiplies the odds of resistance by roughly 20 when the others are held fixed. The model is saved in `models/minimal_3feature_model.pkl`.

**Notes on interpretation:**
- The chi-squared ranking itself used no biological information. The Phase C prefilter, however, always kept the *gyrA* and *parC* loci, so the selection was not fully blind to biology.
- Arcadia Science's own analysis of this dataset also reported these three markers (see Related Work), so we confirm and measure them and do not claim to have discovered them.

### 7.5 Confusion matrices (held-out test set, N = 1,136)

| Model | TN | FP | FN | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1 Logistic Regression (all 15,346) | 958 | 3 | 22 | 153 | 0.9808 | 0.8743 | 0.9245 |
| Random Forest (all 15,346) | 961 | 0 | 167 | 8 | 1.0000 | 0.0457 | 0.0874 |
| XGBoost (all 15,346) | 957 | 4 | 31 | 144 | 0.9730 | 0.8229 | 0.8916 |
| **Minimal 3-feature model** | 957 | 4 | 19 | 156 | 0.9750 | 0.8914 | 0.9313 |

The plot is `images/phase2_confusion_matrices.png`.

### 7.6 Which model is best?

- **Best PR-AUC:** XGBoost on all features (0.9602), then L1 logistic regression (0.9491), then the minimal model (0.9367) and the Random Forest (0.9125).
- **Best F1 and recall:** the minimal 3-feature model (F1 0.9313, recall 0.8914). The difference is small: it catches 3 more resistant strains than the full logistic regression and 12 more than XGBoost, out of 175. With one test split and no confidence intervals, we treat it as comparable, not clearly better.
- **Trade-off:** trimming 15,343 features costs about 0.024 of PR-AUC against XGBoost (0.9602 to 0.9367) and keeps similar precision and recall.

---

## 8. Error Analysis and Possible Improvements

### Where the minimal model fails
- It misses **19 of 175** resistant test strains (false negatives), and raises **4 false alarms** among 961 susceptible strains.
- The causes of the 19 misses were **not analyzed**. Possible explanations, which we have not tested, are resistance from mechanisms that this variant table does not capture (for example efflux pumps or plasmid-borne genes), borderline lab results, and clusters that differ from the training clusters.
- Test performance comes from one split with only **4 clusters**, so it may not carry over to other lineages.

### What could be improved
- Choose k with cross-validation inside the training set, and report the test set once.
- Add confidence intervals (for example by bootstrapping test strains).
- Tune the hyperparameters and the decision threshold, especially for the Random Forest.
- Examine the false negatives (which markers they carry and which clusters they come from).
- Use formal sequence types or a core-genome tree instead of KMeans clusters.
- Validate on an independent *E. coli* collection.
- Add gene presence/absence features for drugs where resistance is acquired through genes, and test other antibiotics.

---

## 9. Web Application

**Code:** `app/app.py` (run from the repository root with `streamlit run app/app.py`; the root `app.py` is a wrapper).

The app is a research prototype that demonstrates the result. It is **not a medical device**.

**How the demo flows:**
1. **Upload only:** the user uploads a DNA file (`.fasta`, `.fa`, `.fna`, `.txt`) from their computer.
2. **Validity checks, one at a time:** FASTA header structure, nucleotide alphabet, sequence length, GC content, presence of *gyrA* and *parC* records, and an admission decision.
3. **Run button:** draws the trimming funnel and the performance sweep step by step from `results/trimming_results.json`, then shows a live processing console.
4. **Result views (buttons):** diagnostic call with probability, trimming funnel, codon inspection for the three markers, and model benchmark tables. A text report can be downloaded.

**What it does and does not do:**
- It reads the base at fixed positions of reference-coordinate *gyrA* and *parC* records and applies the saved 3-feature model. It does not align raw genome assemblies.
- The trimming shown is the result of the training pipeline, replayed from the saved results. It is not recomputed on the uploaded file.
- Short pauses are added to the checks and processing for presentation. They do not reflect compute time.
- The files in `demo/` are synthetic demonstration sequences, not real isolates.

**Theme:** the light theme is set in `.streamlit/config.toml`. Run the app from the folder that contains the `.streamlit` folder and restart it after changing the file.

---

## 10. Conclusion

For ciprofloxacin in this dataset, three protein-changing mutations (*gyrA* S83L, *gyrA* D87N and *parC* S80I) carry almost all of the predictive signal. A logistic regression on those three features keeps 97.55% of the best full-feature model's PR-AUC on genotype clusters held out from training, with comparable precision and recall.

In practice, this suggests a small targeted test could in principle replace whole-genome analysis for this drug. We did not test any such assay, and the result comes from one dataset, one antibiotic and one 4-cluster test set, so it needs independent validation before any clinical use.

---

## 11. Repository Structure

```text
ecoli-amr-minimal-features/
│
├── data/
│   ├── ecoli_7000_amr/          # RAW dataset (not committed, download from Zenodo)
│   └── processed/               # Cleaned and processed data
│
├── notebooks/                   # PHASE 1: notebooks 01-06, PHASE 2: notebooks 07-09
│   ├── 01_label_cleaning.ipynb
│   ├── 02_linking_and_antibiotic_selection.ipynb
│   ├── 03_feature_matrix_from_vcf.ipynb
│   ├── 04_feature_cleaning_and_sample_qc.ipynb
│   ├── 05_eda.ipynb
│   ├── 06_scaling_and_insights.ipynb
│   ├── 07_baselines.ipynb
│   ├── 08_feature_selection.ipynb
│   └── 09_results.ipynb
│
├── images/                      # EDA plots and Phase 2 figures
├── results/
│   ├── trimming_results.json    # Standardized Phase 2 results (stages, sweep, final features)
│   └── sweep_results.csv        # 117-experiment feature sweep
├── models/                      # Exported minimal 3-feature model
│
├── phase_a_label_cleaning.py            # PHASE 1 scripts
├── phase_b_linking_and_selection.py
├── phase_c_feature_matrix.py
├── phase_d1_maf_filter.py
├── phase_d2_duplicates.py
├── phase_d3_sample_qc.py
├── phase_d4_missingness.py
├── phase2_step1_split.py                # PHASE 2 scripts
├── phase2_step2_sweep.py
│
├── app/                         # WEBSITE: Streamlit app code
│   ├── app.py
│   └── README.md
├── app.py                       # Root wrapper that runs app/app.py
├── demo/                        # Synthetic demonstration files for the app
├── .streamlit/config.toml       # Light theme for the app
│
├── phase2_wip/                  # Early Phase 2 work (superseded, used an earlier antibiotic choice)
├── INSIGHTS.md                  # Findings and research insights
├── requirements.txt
└── README.md
```

---

## 12. Processed Data and Result Files

Cleaned outputs are in `data/processed/`. Files too large for GitHub are excluded and regenerated by the scripts.

| File | Description |
|---|---|
| `amr_labels_clean.csv` | Cleaned phenotype labels |
| `amr_labels_missing_phenotype.csv` | Records without a usable phenotype label |
| `antibiotic_selection_stats.csv` | Antibiotic selection statistics |
| `attrition_log.csv` | Label cleaning counts |
| `X_clean.npz` | Final sparse feature matrix (5,946 x 15,346) |
| `features_clean.csv` | Descriptions of the variant features |
| `samples_clean.csv` | Strain identifiers for the matrix rows |
| `labels_clean.csv` | Ciprofloxacin labels (0/1) |
| `feature_groups.csv` | Groups of identical columns merged into representatives |
| `attrition_log_phase_d.csv` | Feature counts after each cleaning stage |
| `maf_threshold_results.csv` | Feature counts at different frequency thresholds |
| `sample_qc.csv`, `strain_missing_stats.csv`, `strain_outlier_flags.csv` | Strain-level quality control |
| `scaling_decision.txt` | Explanation of the scaling decision |
| `split.csv` | Lineage-aware 80/20 split (4,810 train, 1,136 test) |

Phase 2 outputs: `results/trimming_results.json`, `results/sweep_results.csv` and `models/minimal_3feature_model.pkl`.

---

## 13. Visualizations

All plots are in `images/` and are shown in the corresponding notebooks.

| Visualization | Description |
|---|---|
| `label_attrition_waterfall.png` | Label records remaining after each cleaning stage |
| `antibiotic_selection_scatter.png` | Genome-linked strains versus resistance rate across antibiotics |
| `class_balance.png` | Resistant and susceptible strain counts |
| `variants_per_strain_hist.png` | Variant counts per strain |
| `variant_burden_boxplot.png` | Variant counts by resistance class |
| `missing_rate_by_label.png` | Missing genotype rates by phenotype |
| `variant_frequency_spectrum.png` | Distribution of variant frequencies |
| `known_mutations_face_validity.png` | Known resistance mutations in resistant versus susceptible strains |
| `clustermap_top40.png` | Correlation structure of the 40 most frequent variants |
| `svd_population_structure.png` | Two-dimensional projection of population structure |
| `metadata_resistance_trends.png` | Resistance trends across available metadata |
| `phase2_confusion_matrices.png` | Confusion matrices for the baselines and the minimal model |
| `phase2_baseline_comparison.png` | Baseline metrics on the held-out test set |
| `phase2_feature_sweep_prauc.png` | Test PR-AUC as k goes from 1 to 15,346, for each selection method |
| `phase2_minimal_3features_carriers.png` | Carrier rates of the 3 selected mutations by class |
| `phase2_feature_trimming_waterfall.png` | Feature count at each stage (166,538, 15,896, 15,346, 3), log scale |

---

## 14. Limitations and Assumptions

**Data and labels**
- **Missing genotype = no variant.** Missing calls are treated as the absence of the alternate allele. This is supported by similar missing rates in both classes and by the known resistance sites, but may be wrong in low-coverage regions.
- **Intermediate labels were excluded**, which loses some information near the breakpoints.
- **MIC-only records were not converted** to labels.
- **Laboratory variation:** labels come from many laboratories with different methods and standards.
- **Rare variants:** the 1% frequency threshold removes rare variants that might still matter.

**Modeling**
- **No cross-validation or hyperparameter tuning** was run. Models used fixed settings (L1 logistic regression C = 1.0, Random Forest with 300 balanced trees, XGBoost with scale_pos_weight 3.33).
- **k = 3 was chosen from test-set results** (the smallest k meeting the 95% PR-AUC target), so the reported test metrics are slightly optimistic.
- **Single split and small test set:** one 80/20 split with 4 test clusters (175 resistant strains), and no confidence intervals.
- **Clusters are an approximation:** lineages were approximated with TruncatedSVD (50 components) and KMeans (k = 20), not formal sequence types or a phylogenetic tree.
- **Decision threshold:** results use the default 0.5 cutoff and were not tuned.

**Scope**
- **One antibiotic and one mechanism.** Ciprofloxacin resistance is largely driven by chromosomal point mutations in the topoisomerase genes. The findings do not transfer directly to drugs with plasmid-mediated resistance, such as trimethoprim or aminoglycosides.
- **The web app is a prototype** that reads fixed positions in reference-style records. It is not a medical device.

---

## 15. Setup and Reproduction

### Prerequisites
- Python and Git
- Jupyter Notebook or VS Code
- The Arcadia Science *E. coli* dataset

### Step 1: Clone the repository
```bash
git clone https://github.com/MURZ-CS/ecoli-amr-minimal-features.git
cd ecoli-amr-minimal-features
```

### Step 2: Create a virtual environment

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

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download the dataset

Download from [Zenodo](https://zenodo.org/records/12692732) (about 6.1 GB) and extract it into `data/` so that the result is:

```text
data/
└── ecoli_7000_amr/
```

### Step 5: Run the pipeline (only if `data/processed/` is missing files)

```bash
# Phase 1
python phase_a_label_cleaning.py
python phase_b_linking_and_selection.py
python phase_c_feature_matrix.py          # parses the 315 MB VCF, takes several minutes
python phase_d1_maf_filter.py
python phase_d2_duplicates.py
python phase_d3_sample_qc.py
python phase_d4_missingness.py

# Phase 2
python phase2_step1_split.py
python phase2_step2_sweep.py              # trains the baselines and runs the 117-experiment sweep
```

The L1 logistic regression on all 15,346 features took about 131 seconds to train, so allow several minutes for the Phase 2 scripts.

### Step 6: Run the notebooks in order

1. `01_label_cleaning.ipynb`
2. `02_linking_and_antibiotic_selection.ipynb`
3. `03_feature_matrix_from_vcf.ipynb` (loads the precomputed matrix, it does not re-parse the VCF)
4. `04_feature_cleaning_and_sample_qc.ipynb`
5. `05_eda.ipynb`
6. `06_scaling_and_insights.ipynb`
7. `07_baselines.ipynb`
8. `08_feature_selection.ipynb`
9. `09_results.ipynb`

### Step 7: Run the web app (locally)

From the repository root:

```bash
streamlit run app/app.py
```

Open the address that Streamlit prints (usually http://localhost:8501), then upload a file from `demo/`.

---

## 16. References and Related Work

1. **Wan et al. (2026).** *Utilizing whole genome sequencing data for machine learning driven prediction of antibiotic resistance in Escherichia coli.* Frontiers in Microbiology, 17, 1842717.  
   [Read the paper](https://www.frontiersin.org/journals/microbiology/articles/10.3389/fmicb.2026.1842717/full)

2. **Bring Horvath et al. (2026).** *ReGAIN: a bioinformatics platform for assessing probabilistic co-occurrence between resistance genes in bacterial pathogens.* Bioinformatics, 42(7), btag505.  
   [Read the paper](https://academic.oup.com/bioinformatics/article/42/7/btag505/8729053)

3. **Mets & Morin (2024).** *Creating a 7,000 strains genotype-phenotype dataset of E. coli and antimicrobial resistance phenotypes.* Arcadia Science / Zenodo.  
   [Access the dataset](https://doi.org/10.5281/zenodo.12692732)

**Related work.** Arcadia Science also analyzed this dataset (York et al., 2025, *Predicting antimicrobial resistance phenotypes across 7,000 E. coli genomes*, [link](https://research.arcadiascience.com/pub/result-ecoli-amr-popgen-genomic-prediction/release/3/)) and reported the same three ciprofloxacin markers. Our contribution is a systematic measurement of performance against the number of features, across several selection methods and model families, using a lineage-aware held-out test.

---

**Project Repository:** [GitHub: ecoli-amr-minimal-features](https://github.com/MURZ-CS/ecoli-amr-minimal-features)  
**Dataset:** [Arcadia Science: E. coli Genotype-Phenotype Dataset](https://zenodo.org/records/12692732)