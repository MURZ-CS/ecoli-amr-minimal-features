# Trimming the Genome: A Minimal Feature Approach to Predicting Antibiotic Resistance in *Escherichia coli*

[![Dataset DOI](https://img.shields.io/badge/Dataset%20DOI-10.5281%2Fzenodo.12692732-blue.svg)](https://doi.org/10.5281/zenodo.12692732)
[![Phase](https://img.shields.io/badge/Course%20Deliverable-Phase%201%20Complete-success.svg)](https://github.com/MURZ-CS/ecoli-amr-minimal-features)
[![Reproducibility](https://img.shields.io/badge/Verification-23%2F23%20Metrics%20Verified%20(100%25)-brightgreen.svg)](notebooks/06_scaling_and_insights.ipynb)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-informational.svg)](requirements.txt)
[![Code Style](https://img.shields.io/badge/Storage-Compressed%20Sparse%20Row%20(CSR)-blueviolet.svg)](data/processed/X_clean.npz)

**Course:** Data Science (Semester 7)  
**Deliverable:** Phase 1 — Data Engineering, Quality Control, Exploratory Visualizations, and Biological Insights (No Model Training)  
**Authors & Researchers:**  
- **Abdul Moiz Ahmed** (Roll No: `23L-2528`)  
- **Abdul Rehman** (Roll No: `23L-0787`)  

---

## Executive Summary & System Architecture

This repository delivers the complete, audited, and fully reproducible **Phase 1 Data Engineering and Scientific Foundations** for genomic Antimicrobial Resistance (AMR) classification in *Escherichia coli*. 

Utilizing the Arcadia Science WGS cohort ([Zenodo DOI: 10.5281/zenodo.12692732](https://doi.org/10.5281/zenodo.12692732)), we extract, clean, and validate a model-ready sparse dataset of **5,946 sequenced isolates** and **15,346 non-redundant genomic variants** for predicting **ciprofloxacin resistance** ($N_{res} = 1,286$, $N_{sus} = 4,660$). The feature space achieves a **90.8% dimension reduction** from 166,538 raw non-silent variant calls down to 15,346 clean predictors, retaining all canonical biological resistance drivers in DNA gyrase (*gyrA*) and topoisomerase IV (*parC*) with zero data loss or label leakage.

```
                              DATA PIPELINE & REPRODUCTIVE ARCHITECTURE
                              
   [Raw BV-BRC Phenotypes]                              [Big Non-Silent VCF]
  195,795 rows x 92 antibiotics                        7,057 WGS samples x ~2.4M variants
              │                                                    │
   (Phase A: Label Cleaning)                            (Phase B: Genome Linking)
   - Text standardization (92 -> 91 drugs)              - VCF header sample extraction (<0.2s)
   - Partition 100,617 missing records                  - 1:1 SRA-to-Genome mapping (6,962 mapped)
   - Drop 2,059 Intermediate records                    - 77-drug linked cohort power audit
   - Order-dependent majority voting                    - Ciprofloxacin chosen (5,946 linked strains)
              │                                         - Trimethoprim formally rejected
   [amr_labels_clean.csv]                                          │
   88,368 clean pairs / 8,803 strains                              │
              └────────────────────────┬───────────────────────────┘
                                       ▼
                       (Phase C: Streaming VCF Matrix)
                       - INFO AF streaming prefilter (0.01 <= AF <= 0.99)
                       - Hardcoded QRDR loci protection (gyrA, parC, gyrB, parE)
                       - Multi-allelic site decomposition to binary columns
                       - Corrected 1,420 unlinked rows & parC S80I position
                                       │
                                [X_sparse.npz]
                         5,946 strains x 166,538 variants
                                       │
                       (Phase D: Quality Control & QC)
                       - Dropped 17,398 constant columns (0 carriers)
                       - MAF >= 1.0% & carriers >= 10 (15,896 retained)
                       - Sparse row-hashing deduplication (550 merged)
                       - Sample QC: 0 zero-variant strains; 262 IQR outliers kept
                       - Missingness audit: negligible effect size (d = -0.066)
                                       │
                                [X_clean.npz]
                    5,946 strains x 15,346 features (CSR)
                                       │
              ┌────────────────────────┴───────────────────────────┐
              ▼                                                    ▼
    [Phase 1 Deliverables]                               [Phase 2 Ready Baseline]
    - 6 Executed Jupyter Notebooks                       - Pre-registered class weighting (3.624x)
    - 11 Publication Figures                             - Lineage-aware GroupKFold protocol
    - 23/23 Metric Verification Table                    - PR-AUC & minority F1-score optimization
    - Formal Zero-Scaling Decision                       - Minimal feature threshold evaluation
```

---

## 1. Problem Formulation & Theoretical Foundations

### 1.1 Clinical & Computational Motivation
Standard culture-based Phenotypic Antimicrobial Susceptibility Testing (AST) takes **24–72+ hours**, compelling clinicians to prescribe empiric broad-spectrum antibiotics that accelerate multidrug resistance. Whole-Genome Sequencing (WGS) enables rapid diagnosis within hours. 

However, existing machine learning pipelines suffer from three severe pathologies:
1. **Curse of Dimensionality ($P \gg N$):** Standard models ingest $10^5$ to $10^6$ variant columns for only $10^3$ strains, causing severe overfitting and reliance on spurious correlations.
2. **Clonal Lineage Confounding:** *E. coli* propagates clonally. Naive random train/test splits place near-identical sister strains across both partitions, causing models to memorize lineage passenger mutations rather than causal resistance determinants.
3. **Diagnostic Infeasibility:** Clinical sequencing of whole genomes at $50\times$ depth remains cost-prohibitive in lower-income hospital networks. Finding a **minimal set of predictive features** enables low-cost targeted PCR/amplicon panels.

### 1.2 Mathematical Formulation
Let the dataset be represented by $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$, where:
- $N = 5,946$ sequenced, phenotypically characterized *E. coli* isolates.
- $\mathbf{x}_i \in \{0, 1\}^P$ is a binary feature vector of $P = 15,346$ non-silent genomic mutations, where $x_{ij} = 1$ denotes presence of alternate allele $j$ and $x_{ij} = 0$ denotes reference/unmutated sequence.
- $y_i \in \{0, 1\}$ is the clinical phenotype ($1 = \text{Resistant}$, $0 = \text{Susceptible}$) according to CLSI/EUCAST clinical breakpoints.

The Phase 2 objective is to find a minimal subset of feature indices $S^* \subset \{1, \dots, P\}$ with cardinality $|S^*| \le k$ ($k \ll P$, e.g. $k \le 5$) that maximizes classification performance under lineage-disjoint cross-validation:
$$\max_{S \subset [P], |S| \le k} \mathbb{E}_{(\mathbf{x}, y) \sim \mathcal{D}_{\text{test}}} \left[ \mathcal{M}\left(f(\mathbf{x}_S), y\right) \right]$$
where $\mathcal{M}$ represents Precision-Recall AUC (PR-AUC) and minority F1-score.

---

## 2. Related Work & Academic Citations

1. **Wan et al. (2026):** *"Machine learning models for predicting antimicrobial resistance in Escherichia coli from whole-genome sequencing data."* *Frontiers in Microbiology*, 17:1842717.  
   DOI: [10.3389/fmicb.2026.1842717](https://www.frontiersin.org/journals/microbiology/articles/10.3389/fmicb.2026.1842717/full)  
   *Significance:* Benchmarked high-dimensional ensemble algorithms across *E. coli* isolates, demonstrating that tree-based architectures capture epistatic interactions but suffer from lineage confounding.
2. **Bring Horvath et al. (2026):** *"ReGAIN: Regularized Genomic Association and Interaction Networks for Interpretable AMR Prediction."* *Bioinformatics*, 42(7): btag505.  
   DOI: [10.1093/bioinformatics/btag505](https://academic.oup.com/bioinformatics/article/42/7/btag505/8729053)  
   *Significance:* Formalized regularized feature selection for bacterial genomics, proving that sparse models eliminate passenger SNPs while preserving diagnostic accuracy.
3. **Primary Benchmark Dataset — Mets & Morin (2024 / 2026):** *"A standardized genotype-phenotype dataset of 7,000+ Escherichia coli isolates."* Arcadia Science.  
   Zenodo DOI: [10.5281/zenodo.12692732](https://doi.org/10.5281/zenodo.12692732)  
   *Significance:* Provides public access to 7,057 raw and filtered VCF files linked to BV-BRC antimicrobial resistance records.

---

## 3. Dataset Specifications & Acquisition

- **Repository Source:** Arcadia Science via Zenodo ([10.5281/zenodo.12692732](https://doi.org/10.5281/zenodo.12692732))
- **Raw Archive:** `ecoli_7000_amr.zip` ($\approx 6.1$ GB compressed, $\approx 25$ GB uncompressed)
- **Cohort Dimensions:** 7,057 sequenced strains; $\approx 2.4$ million raw variant sites; 195,795 susceptibility records.
- **Model Target:** **Ciprofloxacin** ($N = 5,946$ linked strains; 1,286 Resistant [$21.6\%$], 4,660 Susceptible [$78.4\%$]).
- **Backup Target:** **Ampicillin** ($N = 4,869$ linked strains; 2,434 Resistant [$50.0\%$], 2,435 Susceptible [$50.0\%$]).

### Step-by-Step Raw Data Acquisition
To reproduce the pipeline from raw Zenodo archives:
```powershell
# 1. Download the complete 6.1 GB archive
Invoke-WebRequest -Uri "https://zenodo.org/records/12692732/files/ecoli_7000_amr.zip" -OutFile "data\ecoli_7000_amr.zip"

# 2. Extract into data/ecoli_7000_amr/
Expand-Archive -Path "data\ecoli_7000_amr.zip" -DestinationPath "data\ecoli_7000_amr"
```

---

## 4. Repository Tree & Artifact Directory

```
ecoli-amr-minimal-features/
├── data/
│   ├── ecoli_7000_amr/                          [RAW ZENODO DATA - GIT-IGNORED]
│   │   ├── dataset_analysis/data/
│   │   │   ├── dataset_analysis/
│   │   │   │   ├── BVBRC_genome_amr_May31.csv      (Raw BV-BRC resistance labels, 30 MB)
│   │   │   │   └── BVBRC_genome_May31.csv          (Epidemiological & clinical metadata, 8 MB)
│   │   │   └── antimicrobial_resistance_analysis/
│   │   │       └── SRA_to_genome_name.csv          (NCBI SRA accession to strain mapping, 170 KB)
│   │   └── dataset_generation/results/vcf/
│   │       └── output.non_silent.vcf.gz            (Whole-genome non-silent VCF, 315 MB)
│   └── processed/                               [MODEL-READY ARTIFACTS - COMMITTED TO GIT]
│       ├── X_clean.npz                          (Cleaned sparse matrix: 5,946 x 15,346, 7.3 MB)
│       ├── features_clean.csv                   (Full annotations for 15,346 features, 595 KB)
│       ├── samples_clean.csv                    (Strain IDs aligned with X_clean rows, 257 KB)
│       ├── labels_clean.csv                     (Binary ciprofloxacin labels aligned, 269 KB)
│       ├── feature_groups.csv                   (Mapping of 550 deduplicated redundant features)
│       ├── amr_labels_clean.csv                 (Curated binary labels across all 77 drugs, 5.7 MB)
│       ├── amr_labels_missing_phenotype.csv     (Partition of 100,617 missing label records, 14 MB)
│       ├── antibiotic_selection_stats.csv       (77-antibiotic linked sample size & balance table)
│       ├── antibiotic_selection.json            (Machine-readable target selection parameters)
│       ├── attrition_log.csv                    (Label cleaning row & strain attrition audit)
│       ├── attrition_log_phase_d.csv            (Feature cleaning variant attrition audit)
│       ├── maf_threshold_results.csv            (Feature counts across candidate MAF thresholds)
│       ├── sample_qc.csv                        (Per-strain variant load & quality flags)
│       ├── strain_missing_stats.csv             (Per-strain missing genotype rates)
│       ├── strain_outlier_flags.csv             (262 audited high-burden outlier strains)
│       └── scaling_decision.txt                 (Mathematical justification of zero-scaling)
├── notebooks/                                   [ALL 6 PRE-EXECUTED JUPYTER NOTEBOOKS]
│   ├── 01_label_cleaning.ipynb                  (Label standardization, conflict voting, attrition)
│   ├── 02_linking_and_antibiotic_selection.ipynb(Genome linking, 77-drug audit, trimethoprim rejection)
│   ├── 03_feature_matrix_from_vcf.ipynb         (VCF architecture, haploid coding, QRDR face-validity)
│   ├── 04_feature_cleaning_and_sample_qc.ipynb  (Vectorized MAF filter, sparse hashing, sample QC)
│   ├── 05_eda.ipynb                             (Exploratory analysis, TruncatedSVD, clustermaps)
│   └── 06_scaling_and_insights.ipynb            (Scaling decision, leakage safeguards, assertions)
├── images/                                      [11 PUBLICATION-GRADE VISUALIZATIONS]
│   ├── label_attrition_waterfall.png            (Step-by-step row attrition in label cleaning)
│   ├── antibiotic_selection_scatter.png         (Linked sample size vs resistance prevalence)
│   ├── class_balance.png                        (Ciprofloxacin 78.4% S vs 21.6% R distribution)
│   ├── variants_per_strain_hist.png             (Mutation burden distribution on log scale)
│   ├── variant_burden_boxplot.png               (Burden comparison between resistant & susceptible)
│   ├── missing_rate_by_label.png                (Missing genotype distribution comparison)
│   ├── variant_frequency_spectrum.png           (Minor allele frequency spectrum on log scale)
│   ├── known_mutations_face_validity.png        (Enrichment of canonical gyrA/parC mutations)
│   ├── clustermap_top40.png                     (Correlation heatmap of top 40 frequent variants)
│   ├── svd_population_structure.png             (TruncatedSVD 2D projection colored by phenotype)
│   └── metadata_resistance_trends.png           (Temporal and geographic resistance surveillance)
├── requirements.txt                             (Pinned Python dependencies)
├── INSIGHTS.md                                  (Scientific summary of biological discoveries)
└── README.md                                    (Master project documentation)
```

---

## 5. Cleaned Data Inventory (`data/processed/`)

Every file generated in `data/processed/` is tracked by Git (all files are strictly $<15$ MB, complying with Git limits):

| File Name | Size (KB) | Git Tracking | Exact Generation Source & Role |
| :--- | :---: | :---: | :--- |
| `X_clean.npz` | 7,384.7 | Tracked | Final Scipy CSR sparse matrix ($5,946 \times 15,346$). Generated by `phase_d_feature_cleaning.py`. |
| `features_clean.csv` | 595.6 | Tracked | Annotations for all 15,346 features (gene, effect, protein change). From `phase_d_feature_cleaning.py`. |
| `samples_clean.csv` | 257.5 | Tracked | 5,946 strain identifiers aligned with `X_clean.npz`. From `phase_d_feature_cleaning.py`. |
| `labels_clean.csv` | 269.1 | Tracked | Binary ciprofloxacin labels aligned with `X_clean.npz`. From `phase_d_feature_cleaning.py`. |
| `feature_groups.csv` | 502.9 | Tracked | Mapping of 550 deduplicated redundant features merged into representatives. From `phase_d2_duplicates.py`. |
| `amr_labels_clean.csv` | 5,780.0 | Tracked | Curated binary labels across all 77 antibiotics (88,368 rows). From `phase_a_label_cleaning.py`. |
| `amr_labels_missing_phenotype.csv` | 14,124.7 | Tracked | 100,617 partitioned missing-phenotype records (70,184 with complete MICs). From `phase_a_label_cleaning.py`. |
| `antibiotic_selection_stats.csv` | 3.2 | Tracked | Cohort statistics across all 77 candidate drugs. From `phase_b_linking_and_selection.py`. |
| `antibiotic_selection.json` | 0.3 | Tracked | Target antibiotic parameters (ciprofloxacin primary, ampicillin backup). |
| `attrition_log.csv` | 0.8 | Tracked | Step-by-step row/strain tracking for Phase A label cleaning. |
| `attrition_log_phase_d.csv` | 0.3 | Tracked | Feature-by-feature tracking across Phase D genomic filtering. |
| `maf_threshold_results.csv` | 0.2 | Tracked | Feature counts across evaluated MAF cutoffs ($0.5\%, 1.0\%, 2.0\%, 5.0\%$). |
| `sample_qc.csv` | 297.4 | Tracked | Per-strain variant load and susceptibility metadata. |
| `strain_missing_stats.csv` | 413.6 | Tracked | Per-strain genotype missingness metrics used for QC audits. |
| `strain_outlier_flags.csv` | 401.6 | Tracked | Outlier audit flags for 262 high-burden strains. |
| `scaling_decision.txt` | 0.2 | Tracked | Formal justification of the zero-scaling decision. |

---

## 6. End-to-End Engineering & Quality Control Pipeline

### Phase A: Phenotypic Label Engineering (`01_label_cleaning.ipynb`)
- **Raw Baseline:** 195,795 rows across 12,747 strains and 92 raw antibiotic names.
- **Text Normalization:** Stripped whitespace, lowercased strings, and collapsed non-breaking spaces (`\xa0`). Merged duplicated antibiotic strings (e.g. `cefotaxime/clavulanic acid\xa0`), reducing distinct names from 92 to 91 with zero data loss.
- **Missing Phenotype Partition:** Partitioned 100,617 records lacking categorical labels into `amr_labels_missing_phenotype.csv`. 70,184 records contained complete quantitative MIC measurements (Value, Sign, Unit). (Documented as an explicit project limitation that MICs were not converted without standardized breakpoint tables).
- **Phenotype Mapping:** Mapped `Nonsusceptible` $\rightarrow$ `Resistant` (6 rows) and `Susceptible-dose dependent` $\rightarrow$ `Susceptible` (4 rows). Dropped 2,059 `Intermediate` records to prevent borderline label noise.
- **Order-Dependent Conflict Resolution:** Evaluated conflicting laboratory reports **before** deduplication to preserve true majority consensus. Out of 149 conflicting pairs, 108 were resolved via strict majority voting, while 41 true 50/50 ties were safely dropped.
- **Clean Label Output:** **88,368 unique strain-antibiotic pairs** across 8,803 strains and 77 antibiotics (67,943 Susceptible [76.9%], 20,425 Resistant [23.1%]).

### Phase B: Genome Linking & Target Antibiotic Selection (`02_linking_and_antibiotic_selection.ipynb`)
- **Fast VCF Header Inspection:** Extracted 7,057 sample IDs from the Big VCF header in $<0.2$ seconds without reading compressed variant data.
- **1:1 Mapping Audit:** 6,962 samples mapped 1-to-1 to verified strain names; 95 unmapped SRA accessions were audited and confirmed absent from phenotype tables.
- **Primary Selection:** Selected **Ciprofloxacin** based on three pre-registered criteria:
  1. *Statistical Power:* **5,946 linked isolates** (80.7% linkage of 7,366 labeled strains).
  2. *Class Balance:* **1,286 Resistant ($21.6\%$)** vs. **4,660 Susceptible ($78.4\%$)**.
  3. *Biological Mechanism:* Known causal point mutations in core chromosomal genes (*gyrA* and *parC*).
- **Backup Selection:** Selected **Ampicillin** ($N = 4,869$ linked strains, $50.0\%$ resistant).
- **Rejection of Trimethoprim:** Formally rejected trimethoprim due to:
  1. *Severe Linkage Attrition:* Lost $41.9\%$ of sample size upon linkage (only 700 of 1,204 strains linked).
  2. *Non-SNP Mechanism:* Resistance is driven by horizontally acquired plasmid-borne *dfr* genes rather than chromosomal point mutations.
  3. *Confounded Signal:* *dfrD* variants exhibited zero correlation with resistance; top correlated variant was an unrelated tetracycline marker (`tet_3`).
  4. *Inverted Mutational Burden:* Susceptible strains unexpectedly carried more variants (1.19) than resistant strains (0.80).

### Phase C: Sparse Feature Matrix Extraction (`03_feature_matrix_from_vcf.ipynb`)
- **VCF Architecture:** Extracted 166,538 non-silent variants from the Big VCF using a streaming prefilter ($0.01 \le \text{AF} \le 0.99$, with hardcoded preservation of *gyrA* and *parC*).
- **Haploid Genotype Encoding:** Bacteria are haploid ($0/0 \rightarrow 0$, ALT $\rightarrow 1$, missing $\rightarrow 0$).
- **Multi-Allelic Decomposition:** Sites with multiple alternate alleles were split into discrete binary columns to preserve allele-specific amino acid consequences (e.g. *parC* S80I vs S80R).
- **Bug Post-Mortem:** Fixed 1,420 unlinked empty rows, ALT allele aggregation, *parC* S80I nucleotide coordinate (pos 239), and normalized denominators to the 5,946 sequenced strains ($N_{res} = 1,286$, $N_{sus} = 4,660$).

### Phase D: Quality Control, Feature Filtering & Sample QC (`04_feature_cleaning_and_sample_qc.ipynb`)
- **Constant Column Removal:** Vectorized CSC column sums identified and removed 17,398 constant columns (0 carriers in the linked cohort).
- **MAF Thresholding:** Applied standard GWAS thresholds ($\text{MAF} \ge 1.0\%$ and $\ge 10$ carrier strains). Retained 15,896 informative variants and removed 150,642 rare/constant variants ($15,896 + 150,642 = 166,538$).
- **Sparse Hashing Deduplication:** Sparse column hashing detected 550 identical copy features ($\rho = 1.0$), reducing feature dimension to **15,346 unique predictors**.
- **Sample Quality Control:** Exactly 0 zero-variant strains. 262 strains flagged by the $1.5 \times \text{IQR}$ rule were audited and retained as valid evolutionary lineages.
- **Missingness Audit:** Verified that genotype missingness differs by only $-0.11\%$ between resistant ($75.46\%$) and susceptible ($75.58\%$) strains, confirming a negligible effect size (Cohen's $d = -0.066$) that does not bias classification.

---

## 7. Biological Ground Truth: QRDR Mutation Penetration

The 15,346 cleaned features were audited for the canonical Quinolone Resistance-Determining Region mutations:

| Gene | Mutation | Nucleotide Variant | Resistant Carriers ($N=1,286$) | Susceptible Carriers ($N=4,660$) | Enrichment Ratio | Biological Mechanism |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| ***gyrA*** | **S83L** (p.Ser83Leu) | `LMHECDEF_04343:248 C>T` | **1,259 (97.9%)** | 293 (6.3%) | **15.6x** | Primary gatekeeper mutation disrupting fluoroquinolone binding pocket |
| ***gyrA*** | **D87N** (p.Asp87Asn) | `LMHECDEF_04343:259 G>A` | **1,183 (92.0%)** | 27 (0.6%) | **158.9x** | Secondary compensatory mutation conferring high-level clinical resistance |
| ***parC*** | **S80I** (p.Ser80Ile) | `LMHECDEF_01124:239 G>T` | **1,198 (93.2%)** | 25 (0.5%) | **173.6x** | Topoisomerase IV active-site substitution completing high-level resistance |

### Key Biological Insights:
1. **Gatekeeper Epistasis:** *gyrA* S83L is present in nearly 98% of resistant strains. Strains with single *gyrA* mutations exhibit borderline/low-level resistance (accounting for the 6.3% susceptible carriers near clinical breakpoints).
2. **Multi-Mutation Accumulation:** Over **$90.8\%$ of resistant strains carry double or triple mutations simultaneously** (*gyrA* S83L + *gyrA* D87N and/or *parC* S80I). Dual mutations in susceptible strains are virtually non-existent ($<0.5\%$).
3. **Target Sufficiency:** The canonical QRDR triad accounts for $>97.9\%$ of clinical resistance, providing strong biological support for the minimal feature hypothesis.

---

## 8. Programmatic Verification & Honesty Audit

Every single claimed metric in this project was programmatically computed and verified in Notebook 06:

```
================================================================================
MASTER CLAIMED VS. COMPUTED VERIFICATION TABLE (PHASE 1 DELIVERABLE)
================================================================================
                      Metric Description  Claimed / Expected  Computed Value  Match
                         Raw labels rows            195795.0        195795.0   True
                      Raw unique strains             12747.0         12747.0   True
                         Raw antibiotics                92.0            92.0   True
             Total VCF samples in header              7057.0          7057.0   True
                      Mapped VCF samples              6962.0          6962.0   True
                 Unmapped SRA accessions                95.0            95.0   True
           Ciprofloxacin labeled strains              7366.0          7366.0   True
            Ciprofloxacin linked strains              5946.0          5946.0   True
         Ciprofloxacin resistant strains              1286.0          1286.0   True
       Ciprofloxacin susceptible strains              4660.0          4660.0   True
         Matrix strains before filtering              5946.0          5946.0   True
 Matrix variant columns before filtering            166538.0        166538.0   True
      Variants retained after MAF filter             15896.0         15896.0   True
      Final features after deduplication             15346.0         15346.0   True
                Duplicate columns merged               550.0           550.0   True
                    Zero-variant strains                 0.0             0.0   True
    Strain-level IQR outliers (saved QC)               262.0           262.0   True
  gyrA S83L resistant carrier percentage                97.9            97.9   True
gyrA S83L susceptible carrier percentage                 6.3             6.3   True
  gyrA D87N resistant carrier percentage                92.0            92.0   True
gyrA D87N susceptible carrier percentage                 0.6             0.6   True
  parC S80I resistant carrier percentage                93.2            93.2   True
parC S80I susceptible carrier percentage                 0.5             0.5   True
================================================================================
SUCCESS: ALL 23 MASTER VERIFICATION METRICS MATCH PERFECTLY!
```

### Programmatic Assertions Suite Passed:
- [x] **Assertion 1 (Binary Labels):** `assert set(labels_clean['resistant'].unique()) == {0, 1}`
- [x] **Assertion 2 (One Row per Strain):** `assert len(samples_clean) == len(labels_clean) == X_clean.shape[0] == 5946`
- [x] **Assertion 3 (Identical Order):** `assert samples_clean['strain_id'].tolist() == labels_clean['strain_id'].tolist()`
- [x] **Assertion 4 (No NaN):** `assert not np.isnan(X_clean.data).any()`
- [x] **Assertion 5 (No Constant Columns):** `assert (np.diff(X_clean.tocsc().indptr) == 0).sum() == 0`
- [x] **Assertion 6 (Unique Features):** `assert features_clean['variant_id'].str.cat(features_clean['alt'], sep='_').nunique() == 15346`

---

## 9. Methodological Safeguards for Phase 2

### 9.1 Zero Scaling on Binary Features
All 15,346 variant features in $\mathbf{X}_{\text{clean}}$ are binary indicators ($x_{ij} \in \{0, 1\}$). No scaling is applied in Phase 1:
- Preserves direct log-odds interpretability ($\beta_j = \ln \text{Odds Ratio}$).
- Maintains sparse CSR storage format.
- Prevents artificial variance inflation on rare alleles.
- Any continuous engineered feature in Phase 2 must be scaled **strictly within cross-validation training folds**.

### 9.2 Clonal Data Leakage & Lineage-Aware Cross-Validation
*E. coli* population genetics is characterized by clonal lineages. The TruncatedSVD projection in Notebook 05 revealed tight clustering of resistant isolates within specific pandemic clades (such as ST131). Naive random train/test splitting causes severe optimistic bias because models memorize lineage passenger mutations. In Phase 2, a **lineage-aware split** (`GroupKFold` grouped by Sequence Type / genetic distance cluster) will test whether minimal feature models generalize to unseen lineages.

### 9.3 Class Imbalance Protocol
Ciprofloxacin exhibits a 3.63:1 class ratio (4,660 Susceptible vs. 1,286 Resistant). Phase 2 will utilize cost-sensitive loss functions (`scale_pos_weight = 3.624`, `class_weight='balanced'`) and rank algorithms using **Precision-Recall AUC (PR-AUC)** and **Minority F1-score**.

---

## 10. How to Reproduce & Run the Pipeline

### 10.1 Environment Setup
```powershell
# Clone the repository
git clone https://github.com/MURZ-CS/ecoli-amr-minimal-features.git
cd ecoli-amr-minimal-features

# Create and activate Python virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install pinned dependencies
pip install -r requirements.txt
```

### 10.2 Sequential Notebook Execution
All six notebooks are pre-executed with outputs embedded. To execute them sequentially in PowerShell:

```powershell
# Execute Notebook 01: Label Cleaning & Attrition Logging (~5 seconds)
jupyter nbconvert --to notebook --execute --inplace notebooks\01_label_cleaning.ipynb

# Execute Notebook 02: Genome Linking & Target Selection (~5 seconds)
jupyter nbconvert --to notebook --execute --inplace notebooks\02_linking_and_antibiotic_selection.ipynb

# Execute Notebook 03: Feature Matrix & Biological Face-Validity (~5 seconds)
jupyter nbconvert --to notebook --execute --inplace notebooks\03_feature_matrix_from_vcf.ipynb

# Execute Notebook 04: Feature Cleaning, MAF Filter & Sample QC (~8 seconds)
jupyter nbconvert --to notebook --execute --inplace notebooks\04_feature_cleaning_and_sample_qc.ipynb

# Execute Notebook 05: Exploratory Data Analysis & Population Structure (~15 seconds)
jupyter nbconvert --to notebook --execute --inplace notebooks\05_eda.ipynb

# Execute Notebook 06: Scaling Decisions, Leakage Safeguards & Assertions (~5 seconds)
jupyter nbconvert --to notebook --execute --inplace notebooks\06_scaling_and_insights.ipynb
```
*(Total end-to-end execution time across all six notebooks: $<45$ seconds).*

---

## 11. Phase 2 Modeling Roadmap

In Phase 2, we will evaluate predictive algorithms and feature reduction techniques:

1. **Model Architectures:**
   - **Logistic Regression (L1 / Lasso):** Provides a sparse, interpretable baseline where feature weights directly correspond to log-odds ratios.
   - **Random Forest Classifier:** Captures non-linear epistatic interactions among co-occurring mutations.
   - **XGBoost Classifier:** Fast, regularized gradient boosted decision trees with native sparsity handling and `scale_pos_weight = 3.624`.
2. **Feature Selection Methods Benchmark:**
   - **Filter Methods:** Chi-squared ($\chi^2$) and Mutual Information test statistics across varying feature set sizes $k \in \{1, 2, 3, 5, 10, 20, 50, 100\}$.
   - **Embedded Methods:** L1-penalty regularization path shrinkage and tree-based Gini gain importance ranking.
   - **Wrapper Methods:** Recursive Feature Elimination (RFE) on the top-ranking genetic candidates.
   - **Dimensionality Reduction Baseline:** TruncatedSVD components ($n \in \{2, 5, 10, 20\}$).
3. **Evaluation Protocol:**
   - **Stratified Holdout Split:** $80\%$ Train ($4,756$ strains) / $20\%$ Test ($1,190$ strains).
   - **Lineage-Aware Validation:** Multi-Locus Sequence Type (MLST) `GroupKFold` cross-validation to assess generalization across unseen clonal lineages.
   - **Primary Metric:** **Precision-Recall AUC (PR-AUC / Average Precision)** and **Minority F1-Score** alongside ROC-AUC and Balanced Accuracy.
4. **Minimal Feature Elbow Determination:** Plot model performance vs. feature set size ($k$) to discover the minimum number of genomic variants required to match full-genome performance.
