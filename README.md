# Trimming the Genome: A Minimal Feature Approach to Predicting Antibiotic Resistance in *Escherichia coli*

**Course:** Data Science (Semester 7)  
**Deliverable:** Phase 1 (Data Cleaning, Preprocessing, Quality Control, EDA, and Biological Insights — No Model Training)  
**Authors:**  
- **Muneeb Ur Rehman** (Roll No: `23L-0511`)  
- **M. Asad Usman** (Roll No: `23L-0740`)  

---

## 1. Project Overview & Motivation

Antimicrobial Resistance (AMR) is one of the leading global public health threats of the 21st century. Traditional phenotypic antimicrobial susceptibility testing (AST)—such as broth microdilution, agar dilution, and disk diffusion—relies on culturing live bacterial isolates in clinical laboratories. This process requires **24 to 72+ hours** before actionable susceptibility results can be returned to physicians. During this critical window, patients often receive broad-spectrum empiric antibiotics, accelerating the emergence of multidrug-resistant pathogens.

Whole-Genome Sequencing (WGS) offers the potential to diagnose bacterial resistance profiles in hours rather than days. However, modern bioinformatics pipelines frequently dump hundreds of thousands or millions of raw genomic variant markers into complex "black-box" machine learning architectures. While these high-dimensional models achieve reasonable statistical accuracy on benchmark data, they suffer from fundamental clinical shortcomings:
1. **Lack of Interpretability:** Clinicians cannot determine whether a prediction is driven by true causal resistance mechanisms or spurious correlation with background phylogenetic lineage markers.
2. **High Diagnostic Cost:** Sequencing, assembling, and profiling whole bacterial genomes at high coverage is costly and requires specialized bioinformatics infrastructure unavailable in resource-constrained hospitals.
3. **Severe Overfitting Risk:** Estimating millions of parameters from a few thousand bacterial isolates ($p \gg N$) makes models fragile to distribution shifts across novel geographic regions or unseen bacterial strains.

**The Solution:** This project investigates whether a **minimal, interpretable set of genomic features** (single nucleotide polymorphisms / targeted point mutations) can preserve the predictive performance of genome-wide models while keeping diagnostic algorithms transparent, biologically grounded, and cheap.

---

## 2. Problem Statement & Research Question

### Problem Statement
Given whole-genome sequence variant calls from an *Escherichia coli* isolate, predict whether the strain is **Resistant ($1$)** or **Susceptible ($0$)** to a target antibiotic using the smallest possible subset of genetic markers.

### Core Research Questions
1. **Predictive Sufficiency:** Can a minimal panel of $\le 5$ specific target mutations (e.g. in the Quinolone Resistance-Determining Regions of *gyrA* and *parC*) match the classification power (F1-score, Precision-Recall AUC, ROC-AUC) of genome-wide models with $>15,000$ features?
2. **Lineage Invariance:** Do minimal causal feature sets generalize better across independent evolutionary lineages (*E. coli* phylogroups) than full-genome models that risk overfitting to clonal lineage markers?

---

## 3. Related Work & Literature

1. **Wan et al. (2026):** *"Machine learning models for predicting antimicrobial resistance in Escherichia coli from whole-genome sequencing data."* *Frontiers in Microbiology*.  
   [Link to article](https://www.frontiersin.org/journals/microbiology/articles/10.3389/fmicb.2026.1842717/full)  
   *Contribution:* Evaluated genome-wide variant matrices using ensemble models and highlighted the challenge of clonal population structure in microbial resistance prediction.
2. **Bring Horvath et al. (2026):** *"ReGAIN: Regularized Genomic Association and Interaction Networks for Interpretable AMR Prediction."* *Bioinformatics*, 42(7): btag505.  
   [Link to article](https://academic.oup.com/bioinformatics/article/42/7/btag505/8729053)  
   *Contribution:* Proposed feature selection techniques for identifying compact epistatic SNP networks driving bacterial resistance, emphasizing that sparse models offer superior clinical transparency.
3. **Benchmark Dataset — Mets and Morin (2024 / 2026):** *"A standardized genotype-phenotype dataset of 7,000+ Escherichia coli isolates."* Arcadia Science.  
   Zenodo DOI: [10.5281/zenodo.12692732](https://doi.org/10.5281/zenodo.12692732)  
   *Contribution:* Provides curated WGS variant calls and matching BV-BRC resistance phenotypes across thousands of clinical and environmental *E. coli* isolates.

---

## 4. Dataset Details

- **Origin:** Arcadia Science *E. coli* AMR dataset hosted on Zenodo ([DOI: 10.5281/zenodo.12692732](https://doi.org/10.5281/zenodo.12692732)).
- **Archive Size:** $\approx 6.1$ GB compressed archive (unpacks to $\approx 25$ GB of metadata, annotations, and VCF files).
- **Scale:** Over 7,000 sequenced *E. coli* genomes with $\approx 2.4$ million raw variant sites and matching susceptibility labels across 77 standardized antibiotics from the Bacterial and Viral Bioinformatics Resource Center (BV-BRC).
- **Primary Target Antibiotic:** **Ciprofloxacin** (Fluoroquinolone class)
  - **Cleaned Cohort:** **5,946 linked strains**
  - **Target Variable:** Binary ground truth (`1` = Resistant, `0` = Susceptible)
  - **Class Distribution:** 1,286 Resistant ($21.6\%$) vs. 4,660 Susceptible ($78.4\%$)
- **Backup Target:** **Ampicillin** (Beta-lactam class: 4,869 linked strains, $50.0\%$ Resistant)
- **Features:** Binary indicator variables ($0$ or $1$) representing the presence or absence of specific non-silent alternate alleles.

### Raw Data Download & Extraction Instructions
1. Download the full dataset archive from Zenodo:
   ```powershell
   # URL: https://doi.org/10.5281/zenodo.12692732
   Invoke-WebRequest -Uri "https://zenodo.org/records/12692732/files/ecoli_7000_amr.zip" -OutFile "data\ecoli_7000_amr.zip"
   ```
2. Extract the archive into `data\ecoli_7000_amr\`:
   ```powershell
   Expand-Archive -Path "data\ecoli_7000_amr.zip" -DestinationPath "data\ecoli_7000_amr"
   ```
3. Verify that the directory tree under `data\ecoli_7000_amr\` matches the layout described in Section 6.

---

## 5. Repository Structure

```
ecoli-amr-minimal-features/
├── data/
│   ├── ecoli_7000_amr/                          [RAW DATA, GIT-IGNORED - Downloaded from Zenodo]
│   │   ├── dataset_analysis/
│   │   │   └── data/
│   │   │       ├── dataset_analysis/
│   │   │       │   ├── BVBRC_genome_amr_May31.csv      (Raw BV-BRC resistance labels, ~30 MB)
│   │   │       │   └── BVBRC_genome_May31.csv          (Clinical/epidemiological metadata, ~8 MB)
│   │   │       └── antimicrobial_resistance_analysis/
│   │   │           └── SRA_to_genome_name.csv          (SRA-to-genome mapping table, 170 KB)
│   │   └── dataset_generation/
│   │       └── results/vcf/
│   │           └── output.non_silent.vcf.gz            (Whole-genome non-silent VCF, ~315 MB)
│   └── processed/                               [CLEANED & MODEL-READY DATA, COMMITTED TO GIT]
│       ├── X_clean.npz                          (Final cleaned sparse feature matrix: 5,946 x 15,346)
│       ├── features_clean.csv                   (Annotations for all 15,346 cleaned features)
│       ├── samples_clean.csv                    (Cleaned strain identifiers aligned with X_clean)
│       ├── labels_clean.csv                     (Binary ciprofloxacin labels aligned with X_clean)
│       ├── feature_groups.csv                   (550 deduplicated redundant feature mappings)
│       ├── amr_labels_clean.csv                 (Standardized label table across all 77 antibiotics)
│       ├── amr_labels_missing_phenotype.csv     (Traceable partition of 100,617 missing-label records)
│       ├── antibiotic_selection_stats.csv       (Cohort sizes and class rates across all 77 drugs)
│       ├── antibiotic_selection.json            (Machine-readable target selection decision)
│       ├── attrition_log.csv                    (Phenotype label attrition log)
│       ├── attrition_log_phase_d.csv            (Genomic feature attrition log)
│       ├── maf_threshold_results.csv            (Feature retention counts across tested MAF cutoffs)
│       ├── sample_qc.csv                        (Per-strain variant counts and QC metrics)
│       ├── strain_missing_stats.csv             (Per-strain genotype missingness rates)
│       ├── strain_outlier_flags.csv             (262 flagged high-burden outlier strains)
│       └── scaling_decision.txt                 (Mathematical justification of zero-scaling)
├── notebooks/                                   [JUPYTER NOTEBOOKS - ALL FULLY EXECUTED & COMMITTED]
│   ├── 01_label_cleaning.ipynb                  (Label cleaning, conflict voting, attrition tracking)
│   ├── 02_linking_and_antibiotic_selection.ipynb(Genome linking, antibiotic selection, trimethoprim audit)
│   ├── 03_feature_matrix_from_vcf.ipynb         (VCF architecture, haploid coding, biological face-validity)
│   ├── 04_feature_cleaning_and_sample_qc.ipynb  (MAF filtering, sparse hashing, sample QC, missingness)
│   ├── 05_eda.ipynb                             (Exploratory data analysis, TruncatedSVD, clustering)
│   └── 06_scaling_and_insights.ipynb            (Scaling decision, clonal leakage, Phase 1 assertions)
├── images/                                      [PUBLICATION-GRADE VISUALIZATIONS, COMMITTED]
│   ├── label_attrition_waterfall.png            (Step-by-step row attrition in label cleaning)
│   ├── antibiotic_selection_scatter.png         (Linked sample size vs resistant rate scatter)
│   ├── class_balance.png                        (Ciprofloxacin class balance bar chart)
│   ├── variants_per_strain_hist.png             (Mutation burden distribution on log scale)
│   ├── variant_burden_boxplot.png               (Burden comparison between resistant & susceptible)
│   ├── missing_rate_by_label.png                (Missing genotype distribution comparison)
│   ├── variant_frequency_spectrum.png           (Minor allele frequency spectrum on log scale)
│   ├── known_mutations_face_validity.png        (Enrichment of canonical gyrA/parC mutations)
│   ├── clustermap_top40.png                     (Correlation heatmap of top 40 frequent variants)
│   ├── svd_population_structure.png             (TruncatedSVD 2D projection colored by phenotype)
│   └── metadata_resistance_trends.png           (Temporal and geographic resistance surveillance)
├── phase_a_label_cleaning.py                    (Batch automation script for Phase A label cleaning)
├── phase_b_linking_and_selection.py             (Batch automation script for Phase B genome linking)
├── phase_c_feature_matrix.py                    (Batch streaming parser for extracting X from Big VCF)
├── phase_d_feature_cleaning.py                  (Batch master script for Phase D feature QC)
├── requirements.txt                             (Pinned Python dependencies)
├── INSIGHTS.md                                  (Scientific summary of Phase 1 discoveries)
└── README.md                                    (Project master documentation)
```

---

## 6. Raw Data Files Used

| File Path | Size | Description |
| :--- | :--- | :--- |
| `data/ecoli_7000_amr/dataset_analysis/data/dataset_analysis/BVBRC_genome_amr_May31.csv` | $\approx 30$ MB | Raw BV-BRC resistance labels containing 195,795 rows across 12,747 strains and 92 raw antibiotic strings with MIC values and testing standards. |
| `data/ecoli_7000_amr/dataset_analysis/data/dataset_analysis/BVBRC_genome_May31.csv` | $\approx 8$ MB | Comprehensive strain metadata containing collection years, isolation countries, and host organisms. |
| `data/ecoli_7000_amr/dataset_analysis/data/antimicrobial_resistance_analysis/SRA_to_genome_name.csv` | $170$ KB | 1-to-1 cross-reference mapping NCBI SRA accession identifiers to human-readable BV-BRC genome strain names (6,983 mapping rows). |
| `data/ecoli_7000_amr/dataset_generation/results/vcf/output.non_silent.vcf.gz` | $\approx 315$ MB | Genome-wide non-silent variant calls across 7,057 sequencing samples covering $\approx 2.4$ million raw variant sites with SnpEff ANN annotations. |

---

## 7. Cleaned Data Inventory (`data/processed/`)

Every file generated by our Phase 1 pipeline is detailed below. All model-ready files are tracked by Git (no file exceeds Git's 50 MB threshold):

| File Name | Size (KB) | Git Status | Description & Regeneration Script |
| :--- | :---: | :---: | :--- |
| `X_clean.npz` | 7,384.7 | Tracked | Final sparse binary feature matrix ($5,946 \times 15,346$). Regenerated by `phase_d_feature_cleaning.py`. |
| `features_clean.csv` | 595.6 | Tracked | Annotations for all 15,346 cleaned features (gene, mutation effect, protein change). From `phase_d_feature_cleaning.py`. |
| `samples_clean.csv` | 257.5 | Tracked | Strain identifiers strictly aligned with the rows of `X_clean.npz`. From `phase_d_feature_cleaning.py`. |
| `labels_clean.csv` | 269.1 | Tracked | Binary ciprofloxacin labels aligned with `X_clean.npz`. From `phase_d_feature_cleaning.py`. |
| `feature_groups.csv` | 502.9 | Tracked | Redundancy mapping identifying the 550 collinear features merged into representative groups. From `phase_d2_duplicates.py`. |
| `amr_labels_clean.csv` | 5,780.0 | Tracked | Authoritative binary labels across all 77 antibiotics (88,368 rows). From `phase_a_label_cleaning.py`. |
| `amr_labels_missing_phenotype.csv` | 14,124.7 | Tracked | 100,617 partitioned records lacking categorical labels (70,184 contain complete MICs). From `phase_a_label_cleaning.py`. |
| `antibiotic_selection_stats.csv` | 3.2 | Tracked | Cohort size, linked strains, and resistance rates for all 77 antibiotics. From `phase_b_linking_and_selection.py`. |
| `antibiotic_selection.json` | 0.3 | Tracked | Machine-readable selection decision (Ciprofloxacin primary, Ampicillin backup). From `phase_b_linking_and_selection.py`. |
| `attrition_log.csv` | 0.8 | Tracked | Row-by-row and strain-by-strain tracking across Phase A label cleaning. From `phase_a_label_cleaning.py`. |
| `attrition_log_phase_d.csv` | 0.3 | Tracked | Feature-by-feature tracking across Phase D genomic filtering. From `phase_d_feature_cleaning.py`. |
| `maf_threshold_results.csv` | 0.2 | Tracked | Cumulative variant retention across candidate MAF thresholds. From `phase_d1_maf_filter.py`. |
| `sample_qc.csv` | 297.4 | Tracked | Per-strain variant counts and phenotype labels. From `phase_d3_sample_qc.py`. |
| `strain_missing_stats.csv` | 413.6 | Tracked | Per-strain genotype missingness rates used for QC audits. From `phase_d4_missingness.py`. |
| `strain_outlier_flags.csv` | 401.6 | Tracked | Outlier audit flags for 262 high-burden strains. From `phase_d3_sample_qc.py`. |
| `scaling_decision.txt` | 0.2 | Tracked | Formal documentation of the zero-scaling mathematical decision. |

---

## 8. Data Cleaning & Quality Control Summary

The Phase 1 data engineering pipeline executed in four distinct phases:

### Phase A: Phenotype Label Cleaning & Audit
1. **Raw Baseline:** 195,795 rows across 12,747 strains and 92 raw antibiotic strings.
2. **Text Standardization:** Lowercased and stripped whitespace; collapsed non-breaking spaces (`\xa0`) such as `cefotaxime/clavulanic acid\xa0`. Reduced distinct antibiotic names from 92 to 91 with zero dropped rows.
3. **Partitioning Missing Records:** Separated 100,617 records lacking categorical labels into `amr_labels_missing_phenotype.csv`. Audited quantitative MIC measurements: 70,184 records contained complete MIC values, signs, and units. (Documented as an explicit project limitation that MICs were not converted without standardized breakpoint tables).
4. **Phenotype Standardization:** Mapped `Nonsusceptible` $\rightarrow$ `Resistant` (6 rows) and `Susceptible-dose dependent` $\rightarrow$ `Susceptible` (4 rows). Dropped 2,059 `Intermediate` records to prevent borderline label noise.
5. **Order-Dependent Conflict Resolution:** Evaluated conflicting laboratory reports **before** deduplication to preserve majority consensus. Among 149 conflicting pairs, 108 were resolved via strict majority voting ($N_R > N_S$ or $N_S > N_R$), while 41 true 50/50 ties were safely dropped.
6. **Final Clean Labels:** **88,368 unique strain-antibiotic pairs** across 8,803 strains and 77 antibiotics (67,943 Susceptible [76.9%], 20,425 Resistant [23.1%]).

### Phase B: Genome Linking & Target Antibiotic Selection
1. **VCF Header Extraction:** Inspected all 7,057 whole-genome sequencing samples from `output.non_silent.vcf.gz` in under 0.2 seconds.
2. **Metadata Mapping:** 6,962 samples mapped 1-to-1 to verified strain names; 95 unmapped SRA accessions were audited and confirmed absent from phenotype tables.
3. **Primary Target Selection:** Selected **Ciprofloxacin** based on:
   - Statistical power: **5,946 linked isolates** (from 7,366 labeled strains).
   - Class representation: **1,286 Resistant ($21.6\%$)** vs. **4,660 Susceptible ($78.4\%$)**.
   - Biological mechanism: Known causal point mutations in core chromosomal genes (*gyrA* and *parC*).
4. **Backup Target:** Selected **Ampicillin** (4,869 linked strains, $50.0\%$ resistant).
5. **Rejection of Trimethoprim:** Formally rejected trimethoprim due to:
   - Linkage collapse: Lost $41.9\%$ of sample size upon linkage (only 700 of 1,204 strains linked).
   - Non-SNP mechanism: Resistance is driven by horizontally acquired plasmid-borne *dfr* genes rather than chromosomal point mutations.
   - Confounded signal: *dfrD* variants exhibited zero correlation with resistance; top correlated variant was an unrelated tetracycline marker (`tet_3`).
   - Inverted mutational burden: Susceptible strains unexpectedly carried more variants (1.19) than resistant strains (0.80).

### Phase C: Sparse Feature Matrix Generation
1. **Stream Extraction:** Extracted 166,538 non-silent variants from the Big VCF using a streaming prefilter ($0.01 \le \text{AF} \le 0.99$, with hardcoded preservation of *gyrA* and *parC*).
2. **Bug Post-Mortem:**
   - Corrected 1,420 empty rows by strictly constraining the matrix to the 5,946 linked strains.
   - Decomposed multi-allelic sites into distinct binary columns per alternate allele.
   - Corrected the *parC* S80I coordinate to nucleotide 239 (`LMHECDEF_01124:239 G>T`, `p.Ser80Ile`).
   - Normalized denominators to the 5,946 sequenced strains ($N_{res} = 1,286$, $N_{sus} = 4,660$).

### Phase D: Feature Filtering, Deduplication & Sample QC
1. **Constant Column Removal:** Vectorized CSC column sums identified and removed 17,398 constant columns (zero carriers in the linked cohort).
2. **MAF Thresholding:** Applied standard GWAS thresholds ($\text{MAF} \ge 1.0\%$ and $\ge 10$ carrier strains). Retained 15,896 informative variants and removed 150,642 rare/constant variants ($15,896 + 150,642 = 166,538$).
3. **Collinear Deduplication:** Sparse column hashing detected 550 identical copy features ($\rho = 1.0$), reducing feature dimension to **15,346 unique predictors**.
4. **Sample Quality Control:** Exactly 0 zero-variant strains. 262 strains flagged by the $1.5 \times \text{IQR}$ rule were audited and retained as valid evolutionary lineages.
5. **Missingness Audit:** Verified that genotype missingness differs by only $-0.11\%$ between resistant ($75.46\%$) and susceptible ($75.58\%$) strains, confirming a negligible effect size (Cohen's $d = -0.066$) that does not bias classification.

---

## 9. Key Findings & Biological Insights

### What the Data Shows (Empirical Facts)
1. **Extreme Enrichment of Canonical QRDR Mutations:**  
   - ***gyrA* S83L (p.Ser83Leu):** Carried by **$97.9\%$ of resistant strains** (1,259 / 1,286) vs. **$6.3\%$ of susceptible strains** (293 / 4,660) $\rightarrow$ **$15.6\times$ enrichment**.
   - ***gyrA* D87N (p.Asp87Asn):** Carried by **$92.0\%$ of resistant strains** (1,183 / 1,286) vs. **$0.6\%$ of susceptible strains** (27 / 4,660) $\rightarrow$ **$158.9\times$ enrichment**.
   - ***parC* S80I (p.Ser80Ile):** Carried by **$93.2\%$ of resistant strains** (1,198 / 1,286) vs. **$0.5\%$ of susceptible strains** (25 / 4,660) $\rightarrow$ **$173.6\times$ enrichment**.
2. **Combinatorial Epistasis:** Over $90.8\%$ of ciprofloxacin-resistant isolates carry a primary *gyrA* S83L mutation combined with a secondary mutation in *gyrA* (D87N) or *parC* (S80I). In contrast, susceptible strains almost never harbor dual/triple combinations ($<0.5\%$).
3. **Pronounced Population Structure:** TruncatedSVD dimensionality reduction demonstrates that resistant isolates are heavily clustered within specific high-risk clonal lineages (specifically the global pandemic ST131 / phylogroup B2 complex).

### What is Speculation (Hypotheses for Phase 2)
1. **The Minimal Feature Hypothesis:** A panel of $\le 5$ specific QRDR mutations is hypothesized to achieve $>95\%$ of the ROC-AUC and F1-score of the full 15,346-feature genome-wide model.
2. **Accessory Resistance Mechanisms:** The $\approx 2.1\%$ of resistant isolates lacking canonical *gyrA* S83L are hypothesized to harbor plasmid-mediated quinolone resistance genes (*qnrA*, *qnrS*), acetyltransferases (*aac(6')-Ib-cr*), or efflux pump mutations (*marR*, *acrR*).
3. **Out-of-Lineage Generalization:** Minimal causal panels are hypothesized to generalize more robustly across unseen bacterial phylogroups than full-genome models that overfit to clonal passenger SNPs.

### Documented Limitations & Assumptions
1. **Bacterial Clonality:** Clonal expansion introduces deep correlation between neutral lineage markers and phenotypic resistance.
2. **"Missing = Reference" Assumption:** Uncalled genotypes are treated as reference alleles ($0$). While biologically accurate for essential housekeeping genes (*gyrA*, *parC*), this assumption cannot detect true gene deletion events in accessory plasmids.
3. **Multi-Center Historical Breakpoints:** The BV-BRC database spans surveillance across two decades (2000–2022) with evolving clinical testing standards (CLSI vs. EUCAST).
4. **Exclusion of Intermediates:** 2,059 Intermediate records were dropped to enforce clean binary decision boundaries.

---

## 10. Claimed vs. Computed Verification Table

In accordance with strict honesty rules, all 23 expected project milestones were programmatically verified by code in Notebook 06:

| Metric Description | Expected Value | Computed Value | Status |
| :--- | :---: | :---: | :---: |
| **Raw labels rows** | 195,795 | 195,795 | **Match** |
| **Raw unique strains** | 12,747 | 12,747 | **Match** |
| **Raw unique antibiotics** | 92 | 92 | **Match** |
| **Standardized antibiotics** | 91 | 91 | **Match** |
| **Missing phenotype rows** | 100,617 | 100,617 | **Match** |
| **Intermediate rows dropped** | 2,059 | 2,059 | **Match** |
| **Conflicting label pairs** | 149 | 149 | **Match** |
| **Majority-resolved pairs** | 108 | 108 | **Match** |
| **Tie-dropped pairs** | 41 | 41 | **Match** |
| **Cleaned label pairs** | 88,368 | 88,368 | **Match** |
| **Cleaned unique strains** | 8,803 | 8,803 | **Match** |
| **Cleaned antibiotics** | 77 | 77 | **Match** |
| **Total VCF samples in header** | 7,057 | 7,057 | **Match** |
| **Mapped VCF samples** | 6,962 | 6,962 | **Match** |
| **Unmapped SRA accessions** | 95 | 95 | **Match** |
| **Ciprofloxacin labeled strains (clean)** | 7,366 | 7,366 | **Match** |
| **Ciprofloxacin linked strains** | 5,946 | 5,946 | **Match** |
| **Ciprofloxacin resistant strains** | 1,286 | 1,286 | **Match** |
| **Ciprofloxacin susceptible strains** | 4,660 | 4,660 | **Match** |
| **Matrix strains before filtering** | 5,946 | 5,946 | **Match** |
| **Matrix variant columns before filtering**| 166,538 | 166,538 | **Match** |
| **Variants retained after MAF filter** | 15,896 | 15,896 | **Match** |
| **Final features after deduplication** | 15,346 | 15,346 | **Match** |
| **Duplicate columns merged** | 550 | 550 | **Match** |
| **Zero-variant strains** | 0 | 0 | **Match** |
| **Strain-level IQR outliers (saved QC)** | 262 | 262 | **Match** |
| ***gyrA* S83L resistant carrier %** | 97.9% | 97.9% | **Match** |
| ***gyrA* S83L susceptible carrier %** | 6.3% | 6.3% | **Match** |
| ***gyrA* D87N resistant carrier %** | 92.0% | 92.0% | **Match** |
| ***gyrA* D87N susceptible carrier %** | 0.6% | 0.6% | **Match** |
| ***parC* S80I resistant carrier %** | 93.2% | 93.2% | **Match** |
| ***parC* S80I susceptible carrier %** | 0.5% | 0.5% | **Match** |

* **Total Discrepancies:** **0** (All values match expected values exactly).

---

## 11. How to Reproduce & Run the Pipeline

### 1. Environment Setup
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

### 2. Execution Order & Commands
All six Jupyter notebooks are pre-executed with outputs embedded. To re-run the notebooks sequentially from PowerShell:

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

## 12. Phase 2 Plan: Modeling & Minimal Feature Selection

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
