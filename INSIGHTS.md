# Scientific Insights: Phase 1 Preprocessing & Quality Control

**Project:** *Trimming the Genome: A Minimal Feature Approach to Predicting Antibiotic Resistance in E. coli*  
**Authors:** Muneeb Ur Rehman (`23L-0511`) & M. Asad Usman (`23L-0740`)  
**Target Antibiotic:** Ciprofloxacin (Fluoroquinolone class)  
**Dataset Scale:** 5,946 linked isolates × 15,346 non-silent genomic variant features  

---

## 1. Executive Summary

Phase 1 established the data engineering, quality control, exploratory visualizations, and feature selection framework for genomic antimicrobial resistance (AMR) prediction in *Escherichia coli*. Using the Arcadia Science whole-genome variant dataset (Zenodo DOI: 10.5281/zenodo.12692732) and matching phenotypic susceptibility profiles from the BV-BRC database:
- We extracted and cleaned **5,946 sequenced *E. coli* isolates** with confirmed ciprofloxacin resistance phenotypes (**1,286 Resistant [21.6%]** vs. **4,660 Susceptible [78.4%]**).
- We engineered a high-resolution, sparse binary feature matrix reducing **166,538 raw variant calls** down to **15,346 robust, non-redundant genomic features**.
- We demonstrated **extreme biological face-validity** for canonical Quinolone Resistance-Determining Region (QRDR) point mutations in DNA gyrase (*gyrA*) and topoisomerase IV (*parC*).
- We identified deep **clonal population structure** using TruncatedSVD dimensionality reduction and designed a **lineage-aware cross-validation protocol** for Phase 2 to prevent optimistic data leakage.

---

## 2. Rejection of Trimethoprim & Target Selection Rationale

In early preliminary explorations, **trimethoprim** was initially inspected due to balanced raw label counts. However, rigorous data auditing revealed fatal shortcomings that led to its formal rejection:

| Selection Criterion | Trimethoprim (Rejected) | Ciprofloxacin (Selected) | Biological & Methodological Impact |
| :--- | :---: | :---: | :--- |
| **Total Labeled Strains** | 1,204 | 7,366 | Ciprofloxacin provides 6x larger starting cohort. |
| **Linked Strains in VCF** | 700 | **5,946** | Trimethoprim suffered **41.9% sample loss** during linkage (504 strains lost). |
| **Resistant Count** | 341 (48.7%) | **1,286 (21.6%)** | Ciprofloxacin minority class is 3.7x larger in absolute count. |
| **Primary Resistance Driver** | Horizontally acquired plasmid *dfr* genes | **Core chromosomal point mutations (*gyrA* & *parC*)** | Chromosomal SNPs are directly captured by core WGS variant calling. |
| **Biological Correlation** | *dfrD* variants had **0.0** correlation | **15.6x to 173.6x enrichment** | Genuine causal signal vs. spurious plasmid linkage. |
| **Mutation Load Paradox** | Susceptible carried *more* variants (1.19 vs 0.80) | Resistant carry higher burden (1,235 vs 1,192) | Resolves the biological burden paradox. |

**Key Takeaway:** Evaluating candidate phenotypes *after* verifying genomic linkage is critical to prevent severe sample size collapse and confounding.

---

## 3. Data Quality & Feature Engineering Findings

### 3.1 Phenotype Label Curation (`amr_labels_clean.csv`)
1. **Raw Dimensions:** 195,795 records across 12,747 strains and 92 raw antibiotic names.
2. **Text Standardization:** Lowercasing and whitespace collapse merged non-breaking space anomalies (`cefotaxime/clavulanic acid\xa0`), reducing distinct antibiotics from 92 to 91 without dropping records.
3. **Missing Phenotype Partition:** 100,617 rows lacked categorical labels; 70,184 possessed complete quantitative MIC measurements (Value, Sign, and Unit). These were partitioned to `amr_labels_missing_phenotype.csv` rather than converted without standardized breakpoint tables.
4. **Intermediate Exclusion:** 2,059 Intermediate records were dropped to ensure clear binary decision boundaries.
5. **Pre-Deduplication Conflict Resolution:** Evaluating conflicting laboratory reports *before* removing identical duplicates preserved 108 valid majority-vote consensus calls while safely dropping 41 true 50/50 ties.
6. **Clean Cohort:** **88,368 unique strain-antibiotic pairs** across 8,803 strains and 77 antibiotics.

### 3.2 Genomic Feature QC (`X_clean.npz` & `features_clean.csv`)
1. **Raw VCF Extraction:** 166,538 non-silent variants extracted across 5,946 linked strains ($0.803\%$ matrix density).
2. **Constant Variant Pruning:** 17,398 constant columns (0 carriers in the linked cohort) were removed.
3. **Minor Allele Frequency (MAF) Filter:** Applying $\text{MAF} \ge 1.0\%$ and $N_{\text{carriers}} \ge 10$ eliminated 150,642 uninformative or rare variants (including constant columns), retaining 15,896 features ($15,896 + 150,642 = 166,538$).
4. **Collinear Deduplication:** Sparse column hashing detected 550 identical copy features ($\rho = 1.0$), reducing the final feature dimension to **15,346 unique predictors**.
5. **Sample Quality Control:** Exactly 0 zero-variant strains. 262 strains flagged by the $1.5 \times \text{IQR}$ rule were retained as legitimate high-divergence phylogroups.

---

## 4. Biological Face-Validity: Canonical QRDR Mutations

The 15,346 cleaned features were audited for the canonical Quinolone Resistance-Determining Region mutations:

```
Canonical Mutation Penetration in Ciprofloxacin Isolates (N = 5,946)
========================================================================================
Mutation               Coordinate              Resistant (N=1,286)  Susceptible (N=4,660)  Enrichment
----------------------------------------------------------------------------------------
gyrA S83L (p.Ser83Leu) LMHECDEF_04343:248 C>T  1,259 (97.9%)        293 (6.3%)             15.6x
gyrA D87N (p.Asp87Asn) LMHECDEF_04343:259 G>A  1,183 (92.0%)         27 (0.6%)            158.9x
parC S80I (p.Ser80Ile) LMHECDEF_01124:239 G>T  1,198 (93.2%)         25 (0.5%)            173.6x
========================================================================================
```

### Empirical Insights on QRDR Resistance:
1. **Primary Gatekeeper Mutation:** *gyrA* S83L is the necessary primary step in fluoroquinolone resistance, present in nearly 98% of resistant isolates.
2. **Secondary High-Level Resistance:** Single *gyrA* S83L mutations confer low-level resistance (hence its low-frequency presence in 6.3% of susceptible strains near clinical breakpoints). High-level clinical resistance requires a secondary mutation in *gyrA* (D87N) or *parC* (S80I).
3. **Epistatic Mutation Burden:** Over $90.8\%$ of resistant strains carry double or triple mutations simultaneously (*gyrA* S83L + *gyrA* D87N and/or *parC* S80I). Dual mutations in susceptible strains are virtually non-existent ($<0.5\%$).

---

## 5. Methodological Safeguards for Phase 2

### 5.1 Zero Scaling on Binary Features
All 15,346 variant features are binary indicator variables ($0$ or $1$). No scaling is applied in Phase 1:
- Preserves direct log-odds interpretability ($\beta_j = \ln \text{Odds Ratio}$).
- Maintains sparse CSR storage format.
- Prevents artificial variance inflation on rare alleles.
- Any continuous engineered feature in Phase 2 must be scaled **strictly within cross-validation training folds**.

### 5.2 Clonal Data Leakage & Lineage-Aware Cross-Validation
*E. coli* population genetics is characterized by clonal lineages. The TruncatedSVD projection in Notebook 05 revealed tight clustering of resistant isolates within specific pandemic clades (such as ST131). Naive random train/test splitting causes severe optimistic bias because models memorize lineage passenger mutations. In Phase 2, a **lineage-aware split** (`GroupKFold` grouped by Sequence Type / genetic distance cluster) will test whether minimal feature models generalize to unseen lineages.

### 5.3 Class Imbalance Protocol
Ciprofloxacin exhibits a 3.63:1 class ratio (4,660 Susceptible vs. 1,286 Resistant). Phase 2 will utilize cost-sensitive loss functions (`scale_pos_weight = 3.624`, `class_weight='balanced'`) and rank algorithms using **Precision-Recall AUC (PR-AUC)** and **Minority F1-score**.
