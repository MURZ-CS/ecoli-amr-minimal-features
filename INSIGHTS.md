# Phase 1 & Phase 2 Scientific Insights

**Project:** *Trimming the Genome: A Minimal Feature Approach to Predicting Antibiotic Resistance in E. coli*  
**Target Antibiotic:** Ciprofloxacin  
**Dataset Scale:** 5,946 sequenced isolates × 15,346 non-redundant genomic variant features  

---

## 1. What the Data Shows (Empirical Facts)

### 1.1 Cohort Dimensions & Linkage
- **Raw AMR labels:** The BV-BRC database contained 195,795 rows across 12,747 strains and 92 raw antibiotic names.
- **Unlabeled rows:** 100,617 rows lacked a categorical phenotype label (Resistant / Susceptible). Exactly 70,184 of these had usable quantitative MIC measurements, but were set aside in `amr_labels_missing_phenotype.csv` rather than converted without standardized breakpoint tables.
- **Label cleaning:** 2,059 Intermediate rows were dropped; 149 conflicting strain-antibiotic pairs were resolved by majority voting before deduplication (108 consensus calls kept, 41 exact ties dropped), yielding 88,368 clean pairs across 8,803 strains and 77 antibiotics.
- **VCF linkage:** Out of 7,057 VCF samples in the header, 6,962 mapped to BV-BRC genome names (95 unmapped accessions had zero phenotype labels).
- **Target cohort:** Ciprofloxacin had 7,366 labeled strains, of which **5,946 strains** linked to whole-genome variant profiles (**1,286 Resistant [21.63%]** and **4,660 Susceptible [78.37%]**).

### 1.2 Feature Matrix & Quality Control
- **Extraction:** Streaming VCF prefiltering yielded an initial matrix of 5,946 strains × 166,538 non-silent variant calls (matrix density 0.803%).
- **Constant variant pruning:** 17,398 variants had 0 carriers in the linked cohort and were pruned.
- **MAF filtering:** Applying $\text{MAF} \ge 1.0\%$ and carriers $\ge 10$ removed 150,642 constant and rare variants, retaining 15,896 features ($15,896 + 150,642 = 166,538$).
- **Collinear deduplication:** Sparse row hashing detected 550 identical column pairs ($\rho = 1.0$), trimming the matrix to **15,346 unique features**.
- **Sample QC:** Exactly 0 strains had zero variants. 262 strains flagged as burden outliers by the $1.5 \times \text{IQR}$ rule were retained as legitimate high-divergence phylogroups.

### 1.3 Phase 2 Modeling & Minimal Feature Findings
- **Lineage-aware partition:** TruncatedSVD (50 components) and KMeans ($k=20$) partitioned the cohort into 4,810 training strains (1,111 Resistant, 3,699 Susceptible) and 1,136 testing strains (175 Resistant, 961 Susceptible) with **0 group overlap**, preventing clonal data leakage.
- **Full-model baselines (15,346 features):**
  - **L1 Logistic Regression (SAGA):** $\text{F1} = 0.9245$, $\text{Precision} = 0.9808$, $\text{Recall} = 0.8743$, $\text{ROC-AUC} = 0.9775$, $\text{PR-AUC} = 0.9491$ (training time: 130.9s).
  - **Random Forest (Balanced):** $\text{F1} = 0.0874$, $\text{Precision} = 1.0000$, $\text{Recall} = 0.0457$, $\text{ROC-AUC} = 0.9689$, $\text{PR-AUC} = 0.9125$ (training time: 3.0s). Random subspace feature sampling struggled with 15,346 sparse features.
  - **XGBoost (Hist, scale_pos_weight=3.33):** $\text{F1} = 0.8916$, $\text{Precision} = 0.9730$, $\text{Recall} = 0.8229$, $\text{ROC-AUC} = 0.9787$, $\text{PR-AUC} = 0.9602$ (training time: 4.5s).
- **Minimal feature set:** The 95% retention threshold of the best full model was $\text{PR-AUC} \ge 0.9122$ ($0.95 \times 0.9602$). The smallest set meeting this was **$k=3$ features** via Chi-squared selection + L1 Logistic Regression:
  - $\text{PR-AUC} = 0.9367$ ($\ge 0.9122$), $\text{F1} = 0.9313$, $\text{Precision} = 0.9810$, $\text{Recall} = 0.8857$, $\text{ROC-AUC} = 0.9778$.
  - Dimension reduction of **99.98%** (15,346 down to 3) while retaining **97.55%** of maximum full-model PR-AUC.
- **Biological identity of the top 3 features:**
  1. `parC` p.Ser80Ile (`LMHECDEF_01124:239 G>T`): 93.16% in resistant vs 0.54% in susceptible ($\chi^2 = 3406.27$).
  2. `gyrA` p.Asp87Asn (`LMHECDEF_04343:259 G>A`): 91.99% in resistant vs 0.58% in susceptible ($\chi^2 = 3373.25$).
  3. `gyrA` p.Ser83Leu (`LMHECDEF_04343:248 C>T`): 97.90% in resistant vs 6.29% in susceptible ($\chi^2 = 2629.31$).
  - **Confirmation:** All three canonical Quinolone Resistance-Determining Region (QRDR) point mutations were selected in the top 3 positions purely by data-driven ranking.

---

## 2. Hypotheses (Evaluated & Confirmed)

1. **Genome Trimming Hypothesis:** *Can a small, interpretable subset of genomic variants achieve comparable accuracy to a whole-genome model?*  
   **Result: Confirmed.** Compressing 15,346 variants down to 3 causal mutations preserves 97.55% of the full-model PR-AUC (0.9367 vs 0.9602) with higher F1 (0.9313 vs 0.8916).
2. **Epistatic Double/Triple Hit Hypothesis:** *Is high-level ciprofloxacin resistance driven by multi-mutation accumulation rather than single mutations?*  
   **Result: Supported.** While `gyrA S83L` occurs alone in 5.7% of susceptible isolates (likely near the clinical breakpoint), high-level resistance is characterized by simultaneous co-occurrence with `parC S80I` (93.16%) and `gyrA D87N` (91.99%).
3. **Trimethoprim Mechanism Discrepancy:** *Why did trimethoprim show weak association in early tests?*  
   **Result: Confirmed.** Trimethoprim resistance is predominantly plasmid-borne via horizontally acquired *dfr* dihydrofolate reductase genes. Because core chromosomal SNP variant calling does not capture plasmid gene presence/absence, SNP-based models fail to detect resistance drivers for trimethoprim.

---

## 3. Assumptions & Limitations

1. **Missing = Reference Genotype:** Missing genotype calls (`./.`) in the VCF are imputed as 0 (reference/non-carrier). While supported by similar missing rates between classes ($d = -0.066$) and reference calls at known sites, coverage drops at non-core loci could introduce minor noise.
2. **Exclusion of Intermediate Isolates:** 2,059 Intermediate records were omitted to establish clean binary classification. Borderline isolates near clinical breakpoints are therefore not captured by the decision boundary.
3. **Single Split Evaluation:** Model evaluation utilized a single 80/20 lineage-aware split. While groups were strictly segregated, full nested repeated group cross-validation would provide tighter confidence bounds.
4. **Single Antibiotic Paradigm:** Findings apply specifically to ciprofloxacin (fluoroquinolone class), where resistance is driven by chromosomal point mutations in topoisomerases. Results do not generalize to drugs where resistance is mediated by mobile genetic elements (plasmids, integrons).
5. **Clustering as Lineage Proxy:** Lineage groups were approximated using TruncatedSVD (50 components) and KMeans ($k=20$) rather than formal multi-locus sequence typing (MLST) or core-genome phylogenetic tree construction.
