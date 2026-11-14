# AMR Label & Feature Insights (Phase 1 — Trimethoprim)

>  Brief note: documentation updated a little bit.

## 1. Data source
- **Labels:** `BVBRC_genome_amr_May31.csv` (30 MB) — 195,795 rows, 12,747 strains, 92 antibiotics
- **Variant calls:** `resistance_output.non_silent.vcf.gz` (0.3 MB) — 144 non-silent variants in known resistance genes, 7,057 samples
- **SRA→genome mapping:** `SRA_to_genome_name.csv` — 6,983 mappings (1:1)
- **Target antibiotic:** trimethoprim

## 2. Cleaning decisions (labels)
| Step | Decision | Rationale | Rows affected |
|------|----------|-----------|---------------|
| Text standardization | Lower-case + strip whitespace (incl. `\xa0`) | `cefotaxime/clavulanic acid\xa0` duplicated | 92 → 91 antibiotics |
| Exact duplicates | Drop identical (strain, antibiotic, phenotype) | Same measurement recorded multiple times | −11,498 rows |
| Phenotype filter | Keep only Resistant / Susceptible | `Intermediate` is neither clearly R nor S | −2,013 Intermediate, −93,726 missing |
| Nonsusceptible | Map → Resistant | Means "not susceptible" (only 6 rows) | 6 rows |
| Susceptible-dose dependent | Map → Susceptible | Closer to susceptible (only 4 rows) | 4 rows |
| Conflicting labels | Majority vote per strain+antibiotic; drop ties | Same strain called both R and S | −298 rows (149 combos) |

**Final cleaned labels:** 88,260 rows, 8,803 strains, 77 antibiotics.  
Overall: 67,871 Susceptible (76.9%) / 20,389 Resistant (23.1%).

## 3. Antibiotic choice
**Trimethoprim** selected as primary target:
- 1,204 labeled strains
- 528 Resistant (43.9%) / 676 Susceptible (56.1%) — **most balanced split** among antibiotics with >1,000 strains
- Backup: trimethoprim/sulfamethoxazole (4,090 strains, 33.7% resistant)

## 4. Linking labels to genomes
- VCF has 7,057 samples; 6,962 mapped to genome names (95 SRA accessions not in mapping)
- Trimethoprim labels: 1,204 strains
- **Linked (both VCF + label): 700 strains** (341 Resistant / 359 Susceptible — **48.7% resistant, excellent balance**)
- 504 labeled strains have no VCF data; 6,262 VCF samples have no trimethoprim label

## 5. Feature matrix
- 700 strains × 144 variants (CHROM:POS)
- **Missing data:** 99.21% of genotype calls were `./.` (missing). The VCF stores only variant sites, so an uncalled genotype at a known variant position means the strain did not carry the alt allele.
- **Decision:** Treat missing as 0 (reference allele). Dropping all >50% missing would remove all 144 variants.

## 6. Feature cleaning
| Filter | Removed | Remaining |
|--------|---------|-----------|
| Start | — | 144 |
| Constant variants (1 unique value) | 84 | 60 |
| Near-constant (<1% alt allele frequency) | 47 (additional) | 13 |
| Duplicate content columns | 0 (names differ) | 13 |
| **Final** | **131** | **13** |

Final feature matrix: **700 strains × 13 variants**, all binary 0/1, 0% missing.

Variant allele frequencies (descending):
- LMHECDEF_03475:374 — 26.1%
- LMHECDEF_03475:46 — 15.7%
- LMHECDEF_03475:28 — 11.9%
- LMHECDEF_03475:29 — 10.4%
- FCDKFLAE_04147:572 — 8.0%
- LMHECDEF_03475:10 — 7.4%
- NGHFEPFE_01999:413 — 4.7% (drfD gene — trimethoprim target)
- NGHFEPFE_01999:416 — 4.7% (drfD gene)
- LMHECDEF_03475:236 — 4.4%
- LMHECDEF_03475:283 — 2.3%
- LMHPMMMF_04732:103 — 1.9% (tetA gene)
- LMHECDEF_03475:275 — 1.1%
- LMHECDEF_03475:50 — 1.0%

## 7. Scaling decision
**No scaling applied.** All features are binary 0/1 on a common 0–1 scale. Logistic Regression (L1), Random Forest, and XGBoost handle binary features natively. Scaling would reduce interpretability without improving performance.

## 8. Key EDA findings
- **Class balance:** 359 Susceptible / 341 Resistant (48.7%) — well balanced, no class-weighting strictly needed but recommended for safety.
- **Mean variants per strain:** 1.00 overall. Susceptible: 1.19; Resistant: 0.80. (Surprisingly, susceptible strains carry slightly MORE variants — variants here are not strongly predictive individually.)
- **Top resistance-associated variant:** FCDKFLAE_04147:572 (tet_3 gene, tetracycline resistance) — present in 11.7% of resistant vs 4.5% of susceptible strains (diff +7.3%). Note: this is a tetracycline gene appearing in trimethoprim data, suggesting possible co-occurrence or cross-resistance patterns.
- **drfD variants** (the actual trimethoprim resistance gene, NGHFEPFE_01999:413/416) show NO resistance association (diff ≈ 0) — present equally in resistant and susceptible strains.
- **Sparsity:** 13 features for 700 samples — features << samples, good for interpretable modeling but limited signal.
- **Correlations:** Low correlation among top variants (heatmap shows most |r| < 0.3).

## 9. Implications for Phase 2 modeling
- **Target:** trimethoprim resistance (binary)
- **Features:** 13 binary variant features (minimal, interpretable)
- **Sample size:** 700 — modest; use stratified cross-validation
- **Class imbalance:** Mild (48.7% resistant); class weights optional
- **Feature << samples:** Low risk of overfitting; L1 Logistic Regression appropriate for feature selection
- **Expected signal:** Weak to moderate — individual variants show small frequency differences (max +7.3%)
