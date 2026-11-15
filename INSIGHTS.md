# Phase 1 Insights

**Project:** Trimming the Genome: A Minimal Feature Approach to Predicting Antibiotic Resistance in *E. coli*  
**Target antibiotic:** ciprofloxacin  
**Final dataset:** 5,946 strains x 15,346 variant features (1,286 resistant, 4,660 susceptible)

This file covers what we learned about the data before any modeling. It separates what the data **shows** from what is still a **hypothesis**.

---

## 1. What the data shows

**Cleaning and linking**
- The label file had 195,795 rows, 12,747 strains and 92 antibiotic names. After cleaning: 88,368 unique (strain, antibiotic) pairs, 8,803 strains, 77 antibiotics.
- 100,617 rows had no Resistant/Susceptible label; 70,184 of them have an MIC value. We set them aside and did not convert them.
- 2,059 `intermediate` rows were dropped. Of 149 conflicting strain-antibiotic pairs, 108 were resolved by strict majority and 41 ties were dropped.
- Of 7,057 genome samples, 6,962 matched a strain name; 95 did not.
- For ciprofloxacin, 7,366 strains have a label and 5,946 of them have a genome.

**Why ciprofloxacin and not trimethoprim**

| | Trimethoprim (rejected) | Ciprofloxacin (chosen) |
|---|---|---|
| Labeled strains | 1,204 | 7,366 |
| Linked to a genome | 700 | 5,946 |
| Resistant rate among linked strains | 48.7% | 21.6% |
| Main resistance mechanism | acquired *dfr* genes | point mutations in *gyrA* and *parC* |

Trimethoprim lost 504 of 1,204 labeled strains at the linking step. Its first EDA showed a weak signal that was not tied to the expected resistance genes (the *dfr* variants were not associated with resistance, and the top variant was a tetracycline marker). Ciprofloxacin resistance comes mainly from point mutations, which variant calls capture, so it suits a variant-based dataset.

**Feature matrix**
- The big VCF gave a 5,946 x 166,538 sparse matrix (one column per variant allele).
- Filtering to variants with minor-allele frequency of at least 1% and at least 10 carriers left 15,896 columns (150,642 removed in total, including 17,398 constant columns). Merging 550 identical columns left **15,346 features**.
- 0 strains have no variants; 1 pair of strains has identical profiles.
- 262 strains are flagged as high-variant-count outliers by the 1.5 x IQR rule. We kept them: a high count usually means a lineage far from the reference genome rather than an error, and the rule always flags some strains on a skewed count.

**Sanity check: the known resistance mutations separate the classes**

| Mutation | Resistant (N = 1,286) | Susceptible (N = 4,660) |
|---|---|---|
| *gyrA* S83L | 1,259 (97.9%) | 293 (6.3%) |
| *gyrA* D87N | 1,183 (92.0%) | 27 (0.6%) |
| *parC* S80I | 1,198 (93.2%) | 25 (0.5%) |

These are consistent with the known quinolone-resistance mutations in *gyrA* and *parC*. They also confirm that labels and genomes are linked correctly. These percentages were computed on the 5,946 linked strains. Earlier versions of the pipeline had bugs (empty rows, wrong denominators, wrong position for *parC* S80I) that gave wrong numbers; they were found and fixed.

**Missingness**
- Mean per-strain missing-genotype rate is about 75.5%: 75.46% in resistant and 75.58% in susceptible strains. The difference is negligible.

**Class imbalance and scaling**
- 4,660 susceptible vs 1,286 resistant (about 3.6 : 1).
- All features are binary (0/1), so no scaling is applied. Scaling would break sparsity and make coefficients harder to interpret.

## 2. Hypotheses (not yet shown)

1. A small number of variants (the three mutations above plus a few more) may carry most of the predictive signal. This is the main Phase 2 question.
2. Resistant strains probably carry two or three of the key mutations together. We have not computed how many.
3. The SVD plot looks structured, which suggests clonal population structure. We did not assign sequence types, so we cannot name lineages.
4. The 293 susceptible strains that carry *gyrA* S83L might carry only that mutation. We have not checked.

## 3. Assumptions and limitations

- **Missing genotype = no variant (reference).** An assumption. Supported by similar missing rates in both classes and by the known sites, where missing means no variant call. It may be wrong in low-coverage regions.
- **Intermediate labels dropped**, which loses information near the breakpoint.
- **MIC-only rows not converted** to labels; this needs breakpoint tables that vary by standard and year.
- **Labels come from many laboratories** with different methods; breakpoints have changed over time.
- **Clonal structure.** A random train/test split would leak close relatives and inflate results. Phase 2 needs a lineage-aware split.
- **One antibiotic only.** The 1% frequency filter also removes rare variants that might matter.

## 4. Implications for Phase 2

- Use stratified, lineage-aware splitting.
- Use class weights (about 3.6 for XGBoost's `scale_pos_weight`) and report PR-AUC next to ROC-AUC. No resampling.
- Any continuous feature added later (for example variants per strain) must be scaled inside the training folds only.
- Compare the full 15,346-feature models with reduced feature sets, and check whether the three known mutations are what the selection methods pick.