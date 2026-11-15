# Phase 1 Insights & Notes

**Project:** Trimming the Genome: A Minimal Feature Approach to Predicting Antibiotic Resistance in E. coli  
**Authors:** Abdul Moiz Ahmed (23L-2528) & Abdul Rehman (23L-0787)  
**Antibiotic target:** Ciprofloxacin  
**Dataset:** 5,946 linked isolates × 15,346 variant features  

---

## Overview

This document summarizes what we found during Phase 1 -- basically everything before the actual modeling. The goal was to get the data clean and understand what we're working with.

The dataset comes from Arcadia Science (Zenodo DOI: 10.5281/zenodo.12692732) which has whole-genome variant calls for about 7,000 E. coli strains, plus phenotype labels from BV-BRC.

After linking genomes to phenotypes and filtering, we ended up with **5,946 strains** -- 1,286 resistant (21.6%) and 4,660 susceptible (78.4%) to ciprofloxacin.

---

## Why we dropped trimethoprim

We initially looked at trimethoprim because it had decent label counts. But after checking:

- Only 700 of its 1,204 labeled strains had a matching VCF genome (41.9% loss)
- The main resistance mechanism is plasmid-carried *dfr* genes, not chromosomal SNPs -- so our variant calls don't capture the actual resistance driver
- The correlation between variants and resistance was basically zero

Ciprofloxacin was much better: 5,946 linked strains, and resistance is driven by well-characterized point mutations in *gyrA* and *parC* that ARE in the VCF.

| | Trimethoprim (dropped) | Ciprofloxacin (chosen) |
|---|---|---|
| Labeled strains | 1,204 | 7,366 |
| Linked in VCF | 700 | 5,946 |
| Resistant | 341 (48.7%) | 1,286 (21.6%) |
| Resistance mechanism | plasmid dfr genes | chromosomal SNPs |

---

## Data cleaning numbers

**Label cleaning:**
- Started with 195,795 raw rows, 12,747 strains, 92 antibiotic names
- 100,617 rows had no categorical phenotype (Resistant/Susceptible) -- just MIC values, which we didn't convert
- Dropped 2,059 Intermediate rows (can't use for binary classification)
- Found 149 conflicting strain-antibiotic pairs; resolved by majority vote before deduplication -- 108 kept, 41 true ties dropped
- Final: 88,368 unique strain-antibiotic pairs, 8,803 strains, 77 antibiotics

**Feature matrix:**
- Raw VCF: 5,946 strains × 166,538 variants (density ~0.8%)
- Removed 17,398 constant columns (zero carriers in this cohort)
- MAF >= 1% filter: kept 15,896 features (removed 150,642)
- Deduplication by sparse hashing: removed 550 identical columns
- Final: **15,346 features**
- Zero-variant strains: 0

---

## Face validity check: gyrA and parC mutations

This was the most satisfying part of Phase 1. If the pipeline is correct, the known resistance mutations should show up clearly in the data.

```
Mutation               Coordinate              Resistant (N=1286)  Susceptible (N=4660)  Enrichment
gyrA S83L              LMHECDEF_04343:248 C>T  1259 / 97.9%        293 / 6.3%            15.6x
gyrA D87N              LMHECDEF_04343:259 G>A  1183 / 92.0%        27  / 0.6%           158.9x
parC S80I              LMHECDEF_01124:239 G>T  1198 / 93.2%        25  / 0.5%           173.6x
```

These numbers are exactly what the literature says:
- gyrA S83L is the "first step" -- almost every resistant strain has it, but it alone gives only low-level resistance (which is why ~6% of susceptible strains also carry it, near the clinical breakpoint)
- High-level resistance needs a second mutation -- D87N or parC S80I on top of S83L
- Over 90.8% of resistant strains carry two or more of these simultaneously

---

## Population structure

The TruncatedSVD (2 components) scatter showed clear clustering. Resistant strains concentrate in a few clades -- this is the pandemic ST131 lineage. This is a problem for modeling: a naive random split will leak clonal relatives between train and test, inflating performance numbers.

For Phase 2 we need lineage-aware cross-validation (GroupKFold by sequence type or genetic distance cluster).

---

## Scaling decision

All 15,346 features are binary (0/1). No scaling needed for Phase 1.

For Phase 2: if we add any continuous feature (like variant count per strain), scale it inside the cross-validation loop, never on the full dataset.

---

## Class imbalance

Ratio is about 3.6:1 (susceptible:resistant). Plan for Phase 2:
- Use class_weight='balanced' or scale_pos_weight=3.624 for XGBoost
- Report PR-AUC alongside ROC-AUC (ROC can look good even with bad minority recall)
- No resampling in Phase 1

---

## Limitations to keep in mind

1. **Missing = reference assumption** -- we treat missing genotype calls as "no variant". This is usually right for well-covered SNPs but could be wrong for low-coverage regions.
2. **Mixed lab sources** -- phenotype labels come from many labs with different protocols and testing standards. Some breakpoints have changed over time.
3. **Clonal structure** -- E. coli population is not random. Random splits will give optimistic results.
4. **MIC rows not converted** -- 70,184 rows had MIC measurements but no Resistant/Susceptible label. We didn't attempt to convert them because breakpoints vary by standard (EUCAST vs CLSI) and year.
5. **Intermediate dropped** -- 2,059 intermediate records were excluded, which is standard practice but loses information near the breakpoint.
