"""
Phase D4: Missingness analysis (Phase 1 - NO modeling)
======================================================
- Re-parse VCF for per-strain missing rate (single-pass, only our 15,346 variants)
- Compare per-strain missing rate: resistant vs susceptible (Mann-Whitney + boxplot)
- Missing rate at gyrA S83L, gyrA D87N, parC S80I sites in resistant vs susceptible
- Decision: keep "missing = reference (0)" only if missingness NOT related to label
- Save samples.csv, labels.csv (unchanged), strain_missing_stats.csv
- Print final shapes and attrition table
"""

import time
import gzip
import re
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_ROOT = Path("data/ecoli_7000_amr")
PROCESSED_DIR = Path("data/processed")
IMAGES_DIR = Path("images")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

X_PATH = PROCESSED_DIR / "X_clean.npz"
FEATURES_PATH = PROCESSED_DIR / "features_clean.csv"
SAMPLES_PATH = PROCESSED_DIR / "samples_clean.csv"
LABELS_PATH = PROCESSED_DIR / "labels_clean.csv"
BIG_VCF_PATH = DATA_ROOT / "dataset_generation" / "results" / "vcf" / "output.non_silent.vcf.gz"
MAPPING_PATH = DATA_ROOT / "dataset_analysis" / "data" / "antimicrobial_resistance_analysis" / "SRA_to_genome_name.csv"

print("=" * 70)
print("PHASE D4: MISSINGNESS ANALYSIS")
print("=" * 70)
print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")

print("\n[D4-0] Loading matrix and metadata")
X = sp.load_npz(X_PATH).tocsr()
features = pd.read_csv(FEATURES_PATH)
samples = pd.read_csv(SAMPLES_PATH)
labels = pd.read_csv(LABELS_PATH)

n_strains = X.shape[0]
n_variants = X.shape[1]
n_resistant = int(labels['resistant'].sum())
n_susceptible = int((labels['resistant'] == 0).sum())

sample_list = samples['strain_id'].tolist()
assert sample_list == labels['strain_id'].tolist()

resistant_strains = set(labels[labels['resistant'] == 1]['strain_id'].tolist())
susceptible_strains = set(labels[labels['resistant'] == 0]['strain_id'].tolist())

print(f"  X shape: {X.shape[0]} strains x {X.shape[1]} variants")
print(f"  Labels: {n_resistant} resistant, {n_susceptible} susceptible")

# ============================================================
# Step D4-1: Per-strain missing rate from VCF
# ============================================================
print("\n[D4-1] Re-parsing VCF for per-strain missing rate (single-pass, only our 15,346 variants)")

# Build VCF sample column -> strain row mapping (only cipro-linked)
mapping = pd.read_csv(MAPPING_PATH)
mapping.columns = ["index", "Genome.Name", "SRA.Accession"]
mapping = mapping[["Genome.Name", "SRA.Accession"]].copy()
mapping["Genome.Name"] = mapping["Genome.Name"].astype(str).str.strip()
mapping["SRA.Accession"] = mapping["SRA.Accession"].astype(str).str.strip()
sra_to_name = dict(zip(mapping["SRA.Accession"], mapping["Genome.Name"]))

# Read VCF header to get sample order
vcf_samples = []
with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#CHROM"):
            cols = line.rstrip().split("\t")
            vcf_samples = cols[9:]
            break

# Map VCF sample column index -> strain row index (only cipro-linked)
vcf_col_to_row = {}
for i, sra in enumerate(vcf_samples):
    strain_name = sra_to_name.get(sra, '')
    if strain_name in set(sample_list):
        vcf_col_to_row[i] = sample_list.index(strain_name)

n_cipro_vcf_cols = len(vcf_col_to_row)
print(f"  VCF samples: {len(vcf_samples):,}")
print(f"  Cipro-linked VCF columns: {n_cipro_vcf_cols:,}")

# Set of variant IDs we care about
variant_set = set(features['variant_id'].tolist())
print(f"  Variants to check: {len(variant_set):,}")

strain_missing_count = np.zeros(n_strains, dtype=np.int32)

# Known mutation sites for detailed check
known_sites = {
    'LMHECDEF_04343:248': 'gyrA S83L',
    'LMHECDEF_04343:259': 'gyrA D87N',
    'LMHECDEF_01124:239': 'parC S80I',
}
known_site_missing = {k: {'resistant': 0, 'susceptible': 0, 'total': 0} for k in known_sites}

start = time.time()
lines_scanned = 0
variants_found = 0

with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        lines_scanned += 1
        parts = line.rstrip('\n').split('\t', 8)
        variant_id = f"{parts[0]}:{parts[1]}"
        
        if variant_id not in variant_set:
            continue
        
        variants_found += 1
        sample_block = parts[8]
        sample_fields = sample_block.split('\t')
        
        for vcf_col_idx, row_idx in vcf_col_to_row.items():
            field_idx = vcf_col_idx + 1  # sample_fields[0] = FORMAT
            if field_idx >= len(sample_fields):
                strain_missing_count[row_idx] += 1
                continue
            gt_field = sample_fields[field_idx]
            gt = gt_field.split(':')[0] if ':' in gt_field else gt_field
            if gt in ('./.', '.', ''):
                strain_missing_count[row_idx] += 1
                # Track missing at known sites
                if variant_id in known_sites:
                    strain_name = sample_list[row_idx]
                    if strain_name in resistant_strains:
                        known_site_missing[variant_id]['resistant'] += 1
                    elif strain_name in susceptible_strains:
                        known_site_missing[variant_id]['susceptible'] += 1
                    known_site_missing[variant_id]['total'] += 1

elapsed = time.time() - start
print(f"  Scanned {lines_scanned:,} VCF lines in {elapsed:.1f}s")
print(f"  Found {variants_found:,} of {len(variant_set):,} variants")

strain_missing_rate = strain_missing_count / n_variants
print(f"\n  Per-strain missing rate (over {n_variants} variant columns):")
print(f"    Mean: {strain_missing_rate.mean():.4f} ({100*strain_missing_rate.mean():.2f}%)")
print(f"    Median: {np.median(strain_missing_rate):.4f}")
print(f"    Min: {strain_missing_rate.min():.4f}, Max: {strain_missing_rate.max():.4f}")

# Compare resistant vs susceptible
resistant_mask = labels['resistant'].values == 1
susceptible_mask = labels['resistant'].values == 0

res_missing = strain_missing_rate[resistant_mask]
sus_missing = strain_missing_rate[susceptible_mask]

print(f"\n  Missing rate by label:")
print(f"    Resistant (n={n_resistant}): mean={res_missing.mean():.4f} ({100*res_missing.mean():.2f}%)")
print(f"    Susceptible (n={n_susceptible}): mean={sus_missing.mean():.4f} ({100*sus_missing.mean():.2f}%)")

stat, p_val = mannwhitneyu(res_missing, sus_missing, alternative='two-sided')
print(f"    Mann-Whitney U test: statistic={stat:.1f}, p-value={p_val:.2e}")
missing_related = p_val < 0.05
print(f"    Missingness related to label: {'YES (p < 0.05)' if missing_related else 'NO (p >= 0.05)'}")

# Boxplot
fig, ax = plt.subplots(1, 1, figsize=(6, 5))
bp = ax.boxplot([sus_missing, res_missing], patch_artist=True,
                boxprops=dict(facecolor='#7A77AB', alpha=0.7),
                medianprops=dict(color='black'))
ax.set_xticklabels(['Susceptible', 'Resistant'])
ax.set_ylabel('Missing genotype rate')
ax.set_title('Per-strain missing genotype rate by ciprofloxacin label')
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "missing_rate_by_label.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"    Saved boxplot to images/missing_rate_by_label.png")

# Known mutation site missing rates
print(f"\n  Missing rate at known mutation sites:")
for variant_id, name in known_sites.items():
    km = known_site_missing[variant_id]
    total = km['total']
    if total > 0:
        res_km = km['resistant']
        sus_km = km['susceptible']
        print(f"    {name} ({variant_id}):")
        print(f"      Resistant missing: {res_km} ({100*res_km/n_resistant:.2f}% of {n_resistant})")
        print(f"      Susceptible missing: {sus_km} ({100*sus_km/n_susceptible:.2f}% of {n_susceptible})")
    else:
        print(f"    {name} ({variant_id}): no missing data found")

# Decision
print(f"\n  DECISION: Missing = reference (0) assumption:")
if missing_related:
    print(f"    NOT VALID - missingness is related to label (p = {p_val:.2e})")
    print(f"    This could bias results. Consider: imputation, separate missing indicator,")
    print(f"    or investigate why missingness differs by label.")
else:
    print(f"    VALID - missingness NOT related to label (p = {p_val:.2e})")
    print(f"    Treating missing genotype calls as reference allele (0) is reasonable.")

# Save strain missing stats
strain_missing_df = pd.DataFrame({
    'strain_id': sample_list,
    'missing_count': strain_missing_count,
    'missing_rate': strain_missing_rate,
    'resistant': labels['resistant'].values,
})
strain_missing_df.to_csv(PROCESSED_DIR / "strain_missing_stats.csv", index=False)
print(f"  Saved strain missing stats to data/processed/strain_missing_stats.csv")

# ============================================================
# Step D4-2: Save final outputs
# ============================================================
print("\n[D4-2] Saving final outputs")

samples.to_csv(PROCESSED_DIR / "samples.csv", index=False)
labels.to_csv(PROCESSED_DIR / "labels.csv", index=False)
print(f"  Saved samples.csv ({len(samples)} rows)")
print(f"  Saved labels.csv ({len(labels)} rows)")

attrition = pd.DataFrame([
    {'step': 'Raw variants', 'n_variants': 166538, 'n_strains': 5946, 'reason': 'Initial VCF parse (Phase C)'},
    {'step': 'MAF >= 1% + >= 10 carriers', 'n_variants': 15896, 'n_strains': 5946, 'reason': 'MAF filtering (D1)'},
    {'step': 'Remove identical columns', 'n_variants': 15346, 'n_strains': 5946, 'reason': 'Column deduplication (D2)'},
])
attrition.to_csv(PROCESSED_DIR / "attrition_log_phase_d.csv", index=False)
print(f"  Saved attrition log to data/processed/attrition_log_phase_d.csv")

X_final = sp.load_npz(X_PATH)
print(f"\n" + "=" * 70)
print("PHASE D4 COMPLETE - FINAL SHAPES")
print("=" * 70)
print(f"  X_clean.npz: {X_final.shape[0]} strains x {X_final.shape[1]} variant columns")
print(f"  features_clean.csv: {len(features)} rows")
print(f"  samples.csv: {len(samples)} rows")
print(f"  labels.csv: {len(labels)} rows ({n_resistant} resistant, {n_susceptible} susceptible)")
print(f"  strain_missing_stats.csv: {len(strain_missing_df)} rows")
print(f"\n  Missingness related to label: {'YES' if missing_related else 'NO'}")
print(f"  Missing = reference (0) assumption: {'NOT VALID' if missing_related else 'VALID'}")
print(f"  End time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print()
print(">>> PHASE D COMPLETE <<<")
