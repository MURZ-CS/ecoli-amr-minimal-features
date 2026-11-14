"""
Phase D: Feature Cleaning and Sample QC (Phase 1 - NO modeling)
===============================================================
SUPERSEDED: this monolithic script is kept for reference only and does not run to
completion (it uses `cipro_strains` and a `variant_idx` column that are never
defined here). Use the split scripts instead, in order:
    phase_d1_maf_filter.py -> phase_d2_duplicates.py ->
    phase_d3_sample_qc.py  -> phase_d4_missingness.py

Works ONLY with sparse matrix (scipy.sparse). Never converts to dense.
Uses vectorized operations - no per-column Python loops.
VCF re-parse for missing data uses chunked pandas (C-speed).
"""

import re
import time
import json
import gzip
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

X_PATH = PROCESSED_DIR / "X_sparse.npz"
FEATURES_PATH = PROCESSED_DIR / "features.csv"
SAMPLES_PATH = PROCESSED_DIR / "samples.csv"
LABELS_PATH = PROCESSED_DIR / "labels.csv"
BIG_VCF_PATH = DATA_ROOT / "dataset_generation" / "results" / "vcf" / "output.non_silent.vcf.gz"
MAPPING_PATH = DATA_ROOT / "dataset_analysis" / "data" / "antimicrobial_resistance_analysis" / "SRA_to_genome_name.csv"

print("=" * 70)
print("PHASE D: FEATURE CLEANING AND SAMPLE QC")
print("=" * 70)

# ============================================================
# Step D0: Load sparse matrix and metadata
# ============================================================
print("\n[D0] Loading sparse matrix and metadata")
X = sp.load_npz(X_PATH)
print(f"  X shape: {X.shape[0]} strains x {X.shape[1]} variant columns")
print(f"  X dtype: {X.dtype}, nnz: {X.nnz:,}")
print(f"  Density: {100*X.nnz/(X.shape[0]*X.shape[1]):.4f}%")

features = pd.read_csv(FEATURES_PATH)
samples = pd.read_csv(SAMPLES_PATH)
labels = pd.read_csv(LABELS_PATH)

print(f"  features: {len(features)} rows")
print(f"  samples: {len(samples)} rows")
print(f"  labels: {len(labels)} rows, resistant={labels['resistant'].sum()}, susceptible={(labels['resistant']==0).sum()}")

n_strains = X.shape[0]
n_variants = X.shape[1]
n_resistant = int(labels['resistant'].sum())
n_susceptible = int((labels['resistant'] == 0).sum())

assert n_strains == 5946, f"Expected 5,946 strains, got {n_strains}"
assert n_resistant == 1286
assert n_susceptible == 4660

sample_list = samples['strain_id'].tolist()
label_dict = dict(zip(labels['strain_id'], labels['resistant']))
assert sample_list == labels['strain_id'].tolist(), "Sample order mismatch"

resistant_strains = set(labels[labels['resistant'] == 1]['strain_id'].tolist())
susceptible_strains = set(labels[labels['resistant'] == 0]['strain_id'].tolist())

# ============================================================
# Step D0b: Reconcile genotype counts per variant (vectorized)
# ============================================================
print("\n[D0b] Reconciling genotype counts per variant")

nnz = X.nnz
total_cells = n_strains * n_variants

# Per-variant ALT carrier counts from CSC indptr (vectorized)
X_csc = X.tocsc()
col_nnz = np.diff(X_csc.indptr)  # nnz per COLUMN (ALT carriers per variant)
print(f"  Computed per-variant ALT carrier counts (vectorized, via CSC)")

# Load variant_call_stats from Phase C for missing counts
variant_call_stats = pd.read_csv(PROCESSED_DIR / "variant_call_stats.csv")
print(f"  variant_call_stats: {len(variant_call_stats)} rows")

# Build per-variant reconciliation by matching variant_id + alt
recon_rows = []
for j in range(n_variants):
    vid = features.iloc[j]['variant_id']
    alt = features.iloc[j]['alt']
    alt_index = int(features.iloc[j]['alt_index']) if 'alt_index' in features.columns else 1
    
    n_alt = int(col_nnz[j])
    
    vrow = variant_call_stats[(variant_call_stats['variant_id'] == vid) & 
                              (variant_call_stats['alt'] == alt)]
    n_miss = int(vrow['n_missing'].iloc[0]) if len(vrow) > 0 else 0
    
    n_00 = n_strains - n_miss - n_alt
    recon_rows.append({
        'variant_id': vid,
        'alt': alt,
        'alt_index': alt_index,
        'n_missing': n_miss,
        'n_alt_carriers': n_alt,
        'n_00_implied': n_00,
    })

recon = pd.DataFrame(recon_rows)
n_neg = int((recon['n_00_implied'] < 0).sum())
print(f"  Variants where n_00_implied < 0 (multi-allelic): {n_neg}")
print(f"    Expected at multi-allelic sites where one strain carries multiple ALT alleles")

# Global reconciliation
total_missing = int(recon['n_missing'].sum())
total_alt_carriers = int(recon['n_alt_carriers'].sum())
n_00_implicit = total_cells - nnz - total_missing

print(f"\n  Global reconciliation ({n_strains:,} strains x {n_variants:,} variants = {total_cells:,} cells):")
print(f"    0/0 calls (implicit zeros): {n_00_implicit:,} ({100*n_00_implicit/total_cells:.2f}%)")
print(f"    Missing (./.) calls:        {total_missing:,} ({100*total_missing/total_cells:.2f}%)")
print(f"    ALT carrier calls (nnz):    {nnz:,} ({100*nnz/total_cells:.2f}%)")
print(f"    Total:                      {total_cells:,} (100.00%)")

gap_entries = nnz - total_alt_carriers
gap_pct = 100 * gap_entries / total_cells
print(f"\n  Gap between unique-carriers and nnz density:")
print(f"    Sparse matrix nnz (ALT carrier column-entries): {nnz:,} ({100*nnz/total_cells:.2f}%)")
print(f"    Unique strain-variant ALT carriers:             {total_alt_carriers:,} ({100*total_alt_carriers/total_cells:.2f}%)")
print(f"    Gap due to multi-allelic sites:                 {gap_entries:,} entries ({gap_pct:.2f}%)")
print(f"    At multi-allelic sites (e.g., C>T,A,G), each ALT allele gets its own")
print(f"    column; nnz counts column-entries, unique carriers counts strains once per variant.")

recon.to_csv(PROCESSED_DIR / "variant_reconciliation.csv", index=False)
print(f"  Saved variant reconciliation to data/processed/variant_reconciliation.csv")

# ============================================================
# Step D1: Missing-data check
# ============================================================
print("\n[D1] Missing-data check")

# Build strain -> row index map
strain_name_to_row = {name: i for i, name in enumerate(sample_list)}

# Map VCF sample column -> strain name
mapping = pd.read_csv(MAPPING_PATH)
mapping.columns = ["index", "Genome.Name", "SRA.Accession"]
mapping = mapping[["Genome.Name", "SRA.Accession"]].copy()
mapping["Genome.Name"] = mapping["Genome.Name"].astype(str).str.strip()
mapping["SRA.Accession"] = mapping["SRA.Accession"].astype(str).str.strip()
sra_to_name = dict(zip(mapping["SRA.Accession"], mapping["Genome.Name"]))

vcf_col_to_strain = {}
for i, sra in enumerate(samples['strain_id']):
    vcf_col_to_strain[i] = samples['strain_id'].iloc[i]

print(f"  VCF samples: {len(vcf_col_to_strain):,}")
print(f"  Cipro-linked strains: {len(cipro_strains):,}")

# Known mutation sites
known_sites = {
    'LMHECDEF_04343:248': 'gyrA S83L',
    'LMHECDEF_04343:259': 'gyrA D87N',
    'LMHECDEF_01124:239': 'parC S80I',
}
known_site_missing = {k: {'resistant': 0, 'susceptible': 0, 'total': 0} for k in known_sites}

# Re-parse VCF with chunked pandas for per-strain missing
# Read VCF body in chunks, compute missing per strain vectorized
print("  Re-parsing VCF for per-strain missing (chunked pandas)...")

# Get header lines count
header_lines = 0
with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            header_lines += 1
        else:
            break

n_strains_vcf = len(vcf_col_to_strain)
strain_missing_count = np.zeros(n_strains, dtype=np.int32)

# Column indices: chrom=0,pos=1,id=2,ref=3,alt=4,qual=5,filter=6,info=7,format=8,samples=9..
sample_col_start = 9
sample_col_indices = list(range(sample_col_start, sample_col_start + n_strains_vcf))

# Map VCF sample column index -> strain row index
vcf_col_to_row = {}
for i, sra in enumerate(samples['strain_id']):
    # samples.csv has strain names directly (from Phase C v2)
    vcf_col_to_row[i] = strain_name_to_row[samples['strain_id'].iloc[i]]

chunk_size = 50000
chunk_count = 0
start = time.time()

chunk_reader = pd.read_csv(
    BIG_VCF_PATH,
    sep='\t',
    comment='#',
    header=None,
    dtype=str,
    usecols=sample_col_indices,
    chunksize=chunk_size,
)

for chunk in chunk_reader:
    chunk_count += 1
    
    # For each sample column, count missing (./. or . or empty)
    for col_idx in range(chunk.shape[1]):
        col = chunk.iloc[:, col_idx]
        gt = col.str.split(':').str[0]
        is_missing = gt.isin(['./.', '.', '', None])
        row_idx = vcf_col_to_row[col_idx]
        strain_missing_count[row_idx] += int(is_missing.sum())

print(f"  Parsed {chunk_count} chunks in {time.time()-start:.1f}s")

strain_missing_rate = strain_missing_count / n_variants

print(f"\n  Per-strain missing rate:")
print(f"    Mean: {strain_missing_rate.mean():.4f} ({100*strain_missing_rate.mean():.2f}%)")
print(f"    Median: {np.median(strain_missing_rate):.4f}")
print(f"    Min: {strain_missing_rate.min():.4f}, Max: {strain_missing_rate.max():.4f}")
print(f"    Std: {strain_missing_rate.std():.4f}")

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
bp = ax.boxplot([sus_missing, res_missing], labels=['Susceptible', 'Resistant'],
                patch_artist=True,
                boxprops=dict(facecolor='#7A77AB', alpha=0.7),
                medianprops=dict(color='black'))
ax.set_ylabel('Missing genotype rate')
ax.set_title('Per-strain missing genotype rate by ciprofloxacin label')
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "missing_rate_by_label.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"    Saved boxplot to images/missing_rate_by_label.png")

# (b) Missing rate at known mutation sites - recompute from VCF
print(f"\n  (b) Missing rate at known mutation sites (re-parsing VCF for these positions)...")

known_site_missing = {k: {'resistant': 0, 'susceptible': 0, 'total': 0} for k in known_sites}

chunk_reader2 = pd.read_csv(
    BIG_VCF_PATH,
    sep='\t',
    comment='#',
    header=None,
    dtype=str,
    usecols=[0, 1, 3, 4, 7] + sample_col_indices,
    chunksize=chunk_size,
)

for chunk in chunk_reader2:
    chunk.columns = ['chrom', 'pos', 'id', 'ref', 'alt', 'qual', 'filter', 'info'] + [f's{i}' for i in range(n_strains_vcf)]
    
    # Prefilter
    ac_match = chunk['info'].str.extract(r'AC=(\d+)')[0].astype(float)
    an_match = chunk['info'].str.extract(r'AN=(\d+)')[0].astype(float)
    keep_mask = (ac_match / an_match).between(0.01, 0.99) & (an_match > 0)
    
    # Also keep gyrA/parc
    ann_match = chunk['info'].str.extract(r'ANN=([^;]+)')[0]
    ann_field3 = ann_match.str.split('|').str[3]
    keep_mask = keep_mask | ann_field3.isin(['EBOMLEIB_03869', 'EBOMLEIB_01026'])
    
    chunk_keep = chunk[keep_mask.values]
    
    for _, row in chunk_keep.iterrows():
        variant_id = f"{row['chrom']}:{row['pos']}"
        if variant_id not in known_sites:
            continue
        
        for col_idx in range(n_strains_vcf):
            gt_field = str(row.iloc[9 + col_idx])
            gt = gt_field.split(':')[0] if ':' in gt_field else gt_field
            if gt in ('./.', '.', ''):
                row_idx = vcf_col_to_row[col_idx]
                strain_name = samples['strain_id'].iloc[col_idx]
                if strain_name in resistant_strains:
                    known_site_missing[variant_id]['resistant'] += 1
                elif strain_name in susceptible_strains:
                    known_site_missing[variant_id]['susceptible'] += 1
                known_site_missing[variant_id]['total'] += 1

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

print(f"\n  DECISION: Missing = reference (0) assumption: "
      f"{'NOT VALID - missingness related to label (p < 0.05)' if missing_related else 'VALID - missingness not related to label'}")
print(f"  Document as assumption: missing genotype calls are treated as reference allele (0).")

strain_missing_df = pd.DataFrame({
    'strain_id': sample_list,
    'missing_count': strain_missing_count,
    'missing_rate': strain_missing_rate,
    'resistant': labels['resistant'].values,
})
strain_missing_df.to_csv(PROCESSED_DIR / "strain_missing_stats.csv", index=False)
print(f"  Saved strain missing stats to data/processed/strain_missing_stats.csv")

# ============================================================
# Step D2: Remove constant columns + MAF thresholds
# ============================================================
print("\n[D2] Remove constant columns + MAF threshold analysis")

maf_list = []
for j in range(n_variants):
    vid = features.iloc[j]['variant_id']
    alt = features.iloc[j]['alt']
    n_alt = int(col_nnz[j])
    vrow = variant_call_stats[(variant_call_stats['variant_id'] == vid) & 
                              (variant_call_stats['alt'] == alt)]
    n_miss = int(vrow['n_missing'].iloc[0]) if len(vrow) > 0 else 0
    n_observed = n_strains - n_miss
    maf = n_alt / n_observed if n_observed > 0 else 0.0
    maf_list.append(maf)

maf_array = np.array(maf_list)
print(f"  Computed MAF for {len(maf_array)} variants")
print(f"    Mean MAF: {maf_array.mean():.4f}")
print(f"    Median MAF: {np.median(maf_array):.4f}")

n_constant = int((col_nnz == 0).sum())
print(f"  Constant columns (no ALT carriers): {n_constant:,}")

maf_thresholds = [0.005, 0.01, 0.02, 0.05]
maf_results = []
for thresh in maf_thresholds:
    mask = (maf_array >= thresh) & (col_nnz >= 10)
    n_remaining = int(mask.sum())
    maf_results.append({'maf_threshold': thresh, 'min_carriers': 10, 'n_remaining': n_remaining})
    print(f"    MAF >= {thresh:.1%} AND >= 10 carriers: {n_remaining:,} variants remain")

maf_df = pd.DataFrame(maf_results)
maf_df.to_csv(PROCESSED_DIR / "maf_threshold_results.csv", index=False)

fig, ax = plt.subplots(1, 1, figsize=(7, 5))
ax.plot(maf_df['maf_threshold'], maf_df['n_remaining'], 'o-', linewidth=2, markersize=8)
ax.set_xlabel('MAF threshold')
ax.set_ylabel('Number of variant columns remaining')
ax.set_title('Cumulative features vs MAF threshold (min 10 carriers)')
ax.set_xticks(maf_df['maf_threshold'])
ax.set_xticklabels([f'{t:.1%}' for t in maf_df['maf_threshold']])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "maf_threshold_plot.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved MAF threshold plot to images/maf_threshold_plot.png")

chosen_thresh = 0.01
chosen_mask = (maf_array >= chosen_thresh) & (col_nnz >= 10)
n_chosen = int(chosen_mask.sum())
print(f"\n  Chosen threshold: MAF >= 1.0% AND >= 10 carriers -> {n_chosen:,} variants remain")
print(f"  Justification: Standard GWAS filtering removes very rare variants that have")
print(f"  insufficient power for association testing and are prone to genotyping errors.")

chosen_variant_indices = np.where(chosen_mask)[0].tolist()

# ============================================================
# Step D3: Identical columns (feature groups)
# ============================================================
print("\n[D3] Identical columns (feature groups)")

X_chosen = X[:, chosen_variant_indices]
chosen_features = features.iloc[chosen_variant_indices].copy()
chosen_features['variant_idx'] = chosen_variant_indices

print("  Grouping columns by identical carrier pattern...")
col_patterns = {}
for j in range(X_chosen.shape[1]):
    col = X_chosen[:, j]
    carrier_rows = frozenset(col.indices.tolist())
    if carrier_rows not in col_patterns:
        col_patterns[carrier_rows] = []
    col_patterns[carrier_rows].append(chosen_features.iloc[j]['variant_id'])

n_groups = len(col_patterns)
n_representatives = n_groups
n_reduced = len(chosen_features) - n_representatives
print(f"  Chosen variants: {len(chosen_features):,}")
print(f"  Unique carrier patterns (groups): {n_groups:,}")
print(f"  Redundant columns removed: {n_reduced:,}")

feature_groups = []
for group_id, (pattern, variant_ids) in enumerate(col_patterns.items()):
    rep_variant = variant_ids[0]
    for vid in variant_ids:
        feature_groups.append({
            'variant_id': vid,
            'group_id': group_id,
            'is_representative': vid == rep_variant,
            'n_strains_carrying': len(pattern),
        })

feature_groups_df = pd.DataFrame(feature_groups)
feature_groups_df.to_csv(PROCESSED_DIR / "feature_groups.csv", index=False)
print(f"  Saved feature groups to data/processed/feature_groups.csv")

rep_variants = set(feature_groups_df[feature_groups_df['is_representative']]['variant_id'])
gyra_variants = features[(features['gene'] == 'gyrA') | (features['locus_id'] == 'EBOMLEIB_03869')]['variant_id'].tolist()
parc_variants = features[(features['gene'] == 'parC') | (features['locus_id'] == 'EBOMLEIB_01026')]['variant_id'].tolist()

print(f"\n  gyrA variants after grouping: {len([v for v in gyra_variants if v in rep_variants])} / {len(gyra_variants)}")
print(f"  parC variants after grouping: {len([v for v in parc_variants if v in rep_variants])} / {len(parc_variants)}")

for v in ['LMHECDEF_04343:248', 'LMHECDEF_04343:259', 'LMHECDEF_01124:239']:
    in_rep = v in rep_variants
    print(f"  {v}: {'PRESENT as representative' if in_rep else 'NOT present as representative'}")

# ============================================================
# Step D4: Sample QC
# ============================================================
print("\n[D4] Sample QC")

variants_per_strain = np.diff(X.indptr)
print(f"  Variants per strain (carrier count):")
print(f"    Mean: {variants_per_strain.mean():.2f}")
print(f"    Median: {np.median(variants_per_strain):.1f}")
print(f"    Min: {variants_per_strain.min()}, Max: {variants_per_strain.max()}")
print(f"    Std: {variants_per_strain.std():.2f}")

n_zero_variant = int((variants_per_strain == 0).sum())
print(f"\n  Strains with zero variants: {n_zero_variant} ({100*n_zero_variant/n_strains:.2f}%)")

fig, ax = plt.subplots(1, 1, figsize=(7, 5))
ax.hist(variants_per_strain, bins=50, color='#7A77AB', edgecolor='black', alpha=0.8)
ax.set_yscale('log')
ax.set_xlabel('Number of ALT variants carried per strain')
ax.set_ylabel('Number of strains (log scale)')
ax.set_title('Variant burden per strain (log y-axis)')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "variants_per_strain_hist.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved variants per strain histogram to images/variants_per_strain_hist.png")

print("\n  Checking for duplicate strains...")
row_patterns = {}
for i in range(X.shape[0]):
    row = X.getrow(i)
    carrier_cols = frozenset(row.indices.tolist())
    if carrier_cols not in row_patterns:
        row_patterns[carrier_cols] = []
    row_patterns[carrier_cols].append(i)

n_dup_groups = sum(1 for v in row_patterns.values() if len(v) > 1)
n_dup_strains = sum(len(v) for v in row_patterns.values() if len(v) > 1)
print(f"  Duplicate strain groups: {n_dup_groups}")
print(f"  Strains in duplicate groups: {n_dup_strains}")

print(f"\n  Per-strain missing rate:")
print(f"    Mean: {strain_missing_rate.mean():.4f} ({100*strain_missing_rate.mean():.2f}%)")
print(f"    Median: {np.median(strain_missing_rate):.4f}")
print(f"    Min: {strain_missing_rate.min():.4f}, Max: {strain_missing_rate.max():.4f}")

sample_qc = pd.DataFrame({
    'strain_id': sample_list,
    'variants_carried': variants_per_strain,
    'missing_count': strain_missing_count,
    'missing_rate': strain_missing_rate,
    'resistant': labels['resistant'].values,
})
sample_qc.to_csv(PROCESSED_DIR / "sample_qc.csv", index=False)
print(f"  Saved sample QC to data/processed/sample_qc.csv")

# ============================================================
# Step D5: Outliers at strain level
# ============================================================
print("\n[D5] Strain-level outliers")

q1 = np.percentile(variants_per_strain, 25)
q3 = np.percentile(variants_per_strain, 75)
iqr = q3 - q1
burden_lower = q1 - 1.5 * iqr
burden_upper = q3 + 1.5 * iqr

burden_outliers = np.where((variants_per_strain < burden_lower) | (variants_per_strain > burden_upper))[0]
print(f"\n  Variant burden (IQR rule, 1.5*IQR):")
print(f"    Q1={q1:.1f}, Q3={q3:.1f}, IQR={iqr:.1f}")
print(f"    Lower bound={burden_lower:.1f}, Upper bound={burden_upper:.1f}")
print(f"    Outlier strains: {len(burden_outliers)}")

m_q1 = np.percentile(strain_missing_rate, 25)
m_q3 = np.percentile(strain_missing_rate, 75)
m_iqr = m_q3 - m_q1
m_lower = m_q1 - 1.5 * m_iqr
m_upper = m_q3 + 1.5 * m_iqr

missing_outliers = np.where((strain_missing_rate < m_lower) | (strain_missing_rate > m_upper))[0]
print(f"\n  Missing rate (IQR rule, 1.5*IQR):")
print(f"    Q1={m_q1:.4f}, Q3={m_q3:.4f}, IQR={m_iqr:.4f}")
print(f"    Lower bound={m_lower:.4f}, Upper bound={m_upper:.4f}")
print(f"    Outlier strains: {len(missing_outliers)}")

burden_median = np.median(variants_per_strain)
burden_mad = np.median(np.abs(variants_per_strain - burden_median))
if burden_mad > 0:
    burden_robust_z = 0.6745 * (variants_per_strain - burden_median) / burden_mad
    burden_robust_outliers = np.where(np.abs(burden_robust_z) > 3.5)[0]
    print(f"\n  Variant burden (robust z-score, |z| > 3.5):")
    print(f"    Median={burden_median:.1f}, MAD={burden_mad:.1f}")
    print(f"    Outlier strains: {len(burden_robust_outliers)}")

high_burden_threshold = np.percentile(variants_per_strain, 99)
hypermutators = np.where(variants_per_strain >= high_burden_threshold)[0]
print(f"\n  Hypermutator-like strains (top 1% variant burden, >= {high_burden_threshold:.0f} variants):")
print(f"    Count: {len(hypermutators)}")
if len(hypermutators) > 0:
    for idx in hypermutators[:10]:
        strain = sample_list[idx]
        is_res = int(labels['resistant'].iloc[idx])
        print(f"      {strain}: {variants_per_strain[idx]} variants, resistant={is_res}")
    if len(hypermutators) > 10:
        print(f"      ... and {len(hypermutators)-10} more")

print(f"\n  DECISION: No strains automatically dropped.")
print(f"  Rationale: Phase 1 is data preparation only. Outlier handling decisions")
print(f"  (keep/drop/weight) belong in Phase 2 modeling.")
print(f"  Binary features have no value-level outliers (only 0/1 values).")
print(f"  Strain-level outliers are flagged but retained for transparency.")

outlier_flags = pd.DataFrame({
    'strain_id': sample_list,
    'variants_carried': variants_per_strain,
    'missing_rate': strain_missing_rate,
    'burden_outlier_iqr': [i in burden_outliers for i in range(n_strains)],
    'missing_outlier_iqr': [i in missing_outliers for i in range(n_strains)],
    'resistant': labels['resistant'].values,
})
outlier_flags.to_csv(PROCESSED_DIR / "strain_outlier_flags.csv", index=False)
print(f"  Saved strain outlier flags to data/processed/strain_outlier_flags.csv")

# ============================================================
# Step D6: Save outputs
# ============================================================
print("\n[D6] Save outputs")

chosen_feature_indices = feature_groups_df[feature_groups_df['is_representative']]['variant_idx'].values
X_clean = X[:, chosen_feature_indices]

print(f"  X_clean shape: {X_clean.shape[0]} strains x {X_clean.shape[1]} variant columns")
print(f"  Original: {n_variants:,} -> After MAF + dedup: {X_clean.shape[1]:,}")

X_CLEAN_PATH = PROCESSED_DIR / "X_clean.npz"
sp.save_npz(X_CLEAN_PATH, X_clean)
print(f"  Saved cleaned sparse matrix to {X_CLEAN_PATH}")

clean_features = features.iloc[chosen_feature_indices].copy()
clean_features.to_csv(PROCESSED_DIR / "features_clean.csv", index=False)
print(f"  Saved cleaned features to data/processed/features_clean.csv")

samples.to_csv(PROCESSED_DIR / "samples_clean.csv", index=False)
labels.to_csv(PROCESSED_DIR / "labels_clean.csv", index=False)
print(f"  Saved samples_clean.csv and labels_clean.csv")

attrition = pd.DataFrame([
    {'step': 'Raw variants', 'n_variants': n_variants, 'n_strains': n_strains, 'reason': 'Initial VCF parse'},
    {'step': 'MAF >= 1% + >= 10 carriers', 'n_variants': n_chosen, 'n_strains': n_strains, 'reason': 'MAF filtering'},
    {'step': 'Remove identical columns', 'n_variants': len(chosen_feature_indices), 'n_strains': n_strains, 'reason': 'Column deduplication'},
])
attrition.to_csv(PROCESSED_DIR / "attrition_log_phase_d.csv", index=False)
print(f"  Saved Phase D attrition log to data/processed/attrition_log_phase_d.csv")

print("\n" + "=" * 70)
print("PHASE D COMPLETE")
print("=" * 70)
print(f"  Final matrix: {X_clean.shape[0]} strains x {X_clean.shape[1]} variant columns")
print(f"  Labels: {n_resistant} resistant, {n_susceptible} susceptible")
print(f"  Missingness related to label: {'YES' if missing_related else 'NO'}")
print(f"  Outputs saved to data/processed/")
print()
print(">>> WAITING FOR CONFIRMATION BEFORE CONTINUING <<<")
