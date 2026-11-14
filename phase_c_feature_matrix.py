"""
Phase C v2: Feature Matrix from the Big VCF (CORRECTED)
=======================================================
Fixes vs v1:
  1. Matrix has exactly 5,946 linked strains (assert X.shape[0] == 5946)
  2. Multi-allelic sites: one column per ALT allele (GT=1=first ALT, 2=second, ...)
  3. Re-check gyrA S83L, D87N, parC S80I on 5,946 strains with correct denominators
  4. Report 0/0, ./. and carrier call counts/percentages
"""

import gzip
import re
import json
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path

DATA_ROOT = Path("data/ecoli_7000_amr")
PROCESSED_DIR = Path("data/processed")
CACHE_DIR = PROCESSED_DIR / "cache"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

BIG_VCF_PATH = DATA_ROOT / "dataset_generation" / "results" / "vcf" / "output.non_silent.vcf.gz"
LOCUS_MAP_PATH = PROCESSED_DIR / "locus_gene_map.csv"
LABELS_PATH = PROCESSED_DIR / "amr_labels_clean.csv"
MAPPING_PATH = DATA_ROOT / "dataset_analysis" / "data" / "antimicrobial_resistance_analysis" / "SRA_to_genome_name.csv"
SELECTION_PATH = PROCESSED_DIR / "antibiotic_selection.json"

print("=" * 70)
print("PHASE C v2: FEATURE MATRIX FROM THE BIG VCF (CORRECTED)")
print("=" * 70)

print("\n[C0] INFO fields: AC, AN, ANN available for prefiltering")

print("\n[C1] Loading supporting data")
locus_map = pd.read_csv(LOCUS_MAP_PATH)
locus_to_gene = {}
locus_to_contig = {}
for _, row in locus_map.iterrows():
    lid = row['locus_id']
    locus_to_gene[lid] = row['gene'] if pd.notna(row['gene']) else ''
    locus_to_contig[lid] = row['contig']

target_loci = {
    'gyrA': 'EBOMLEIB_03869',
    'gyrB': 'EBOMLEIB_03979',
    'parC': 'EBOMLEIB_01026',
    'parE': 'EBOMLEIB_01008',
}
print(f"  Target loci: {target_loci}")

labels = pd.read_csv(LABELS_PATH)
cipro_labels = labels[labels['Antibiotic'] == 'ciprofloxacin']
cipro_all_strains = set(cipro_labels['Genome Name'].astype(str).str.strip())
print(f"  Ciprofloxacin-labeled strains (all): {len(cipro_all_strains):,}")

mapping = pd.read_csv(MAPPING_PATH)
mapping.columns = ["index", "Genome.Name", "SRA.Accession"]
mapping = mapping[["Genome.Name", "SRA.Accession"]].copy()
mapping["Genome.Name"] = mapping["Genome.Name"].astype(str).str.strip()
mapping["SRA.Accession"] = mapping["SRA.Accession"].astype(str).str.strip()
sra_to_name = dict(zip(mapping["SRA.Accession"], mapping["Genome.Name"]))

with open(SELECTION_PATH) as f:
    selection = json.load(f)
primary_ab = selection["primary"]
print(f"  Primary antibiotic: {primary_ab}")

print("\n[C2] Reading VCF header for sample IDs")
vcf_samples = []
with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#CHROM"):
            cols = line.rstrip().split("\t")
            vcf_samples = cols[9:]
            break

n_vcf_samples = len(vcf_samples)
print(f"  VCF samples: {n_vcf_samples:,}")

# Determine which cipro-labeled strains are linked (have VCF data)
vcf_sample_names = set()
for sra in vcf_samples:
    name = sra_to_name.get(sra, '')
    if name:
        vcf_sample_names.add(name)

cipro_strains = cipro_all_strains & vcf_sample_names
print(f"  Ciprofloxacin-linked strains (label + genome): {len(cipro_strains):,}")

# Compute resistant/susceptible among LINKED strains only
cipro_labels_linked = cipro_labels[cipro_labels['Genome Name'].astype(str).str.strip().isin(cipro_strains)]
resistant_strains = set(cipro_labels_linked[cipro_labels_linked['Resistant Phenotype'] == 'Resistant']['Genome Name'].astype(str).str.strip())
susceptible_strains = set(cipro_labels_linked[cipro_labels_linked['Resistant Phenotype'] == 'Susceptible']['Genome Name'].astype(str).str.strip())

print(f"    Resistant: {len(resistant_strains):,}")
print(f"    Susceptible: {len(susceptible_strains):,}")
assert len(resistant_strains) + len(susceptible_strains) == len(cipro_strains), \
    f"Resistant + Susceptible != linked strains: {len(resistant_strains)} + {len(susceptible_strains)} != {len(cipro_strains)}"

# Build strain name -> row index map (only cipro-linked strains)
cipro_strain_list = sorted(cipro_strains)
strain_name_to_row = {name: i for i, name in enumerate(cipro_strain_list)}
n_cipro_strains = len(cipro_strain_list)
print(f"  Matrix strains: {n_cipro_strains:,}")

# Map VCF sample column index -> matrix row index (only for cipro-linked)
vcf_col_to_matrix_row = {}
for i, sra in enumerate(vcf_samples):
    name = sra_to_name.get(sra, '')
    if name in cipro_strains:
        vcf_col_to_matrix_row[i] = strain_name_to_row[name]
print(f"  Cipro-linked VCF columns: {len(vcf_col_to_matrix_row):,}")
assert len(vcf_col_to_matrix_row) == n_cipro_strains

# ============================================================
# Step C3: Speed test
# ============================================================
print("\n[C3] Speed test on first 100,000 lines")
test_lines = 100000
scanned = 0
kept = 0
test_start = time.time()

with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        scanned += 1
        if scanned > test_lines:
            break
        parts = line.rstrip('\n').split('\t', 8)
        info = parts[7]
        ac_match = re.search(r'AC=(\d+)', info)
        an_match = re.search(r'AN=(\d+)', info)
        keep = False
        if ac_match and an_match:
            ac = int(ac_match.group(1))
            an = int(an_match.group(1))
            if an > 0:
                af = ac / an
                if 0.01 <= af <= 0.99:
                    keep = True
        if not keep:
            ann_match = re.search(r'ANN=([^;]+)', info)
            if ann_match:
                ann_str = ann_match.group(1)
                ann_fields = ann_str.split('|')
                if len(ann_fields) > 3:
                    field3 = ann_fields[3] if ann_fields[3] else ''
                    for tl in target_loci.values():
                        if field3 == tl:
                            keep = True
                            break
        if keep:
            kept += 1

test_elapsed = time.time() - test_start
test_rate = scanned / test_elapsed
estimated_total = 783436 / test_rate
print(f"  Scanned {test_lines:,} lines in {test_elapsed:.1f}s ({test_rate:.0f} lines/s)")
print(f"  Kept {kept:,} ({100*kept/scanned:.1f}%)")
print(f"  Estimated total: {estimated_total:.0f}s ({estimated_total/60:.1f} min)")
print(f"  Estimated kept variants: {int(783436 * kept/scanned):,}")

if estimated_total > 2700:
    print("  STOP: Estimated time > 45 minutes")
    import sys
    sys.exit(1)

# ============================================================
# Step C4: Full parse with multi-allelic support
# ============================================================
print("\n[C4] Full VCF parse (multi-allelic aware)")

# Column accumulators: each entry is (strain_row, variant_col, gt_value)
all_row_indices = []
all_col_indices = []
all_data_values = []

variant_records = []   # one per (variant, alt_allele) column
variant_call_counts = []  # (n_00, n_missing, n_alt1, n_alt2, ...)

variant_idx = 0
lines_scanned = 0
lines_kept = 0
start_time = time.time()

vcf_col_to_matrix_row = vcf_col_to_matrix_row
target_set = set(target_loci.values())

def parse_gt(gt_field):
    """Return (alt_allele_index, is_missing).
    alt_allele_index: 1=first ALT, 2=second ALT, ...
    is_missing: True if ./. or . or empty
    """
    gt = gt_field.split(':')[0] if ':' in gt_field else gt_field
    if gt in ('./.', '.', ''):
        return None, True
    alleles = gt.split('/')
    alleles = [a for a in alleles if a != '.']
    if len(alleles) == 0:
        return None, True
    try:
        vals = [int(a) for a in alleles]
        # For haploid bacteria, should be single value
        # Return max alt index present
        if any(v != 0 for v in vals):
            return max(vals), False  # return the highest ALT index
        return 0, False  # 0/0 = reference
    except ValueError:
        return None, True

with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        lines_scanned += 1
        parts = line.rstrip('\n').split('\t', 8)
        
        chrom = parts[0]
        pos = parts[1]
        ref = parts[3]
        alt = parts[4]
        info = parts[7]
        
        # Prefilter
        ac_match = re.search(r'AC=(\d+)', info)
        an_match = re.search(r'AN=(\d+)', info)
        keep = False
        if ac_match and an_match:
            ac = int(ac_match.group(1))
            an = int(an_match.group(1))
            if an > 0:
                af = ac / an
                if 0.01 <= af <= 0.99:
                    keep = True
        
        locus_id = ''
        gene = ''
        effect = ''
        protein_change = ''
        
        if not keep:
            ann_match = re.search(r'ANN=([^;]+)', info)
            if ann_match:
                ann_fields = ann_str.split('|') if (ann_str := ann_match.group(1)) else []
                if len(ann_fields) > 3:
                    field3 = ann_fields[3] if ann_fields[3] else ''
                    effect = ann_fields[1] if len(ann_fields) > 1 else ''
                    protein_change = ann_fields[10] if len(ann_fields) > 10 and ann_fields[10] else ''
                    if field3 == target_loci['gyrA']:
                        locus_id = target_loci['gyrA']
                        gene = 'gyrA'
                        keep = True
                    elif field3 == target_loci['parC']:
                        locus_id = target_loci['parC']
                        gene = 'parC'
                        keep = True
        
        if not keep:
            continue
        
        lines_kept += 1
        
        # Parse ALT alleles
        alt_alleles = alt.split(',')
        n_alt = len(alt_alleles)
        
        # Parse sample block
        sample_block = parts[8]
        sample_fields = sample_block.split('\t')
        # sample_fields[0] = FORMAT, sample_fields[j+1] = sample j
        
        # Per-variant call tracking: for each ALT allele, count carriers
        alt_carrier_counts = {i: 0 for i in range(1, n_alt + 1)}
        n_00 = 0
        n_missing = 0
        
        # Track which strains carry each ALT (for known mutation analysis)
        # We'll collect per-alt strain carriers later if needed
        
        any_alt_carrier = False
        
        for sample_idx, row_idx in vcf_col_to_matrix_row.items():
            field_idx = sample_idx + 1
            if field_idx >= len(sample_fields):
                n_missing += 1
                continue
            gt_field = sample_fields[field_idx]
            alt_idx, is_missing = parse_gt(gt_field)
            if is_missing:
                n_missing += 1
            elif alt_idx == 0:
                n_00 += 1
            else:
                alt_carrier_counts[alt_idx] += 1
                any_alt_carrier = True
                all_row_indices.append(row_idx)
                all_col_indices.append(variant_idx + (alt_idx - 1))
                all_data_values.append(alt_idx)  # store the ALT allele index as value
        
        variant_call_counts.append({
            'n_00': n_00,
            'n_missing': n_missing,
            **{f'n_alt{i}': alt_carrier_counts[i] for i in range(1, n_alt + 1)}
        })
        
        variant_idx += n_alt  # one column per ALT allele
        
        # Create one variant record per ALT allele
        for alt_i in range(1, n_alt + 1):
            alt_single = alt_alleles[alt_i - 1]
            variant_records.append({
                'variant_id': f"{chrom}:{pos}",
                'chrom': chrom,
                'pos': int(pos),
                'ref': ref,
                'alt': alt_single,
                'alt_index': alt_i,
                'total_alt_alleles': n_alt,
                'locus_id': locus_id,
                'gene': gene,
                'effect': effect,
                'protein_change': protein_change,
            })
        
        if lines_scanned % 50000 == 0:
            elapsed = time.time() - start_time
            rate = lines_scanned / elapsed
            eta = (783436 - lines_scanned) / rate if rate > 0 else 0
            print(f"  Scanned {lines_scanned:,}/{783436:,} ({100*lines_scanned/783436:.1f}%) "
                  f"| {rate:.0f} lines/s | kept_variant_cols={variant_idx:,} | ETA {eta:.0f}s")

elapsed = time.time() - start_time
print(f"\n  Full parse complete: {lines_scanned:,} scanned, {lines_kept:,} variant lines kept")
print(f"  Total variant columns (multi-allelic expanded): {variant_idx:,}")
print(f"  Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
n_variants = variant_idx

# Build sparse matrix
print("\n[C5] Building sparse matrix")
X = sp.coo_matrix(
    (all_data_values, (all_row_indices, all_col_indices)),
    shape=(n_cipro_strains, n_variants)
).tocsr()
print(f"  Matrix shape: {X.shape[0]} strains x {X.shape[1]} variants")
assert X.shape[0] == 5946, f"Expected 5,946 rows, got {X.shape[0]}"
print(f"  Non-zero entries: {X.nnz:,} ({100*X.nnz/(X.shape[0]*X.shape[1]):.4f}% density)")

total_cells = X.shape[0] * X.shape[1]
n_zero = int((X.shape[0] * X.shape[1]) - X.nnz - sum(vc['n_missing'] for vc in variant_call_counts))
n_missing_total = sum(vc['n_missing'] for vc in variant_call_counts)
n_carrier_total = sum(sum(vc[f'n_alt{i}'] for i in range(1, vc.get('total_alt_alleles', 1)+1)) for vc in variant_call_counts)

print(f"  0/0 calls: {n_zero:,} ({100*n_zero/total_cells:.2f}%)")
print(f"  ././missing calls: {n_missing_total:,} ({100*n_missing_total/total_cells:.2f}%)")
print(f"  ALT carrier calls: {n_carrier_total:,} ({100*n_carrier_total/total_cells:.2f}%)")

X_PATH = PROCESSED_DIR / "X_sparse.npz"
sp.save_npz(X_PATH, X)
print(f"  Saved sparse matrix to {X_PATH}")

sp.save_npz(CACHE_DIR / "phase_c_cache.npz", X)
print(f"  Cached to {CACHE_DIR}/phase_c_cache.npz")

# ============================================================
# Step C6: Save outputs
# ============================================================
print("\n[C6] Saving outputs")

variants_df = pd.DataFrame(variant_records)
VARIANTS_PATH = PROCESSED_DIR / "features.csv"
variants_df.to_csv(VARIANTS_PATH, index=False)
print(f"  Saved {len(variants_df):,} variant annotations")

# Missing stats per variant
variant_missing_stats = []
for i, vc in enumerate(variant_call_counts):
    variant_missing_stats.append({
        'variant_id': variant_records[i]['variant_id'],
        'alt': variant_records[i]['alt'],
        'alt_index': variant_records[i]['alt_index'],
        'n_00': vc['n_00'],
        'n_missing': vc['n_missing'],
        **{f'n_alt{j}': vc[f'n_alt{j}'] for j in range(1, vc.get('total_alt_alleles', 1)+1)}
    })
missing_df = pd.DataFrame(variant_missing_stats)
missing_df.to_csv(PROCESSED_DIR / "variant_call_stats.csv", index=False)
print(f"  Saved variant call stats")

samples_df = pd.DataFrame({'strain_id': cipro_strain_list})
samples_df.to_csv(PROCESSED_DIR / "samples.csv", index=False)
print(f"  Saved {len(samples_df)} sample IDs")

# Save labels aligned to matrix order
labels_aligned = pd.DataFrame({
    'strain_id': cipro_strain_list,
    'resistant': [1 if s in resistant_strains else 0 for s in cipro_strain_list],
})
labels_aligned.to_csv(PROCESSED_DIR / "labels.csv", index=False)
print(f"  Saved labels (resistant={labels_aligned['resistant'].sum()}, susceptible={(labels_aligned['resistant']==0).sum()})")

# ============================================================
# Step C7: gyrA/parC known mutation check on 5,946 strains
# ============================================================
print("\n" + "=" * 70)
print("GYRA AND PARC KNOWN MUTATION CHECK (5,946 strains)")
print("=" * 70)

gyra_variants = [v for v in variant_records if v['gene'] == 'gyrA' or v['locus_id'] == target_loci['gyrA']]
parc_variants = [v for v in variant_records if v['gene'] == 'parC' or v['locus_id'] == target_loci['parC']]

print(f"\ngyrA variants: {len(gyra_variants)}")
for v in sorted(gyra_variants, key=lambda x: x['pos']):
    print(f"  {v['variant_id']}: {v['ref']}>{v['alt']} (alt_index={v['alt_index']}) | {v['effect']} | {v['protein_change']}")

print(f"\nparC variants: {len(parc_variants)}")
for v in sorted(parc_variants, key=lambda x: x['pos']):
    print(f"  {v['variant_id']}: {v['ref']}>{v['alt']} (alt_index={v['alt_index']}) | {v['effect']} | {v['protein_change']}")

print("\n" + "=" * 70)
print(f"KNOWN RESISTANCE MUTATION RESULTS (denominators: R={len(resistant_strains):,}, S={len(susceptible_strains):,})")
print("=" * 70)

# For known mutations, count carriers among the 5,946 strains
known_checks = {
    'gyrA': {83: 'S83L', 87: 'D87N'},
    'parC': {80: 'S80I'},
}

# Re-scan to get strain carriers for known mutations
# We need to go back to the VCF for these specific positions
known_positions = {
    'LMHECDEF_04343:248': ('gyrA', 'S83L', 'C>T', 1),  # p.Ser83Leu, alt_index 1
    'LMHECDEF_04343:259': ('gyrA', 'D87N', 'G>A', 1),  # p.Asp87Asn, first ALT
    'LMHECDEF_01124:239': ('parC', 'S80I', 'G>T', 1),  # p.Ser80Ile (position 240 is the multi-allelic p.Ser80Arg site)
}

# VCF sample column index -> strain name, restricted to ciprofloxacin-linked strains
cipro_col_to_row = {
    i: sra_to_name[sra]
    for i, sra in enumerate(vcf_samples)
    if sra_to_name.get(sra, '') in cipro_strains
}

print("\nScanning VCF for known mutation strain carriers...")
known_mutation_carriers = {k: set() for k in known_positions}

with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        parts = line.rstrip('\n').split('\t', 8)
        chrom = parts[0]
        pos = parts[1]
        variant_key = f"{chrom}:{pos}"
        
        if variant_key not in known_positions:
            continue
        
        gene_name, mut_name, expected_alt, expected_alt_index = known_positions[variant_key]
        
        sample_block = parts[8]
        sample_fields = sample_block.split('\t')
        
        for sample_idx, row_name in cipro_col_to_row.items():
            field_idx = sample_idx + 1
            if field_idx >= len(sample_fields):
                continue
            gt_field = sample_fields[field_idx]
            gt = gt_field.split(':')[0] if ':' in gt_field else gt_field
            if gt in ('./.', '.', ''):
                continue
            alleles = gt.split('/')
            alleles = [a for a in alleles if a != '.']
            if len(alleles) == 0:
                continue
            try:
                vals = [int(a) for a in alleles]
                if any(v == expected_alt_index for v in vals):
                    known_mutation_carriers[variant_key].add(row_name)
            except ValueError:
                continue

print("\n" + "=" * 70)
print("KNOWN MUTATION CARRIER COUNTS (5,946 strains)")
print("=" * 70)

for variant_key, (gene_name, mut_name, expected_alt, expected_alt_index) in known_positions.items():
    carriers = known_mutation_carriers[variant_key]
    n_res = len(carriers & resistant_strains)
    n_sus = len(carriers & susceptible_strains)
    print(f"\n{gene_name} {mut_name} ({variant_key}, {expected_alt}):")
    print(f"  Total carriers: {len(carriers)}")
    print(f"  Resistant carriers: {n_res} ({100*n_res/len(resistant_strains):.1f}% of 1,286 resistant)")
    print(f"  Susceptible carriers: {n_sus} ({100*n_sus/len(susceptible_strains):.1f}% of 4,660 susceptible)")

# ============================================================
# Step C8: Save report and stop
# ============================================================
print("\n" + "=" * 70)
print("PHASE C v2 COMPLETE - STOPPING FOR CONFIRMATION")
print("=" * 70)
print(f"  Lines scanned: {lines_scanned:,}")
print(f"  Variant lines kept: {lines_kept:,}")
print(f"  Matrix shape: {n_cipro_strains} x {n_variants} (strains x variant-allele columns)")
print(f"  0/0 calls: {100*n_zero/total_cells:.2f}%")
print(f"  Missing calls: {100*n_missing_total/total_cells:.2f}%")
print(f"  Carrier calls: {100*n_carrier_total/total_cells:.2f}%")
print(f"  Labels: resistant={len(resistant_strains):,}, susceptible={len(susceptible_strains):,}")
print()
print(">>> WAITING FOR CONFIRMATION BEFORE PHASE D <<<")
