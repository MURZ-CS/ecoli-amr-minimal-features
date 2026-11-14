"""
Known mutation carrier counts for the 5,946 linked strains.
CORRECTED: handles multi-allelic site at position 240 (three ALT alleles).
"""
import gzip
import re
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path

DATA_ROOT = Path("data/ecoli_7000_amr")
PROCESSED_DIR = Path("data/processed")
MAPPING_PATH = DATA_ROOT / "dataset_analysis" / "data" / "antimicrobial_resistance_analysis" / "SRA_to_genome_name.csv"
BIG_VCF_PATH = DATA_ROOT / "dataset_generation" / "results" / "vcf" / "output.non_silent.vcf.gz"
LABELS_PATH = PROCESSED_DIR / "amr_labels_clean.csv"

print("=" * 70)
print("KNOWN MUTATION CARRIER COUNTS (5,946 linked strains)")
print("=" * 70)

# Load labels
labels = pd.read_csv(LABELS_PATH)
cipro_labels = labels[labels['Antibiotic'] == 'ciprofloxacin']
cipro_strains = set(cipro_labels['Genome Name'].astype(str).str.strip())
resistant_strains = set(cipro_labels[cipro_labels['Resistant Phenotype'] == 'Resistant']['Genome Name'].astype(str).str.strip())
susceptible_strains = set(cipro_labels[cipro_labels['Resistant Phenotype'] == 'Susceptible']['Genome Name'].astype(str).str.strip())

print(f"Cipro-linked strains: {len(cipro_strains):,}")
print(f"  Resistant: {len(resistant_strains):,}")
print(f"  Susceptible: {len(susceptible_strains):,}")

# Load mapping
mapping = pd.read_csv(MAPPING_PATH)
mapping.columns = ["index", "Genome.Name", "SRA.Accession"]
mapping = mapping[["Genome.Name", "SRA.Accession"]].copy()
mapping["Genome.Name"] = mapping["Genome.Name"].astype(str).str.strip()
mapping["SRA.Accession"] = mapping["SRA.Accession"].astype(str).str.strip()
sra_to_name = dict(zip(mapping["SRA.Accession"], mapping["Genome.Name"]))

# Read VCF header
vcf_samples = []
with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#CHROM"):
            cols = line.rstrip().split("\t")
            vcf_samples = cols[9:]
            break

# Map VCF sample column -> matrix row (strain name)
vcf_col_to_strain = {}
for i, sra in enumerate(vcf_samples):
    name = sra_to_name.get(sra, '')
    if name in cipro_strains:
        vcf_col_to_strain[i] = name

print(f"VCF samples: {len(vcf_samples):,}")
print(f"Cipro-linked VCF columns: {len(vcf_col_to_strain):,}")

# Known mutations to check (variant_key -> (gene, mut_name, expected_alt, expected_alt_index))
# Position 240 has three ALT alleles (C>T, C>A, C>G) all giving p.Ser80Arg
# Position 239 has G>T giving p.Ser80Ile
known_positions = [
    ('LMHECDEF_04343:248', 'gyrA', 'S83L (p.Ser83Leu)', 'C>T', 1),
    ('LMHECDEF_04343:259', 'gyrA', 'D87N (p.Asp87Asn)', 'G>A', 1),
    ('LMHECDEF_01124:239', 'parC', 'S80I (p.Ser80Ile)', 'G>T', 1),
    ('LMHECDEF_01124:240', 'parC', 'S80R (p.Ser80Arg) [C>T alt1]', 'C>T', 1),
    ('LMHECDEF_01124:240', 'parC', 'S80R (p.Ser80Arg) [C>A alt2]', 'C>A', 2),
    ('LMHECDEF_01124:240', 'parC', 'S80R (p.Ser80Arg) [C>G alt3]', 'C>G', 3),
]

known_mutation_carriers = {k: set() for k, *_ in known_positions}

print("\nScanning VCF for known mutation strain carriers...")
scan_count = 0
start = time.time()

with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        scan_count += 1
        parts = line.rstrip('\n').split('\t', 8)
        chrom = parts[0]
        pos = parts[1]
        variant_key = f"{chrom}:{pos}"
        
        # Find matching known positions
        matching = [kp for kp in known_positions if kp[0] == variant_key]
        if not matching:
            continue
        
        sample_block = parts[8]
        sample_fields = sample_block.split('\t')
        
        for sample_idx, strain_name in vcf_col_to_strain.items():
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
            except ValueError:
                continue
            
            # Check against each matching known position at this variant key
            for kp in matching:
                _, _, _, expected_alt, expected_alt_index = kp
                if any(v == expected_alt_index for v in vals):
                    known_mutation_carriers[kp[0]].add(strain_name)

elapsed = time.time() - start
print(f"Scanned {scan_count:,} lines in {elapsed:.1f}s")

print("\n" + "=" * 70)
print("KNOWN MUTATION CARRIER COUNTS (5,946 linked strains)")
print("=" * 70)

for variant_key, gene_name, mut_name, expected_alt, expected_alt_index in known_positions:
    carriers = known_mutation_carriers[variant_key]
    n_res = len(carriers & resistant_strains)
    n_sus = len(carriers & susceptible_strains)
    print(f"\n{gene_name} {mut_name} ({variant_key}, ALT={expected_alt}):")
    print(f"  Total carriers: {len(carriers)}")
    print(f"  Resistant carriers: {n_res} ({100*n_res/len(resistant_strains):.1f}% of {len(resistant_strains):,} resistant)")
    print(f"  Susceptible carriers: {n_sus} ({100*n_sus/len(susceptible_strains):.1f}% of {len(susceptible_strains):,} susceptible)")

# Check: does the X_sparse.npz matrix have these variants?
print("\n" + "=" * 70)
print("VERIFYING MATRIX CONTAINS THESE VARIANTS")
print("=" * 70)

features_df = pd.read_csv(PROCESSED_DIR / "features.csv")
for variant_key, gene_name, mut_name, expected_alt, expected_alt_index in known_positions:
    matches = features_df[(features_df['variant_id'] == variant_key) & (features_df['alt'] == expected_alt)]
    if len(matches) > 0:
        m = matches.iloc[0]
        print(f"  {variant_key} {expected_alt}: FOUND in features.csv (gene={m['gene']}, effect={m['effect']}, pc={m['protein_change']})")
    else:
        print(f"  {variant_key} {expected_alt}: NOT FOUND in features.csv")

print("\nDone.")
