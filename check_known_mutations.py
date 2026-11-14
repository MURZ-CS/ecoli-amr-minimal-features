"""
Targeted check: scan gyrA and parC variants in the big VCF for known
resistance mutations (S83L, D87N in gyrA; S80I in parC).
Also count how many strains carry each variant.
"""
import gzip
import re
import json
from pathlib import Path

DATA_ROOT = Path("data/ecoli_7000_amr")
PROCESSED_DIR = Path("data/processed")
MAPPING_PATH = DATA_ROOT / "dataset_analysis" / "data" / "antimicrobial_resistance_analysis" / "SRA_to_genome_name.csv"
BIG_VCF_PATH = DATA_ROOT / "dataset_generation" / "results" / "vcf" / "output.non_silent.vcf.gz"
LABELS_PATH = PROCESSED_DIR / "amr_labels_clean.csv"

import pandas as pd
import numpy as np

print("=" * 70)
print("TARGETED GYRA/PARC RESISTANCE MUTATION CHECK")
print("=" * 70)

# Load cipro-linked strains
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

# Read VCF header to get sample column positions
vcf_samples = []
with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#CHROM"):
            cols = line.rstrip().split("\t")
            vcf_samples = cols[9:]
            break

print(f"VCF samples: {len(vcf_samples):,}")

# Build sample column -> matrix row map for cipro strains only
cipro_col_to_row = {}
for i, sra in enumerate(vcf_samples):
    name = sra_to_name.get(sra, '')
    if name in cipro_strains:
        cipro_col_to_row[i] = name

print(f"Cipro-linked VCF columns: {len(cipro_col_to_row):,}")

# Target: gyrA (EBOMLEIB_03869) and parC (EBOMLEIB_01026)
target_loci = {'gyrA': 'EBOMLEIB_03869', 'parC': 'EBOMLEIB_01026'}

# Known resistance mutations (protein change -> position in gene)
# gyrA is 2628 bp = 875 codons. S83L = codon 83, D87N = codon 87
# parC is 2259 bp = 752 codons. S80I = codon 80
known_checks = {
    'gyrA': {
        83: 'S83L',   # Ser83Leu
        87: 'D87N',   # Asp87Asn
    },
    'parC': {
        80: 'S80I',   # Ser80Ile
    },
}

# Track variants per gene
gyra_variants = []
parc_variants = []

# For known mutations, track which strains carry them
s83l_strains = set()
d87n_strains = set()
s80i_strains = set()

scan_count = 0
start = __import__('time').time()

with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        scan_count += 1
        
        parts = line.rstrip('\n').split('\t', 8)
        chrom = parts[0]
        pos = parts[1]
        ref = parts[3]
        alt = parts[4]
        info = parts[7]
        
        # Parse ANN
        ann_match = re.search(r'ANN=([^;]+)', info)
        if not ann_match:
            continue
        ann_str = ann_match.group(1)
        ann_fields = ann_str.split('|')
        if len(ann_fields) < 5:
            continue
        
        ann_gene = ann_fields[3] if ann_fields[3] else ''
        ann_locus = ann_fields[4] if len(ann_fields) > 4 else ''
        ann_effect = ann_fields[1] if len(ann_fields) > 1 else ''
        ann_pc = ann_fields[10] if len(ann_fields) > 10 and ann_fields[10] else ''
        
        # Check if this variant is in gyrA or parC
        gene = None
        if ann_locus == target_loci['gyrA'] or ann_gene == 'gyrA':
            gene = 'gyrA'
        elif ann_locus == target_loci['parC'] or ann_gene == 'parC':
            gene = 'parC'
        
        if gene is None:
            continue
        
        # Parse HGVS.p to get codon position
        # Format like p.Ser83Leu, p.Asp87Asn, p.Ser80Ile
        codon_pos = None
        aa_from = None
        aa_to = None
        if ann_pc:
            m = re.match(r'p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})', ann_pc)
            if m:
                aa_from = m.group(1)
                codon_pos = int(m.group(2))
                aa_to = m.group(3)
        
        variant_info = {
            'variant_id': f"{chrom}:{pos}",
            'pos': int(pos),
            'ref': ref,
            'alt': alt,
            'gene': gene,
            'locus': ann_locus,
            'effect': ann_effect,
            'protein_change': ann_pc,
            'codon_pos': codon_pos,
        }
        
        if gene == 'gyrA':
            gyra_variants.append(variant_info)
        elif gene == 'parC':
            parc_variants.append(variant_info)
        
        # Check for known mutations
        if gene in known_checks and codon_pos in known_checks[gene]:
            mut_name = known_checks[gene][codon_pos]
            print(f"  FOUND {gene} {mut_name} at {chrom}:{pos} ({ref}>{alt}, {ann_pc})")
            
            # Count strains carrying this variant
            sample_block = parts[8]
            sample_fields = sample_block.split('\t')
            carriers = set()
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
                    if any(int(a) != 0 for a in alleles):
                        carriers.add(row_name)
                except ValueError:
                    continue
            
            if gene == 'gyrA' and codon_pos == 83:
                s83l_strains = carriers
                print(f"    Carriers: {len(carriers)} strains")
            elif gene == 'gyrA' and codon_pos == 87:
                d87n_strains = carriers
                print(f"    Carriers: {len(carriers)} strains")
            elif gene == 'parC' and codon_pos == 80:
                s80i_strains = carriers
                print(f"    Carriers: {len(carriers)} strains")

elapsed = __import__('time').time() - start
print(f"\nScanned {scan_count:,} lines in {elapsed:.1f}s")
print(f"  gyrA variants: {len(gyra_variants)}")
print(f"  parC variants: {len(parc_variants)}")

print("\n" + "=" * 70)
print("KNOWN RESISTANCE MUTATION RESULTS")
print("=" * 70)

print(f"\ngyrA S83L (p.Ser83Leu):")
if s83l_strains:
    n_res = len(s83l_strains & resistant_strains)
    n_sus = len(s83l_strains & susceptible_strains)
    print(f"  FOUND - {len(s83l_strains)} strains carry it")
    print(f"    Resistant carriers: {n_res} ({100*n_res/len(resistant_strains):.1f}% of resistant)")
    print(f"    Susceptible carriers: {n_sus} ({100*n_sus/len(susceptible_strains):.1f}% of susceptible)")
else:
    print(f"  NOT FOUND")

print(f"\ngyrA D87N (p.Asp87Asn):")
if d87n_strains:
    n_res = len(d87n_strains & resistant_strains)
    n_sus = len(d87n_strains & susceptible_strains)
    print(f"  FOUND - {len(d87n_strains)} strains carry it")
    print(f"    Resistant carriers: {n_res} ({100*n_res/len(resistant_strains):.1f}% of resistant)")
    print(f"    Susceptible carriers: {n_sus} ({100*n_sus/len(susceptible_strains):.1f}% of susceptible)")
else:
    print(f"  NOT FOUND")

print(f"\nparC S80I (p.Ser80Ile):")
if s80i_strains:
    n_res = len(s80i_strains & resistant_strains)
    n_sus = len(s80i_strains & susceptible_strains)
    print(f"  FOUND - {len(s80i_strains)} strains carry it")
    print(f"    Resistant carriers: {n_res} ({100*n_res/len(resistant_strains):.1f}% of resistant)")
    print(f"    Susceptible carriers: {n_sus} ({100*n_sus/len(susceptible_strains):.1f}% of susceptible)")
else:
    print(f"  NOT FOUND")

# Summary
print("\n" + "=" * 70)
print("DECISION")
print("=" * 70)
has_known = bool(s83l_strains or d87n_strains or s80i_strains)
if has_known:
    print("KNOWN RESISTANCE VARIANTS FOUND - ciprofloxacin is a valid choice")
    print("Continue to Phase D (feature cleaning + outlier analysis)")
else:
    print("NO KNOWN RESISTANCE VARIANTS FOUND")
    print("WARNING: If gyrA/parC variants exist but none are the known")
    print("resistance mutations, the signal may be too weak for ciprofloxacin")
