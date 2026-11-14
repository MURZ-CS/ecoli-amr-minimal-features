"""
Quick targeted scan: check if gyrA/parC locus IDs appear anywhere in the big VCF.
This avoids re-running the full 5.7-minute parse.
"""
import gzip
import re

BIG_VCF_PATH = r"data\ecoli_7000_amr\dataset_generation\results\vcf\output.non_silent.vcf.gz"

target_loci = ['EBOMLEIB_03869', 'EBOMLEIB_03979', 'EBOMLEIB_01026', 'EBOMLEIB_01008']
found = {l: [] for l in target_loci}

scan_count = 0
with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        scan_count += 1
        parts = line.rstrip('\n').split('\t', 8)
        info = parts[7]
        
        # Check ANN field for target locus IDs
        ann_match = re.search(r'ANN=([^;]+)', info)
        if ann_match:
            ann_str = ann_match.group(1)
            for locus in target_loci:
                if locus in ann_str:
                    found[locus].append({
                        'chrom': parts[0],
                        'pos': parts[1],
                        'ref': parts[3],
                        'alt': parts[4],
                    })

print(f"Scanned {scan_count:,} variant lines")
print()
for locus, variants in found.items():
    print(f"{locus}: {len(variants)} variants found")
    for v in variants[:10]:
        print(f"  {v['chrom']}:{v['pos']} {v['ref']}>{v['alt']}")
    if len(variants) > 10:
        print(f"  ... and {len(variants)-10} more")

# Also check: do ANY variants have gene names like gyrA/parC in ANN?
print()
print("Checking for gene name 'gyrA' or 'parC' in ANN fields...")
gyra_gene = 0
parc_gene = 0
with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        parts = line.rstrip('\n').split('\t', 8)
        info = parts[7]
        ann_match = re.search(r'ANN=([^;]+)', info)
        if ann_match:
            ann_str = ann_match.group(1)
            if 'gyrA' in ann_str:
                gyra_gene += 1
            if 'parC' in ann_str:
                parc_gene += 1

print(f"Variants with 'gyrA' in ANN: {gyra_gene}")
print(f"Variants with 'parC' in ANN: {parc_gene}")
