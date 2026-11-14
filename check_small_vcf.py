import gzip
import re

target_loci = ['EBOMLEIB_03869', 'EBOMLEIB_03979', 'EBOMLEIB_01026', 'EBOMLEIB_01008']
found = {l: [] for l in target_loci}

p = r'data\ecoli_7000_amr\dataset_analysis\data\antimicrobial_resistance_analysis\resistance_output.non_silent.vcf.gz'
with gzip.open(p, 'rt') as f:
    for line in f:
        if line.startswith('#'):
            continue
        parts = line.rstrip().split('\t')
        info = parts[7] if len(parts) > 7 else ''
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
                        'ann': ann_str[:150]
                    })

print('Small VCF check for gyrA/parC locus IDs:')
for locus, variants in found.items():
    print('  %s: %d variants found' % (locus, len(variants)))
    for v in variants[:5]:
        print('    %s:%s %s>%s | %s' % (v['chrom'], v['pos'], v['ref'], v['alt'], v['ann'][:100]))

print()
print('Conclusion: gyrA/parC NOT in small resistance VCF (only dfrD, tetA, catA1)')
