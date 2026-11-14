import gzip
import re
import time

BIG_VCF_PATH = r"data\ecoli_7000_amr\dataset_generation\results\vcf\output.non_silent.vcf.gz"

print("Speed test: prefilter only (first 200,000 data lines)")
print("=" * 60)

test_lines = 200000
scanned = 0
kept = 0
kept_details = []  # (has_calls, all_missing)
start = time.time()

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
        
        if keep:
            kept += 1
            sample_block = parts[8]
            # Fast check: count non-'.' characters
            # If the sample block contains only './.' separated by tabs, it's all missing
            # Quick check: does it contain any digit other than in './.' patterns?
            has_non_missing = False
            for ch in sample_block:
                if ch not in '.\t/\n':
                    has_non_missing = True
                    break
            if has_non_missing:
                kept_details.append('has_calls')
            else:
                kept_details.append('all_missing')

elapsed = time.time() - start
rate = scanned / elapsed
n_has_calls = kept_details.count('has_calls')
n_all_missing = kept_details.count('all_missing')

print(f"Scanned: {scanned:,} lines in {elapsed:.1f}s ({rate:.0f} lines/s)")
print(f"Kept (AF 1-99%): {kept:,} ({100*kept/scanned:.1f}%)")
print(f"  Of kept: has_calls={n_has_calls:,}, all_missing={n_all_missing:,}")
print(f"Estimated total for 783,436 lines: {783436/rate:.0f}s ({783436/rate/60:.1f} min)")
print(f"Estimated kept variants: {int(783436 * kept/scanned):,}")
print(f"Estimated variants needing per-sample parse: {n_has_calls * 783436 // scanned:,}")
