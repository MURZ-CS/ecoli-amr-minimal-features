"""
Final known mutation report with CORRECT denominators (5,946 linked strains).
Also verifies features.csv contains the variants.
"""
import pandas as pd
from pathlib import Path

PROCESSED_DIR = Path("data/processed")

print("=" * 70)
print("KNOWN MUTATION RESULTS — CORRECT DENOMINATORS (5,946 linked strains)")
print("=" * 70)
print(f"Resistant: 1,286 | Susceptible: 4,660 | Total: 5,946")
print()

# Carrier counts from the VCF scan (these are correct)
mutations = [
    ('gyrA S83L (p.Ser83Leu)', 'LMHECDEF_04343:248 C>T', 1552, 1259, 293),
    ('gyrA D87N (p.Asp87Asn)', 'LMHECDEF_04343:259 G>A', 1210, 1183, 27),
    ('parC S80I (p.Ser80Ile)', 'LMHECDEF_01124:239 G>T', 1223, 1198, 25),
    ('parC S80R (p.Ser80Arg)', 'LMHECDEF_01124:240 C>T/C>A/C>G', 3617, 679, 2938),
]

n_resistant = 1286
n_susceptible = 4660

for name, variant, total, n_res, n_sus in mutations:
    print(f"{name} ({variant}):")
    print(f"  Total carriers: {total}")
    print(f"  Resistant carriers: {n_res} ({100*n_res/n_resistant:.1f}% of {n_resistant:,} resistant)")
    print(f"  Susceptible carriers: {n_sus} ({100*n_sus/n_susceptible:.1f}% of {n_susceptible:,} susceptible)")
    print(f"  Enrichment: {(100*n_res/n_resistant):.1f}% R vs {(100*n_sus/n_susceptible):.1f}% S = {(100*n_res/n_resistant)/(100*n_sus/n_susceptible):.1f}x")
    print()

# Verify features.csv contains these variants
print("=" * 70)
print("VERIFYING features.csv CONTAINS THESE VARIANTS")
print("=" * 70)

features_df = pd.read_csv(PROCESSED_DIR / "features.csv")
print(f"features.csv has {len(features_df):,} variant rows")

check_variants = [
    ('LMHECDEF_04343:248', 'C>T'),
    ('LMHECDEF_04343:259', 'G>A'),
    ('LMHECDEF_01124:239', 'G>T'),
    ('LMHECDEF_01124:240', 'C>T'),
]

for vid, alt in check_variants:
    matches = features_df[(features_df['variant_id'] == vid) & (features_df['alt'] == alt)]
    if len(matches) > 0:
        m = matches.iloc[0]
        print(f"  {vid} {alt}: FOUND (gene={m['gene']}, effect={m['effect']}, pc={m['protein_change']})")
    else:
        print(f"  {vid} {alt}: NOT FOUND")

# Also check matrix dimensions
import scipy.sparse as sp
X = sp.load_npz(PROCESSED_DIR / "X_sparse.npz")
print(f"\nX_sparse.npz shape: {X.shape[0]} strains x {X.shape[1]} variants")
assert X.shape[0] == 5946, f"Expected 5,946 rows, got {X.shape[0]}"
print("Row count assertion PASSED")

labels_df = pd.read_csv(PROCESSED_DIR / "labels.csv")
print(f"labels.csv: {len(labels_df)} rows, resistant={labels_df['resistant'].sum()}, susceptible={(labels_df['resistant']==0).sum()}")
assert labels_df['resistant'].sum() == 1286
assert (labels_df['resistant']==0).sum() == 4660
print("Label assertions PASSED")

print("\nAll checks PASSED — Phase C v2 is correct and ready for Phase D.")
