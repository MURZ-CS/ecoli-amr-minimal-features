"""
Build locus-to-gene lookup table from GFF and cds_eggNog.tsv
"""
import pandas as pd
import re
from pathlib import Path

DATA_ROOT = Path("data/ecoli_7000_amr")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

GFF_PATH = DATA_ROOT / "dataset_generation" / "results" / "pangenome_cds" / "genes.gff"
EGGNOG_PATH = DATA_ROOT / "dataset_analysis" / "data" / "variant_analysis" / "cds_eggNog.tsv"

print("=" * 70)
print("BUILDING LOCUS-TO-GENE LOOKUP TABLE")
print("=" * 70)

# ============================================================
# Parse GFF: extract locus_tag, gene, product, contig, start, end
# ============================================================
print("\n[1] Parsing genes.gff")

gff_records = []
with open(GFF_PATH, 'r') as f:
    for line in f:
        if line.startswith('#'):
            continue
        parts = line.rstrip().split('\t')
        if len(parts) < 9:
            continue
        if parts[2] != 'CDS':
            continue
        
        contig = parts[0]
        start = int(parts[3])
        end = int(parts[4])
        strand = parts[6]
        attrs = parts[8]
        
        # Parse attributes
        attr_dict = {}
        for kv in attrs.split(';'):
            if '=' in kv:
                k, v = kv.split('=', 1)
                attr_dict[k] = v
        
        locus_tag = attr_dict.get('locus_tag', '')
        gene = attr_dict.get('gene', '')
        product = attr_dict.get('product', '')
        name = attr_dict.get('Name', '')
        feature_id = attr_dict.get('ID', '')
        
        gff_records.append({
            'contig': contig,
            'start': start,
            'end': end,
            'strand': strand,
            'locus_tag': locus_tag,
            'feature_id': feature_id,
            'gene': gene,
            'product': product,
            'name': name,
        })

gff_df = pd.DataFrame(gff_records)
print(f"  Total CDS records in GFF: {len(gff_df):,}")
print(f"  Unique locus_tags: {gff_df['locus_tag'].nunique():,}")
print(f"  Records with gene name: {gff_df['gene'].notna().sum():,}")
print(f"  Records with product: {gff_df['product'].notna().sum():,}")

# Check naming patterns in locus_tag
import re as _re
ebomleib_count = gff_df['locus_tag'].str.startswith('EBOMLEIB', na=False).sum()
mgdfhlij_count = gff_df['locus_tag'].str.startswith('MGDFHLIJ', na=False).sum()
other_count = len(gff_df) - ebomleib_count - mgdfhlij_count
print(f"  Locus tags starting with EBOMLEIB: {ebomleib_count:,}")
print(f"  Locus tags starting with MGDFHLIJ: {mgdfhlij_count:,}")
print(f"  Locus tags with other prefix: {other_count:,}")

# ============================================================
# Parse cds_eggNog.tsv for enrichment
# ============================================================
print("\n[2] Parsing cds_eggNog.tsv")
egg = pd.read_csv(EGGNOG_PATH, sep='\t')
print(f"  Total rows: {len(egg):,}")
print(f"  Columns: {list(egg.columns)}")

# The 'query' column has contig IDs like LMHECDEF_00001
# Preferred_name and Description have gene/product info
# But this maps contig -> annotation, not individual genes
# We'll use it as enrichment where GFF lacks gene/product

# Check if any query matches our target contigs
target_contigs = ['LMHECDEF_04343', 'LMHECDEF_04466', 'LMHECDEF_01124', 'LMHECDEF_01105']
for tc in target_contigs:
    match = egg[egg['query'] == tc]
    if len(match) > 0:
        row = match.iloc[0]
        print(f"  {tc}: Preferred_name={row['Preferred_name']}, Description={row['Description'][:100] if pd.notna(row['Description']) else 'NA'}")
    else:
        print(f"  {tc}: NOT FOUND in cds_eggNog.tsv")

# ============================================================
# Build unified locus_gene_map
# ============================================================
print("\n[3] Building unified locus_gene_map")

# Start with GFF data
locus_map = gff_df[['contig', 'start', 'end', 'strand', 'locus_tag', 'feature_id', 'gene', 'product', 'name']].copy()
locus_map = locus_map.rename(columns={'locus_tag': 'locus_id'})

# Fill missing gene/product from eggNOG by contig match
egg_by_contig = {}
for _, row in egg.iterrows():
    q = row['query']
    if q not in egg_by_contig:
        egg_by_contig[q] = {
            'Preferred_name': row['Preferred_name'] if pd.notna(row['Preferred_name']) else '',
            'Description': row['Description'] if pd.notna(row['Description']) else '',
        }

for idx, row in locus_map.iterrows():
    contig = row['contig']
    if contig in egg_by_contig:
        ep = egg_by_contig[contig]['Preferred_name']
        ed = egg_by_contig[contig]['Description']
        if (pd.isna(row['gene']) or row['gene'] == '') and ep not in ('', '-'):
            locus_map.at[idx, 'gene'] = ep
        if (pd.isna(row['product']) or row['product'] == '') and ed not in ('', '-'):
            locus_map.at[idx, 'product'] = ed

# Save
OUTPUT_PATH = PROCESSED_DIR / "locus_gene_map.csv"
locus_map.to_csv(OUTPUT_PATH, index=False)
print(f"  Saved {len(locus_map):,} records to {OUTPUT_PATH}")

# ============================================================
# Report target genes
# ============================================================
print("\n[4] Target gene lookup results")
for target_gene in ['gyrA', 'gyrB', 'parC', 'parE']:
    matches = locus_map[locus_map['gene'] == target_gene]
    print(f"\n  {target_gene}:")
    if len(matches) > 0:
        for _, m in matches.iterrows():
            print(f"    locus_id={m['locus_id']}, contig={m['contig']}, {m['start']}-{m['end']}, "
                  f"product={m['product']}")
    else:
        # Also search by product
        prod_matches = locus_map[locus_map['product'].str.contains(target_gene, case=False, na=False)]
        if len(prod_matches) > 0:
            print(f"    Not found by gene=, but found by product:")
            for _, m in prod_matches.iterrows():
                print(f"    locus_id={m['locus_id']}, gene={m['gene']}, contig={m['contig']}, product={m['product']}")
        else:
            print(f"    NOT FOUND")

# Save the target gene info
target_genes = locus_map[locus_map['gene'].isin(['gyrA', 'gyrB', 'parC', 'parE'])]
target_genes.to_csv(PROCESSED_DIR / "target_genes_gyrA_parC.csv", index=False)
print(f"\n  Saved target gene info to data/processed/target_genes_gyrA_parC.csv")
