import gzip
import pandas as pd
import numpy as np
import os
import re

# ============================================================
# STEP 5: BUILD THE FEATURE MATRIX FROM VCF
# ============================================================

VCF_PATH = r"data\ecoli_7000_amr\dataset_analysis\data\antimicrobial_resistance_analysis\resistance_output.non_silent.vcf.gz"
LINKED_PATH = r"data\processed\trimethoprim_linked.csv"
OUT_DIR = r"data\processed"
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 70)
print("STEP 5: BUILD THE FEATURE MATRIX FROM VCF")
print("=" * 70)

# --- 1. Load linked strains (the ones we keep) ---
print("\n[1] Loading linked strains...")
linked = pd.read_csv(LINKED_PATH)
linked_ids = set(linked["genome_name"].astype(str).str.strip())
print(f"   Linked strains to keep: {len(linked_ids):,}")

# --- 2. Parse VCF header to get sample order ---
print("\n[2] Reading VCF header (sample order)...")
vcf_samples = []
n_variants = 0
with gzip.open(VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#CHROM"):
            cols = line.rstrip().split("\t")
            vcf_samples = cols[9:]  # sample IDs after the 9 fixed columns
            break
print(f"   VCF samples: {len(vcf_samples):,}")

# Map genome_name -> column index in VCF
# Need SRA->genome mapping again
MAP_PATH = r"data\ecoli_7000_amr\dataset_analysis\data\antimicrobial_resistance_analysis\SRA_to_genome_name.csv"
map_df = pd.read_csv(MAP_PATH)[["Genome.Name", "SRA.Accession"]].copy()
map_df.columns = ["genome_name", "sra_accession"]
map_df["sra_accession"] = map_df["sra_accession"].astype(str).str.strip()
map_df["genome_name"] = map_df["genome_name"].astype(str).str.strip()
sra_to_geno = dict(zip(map_df["sra_accession"], map_df["genome_name"]))

# For each VCF sample column, get its genome name (or None)
vcf_col_to_geno = []
for sra in vcf_samples:
    vcf_col_to_geno.append(sra_to_geno.get(sra))

# Which VCF columns correspond to our linked strains?
keep_col_indices = []
keep_col_geno = []
for i, g in enumerate(vcf_col_to_geno):
    if g is not None and g in linked_ids:
        keep_col_indices.append(i)
        keep_col_geno.append(g)

print(f"   VCF columns matching linked strains: {len(keep_col_indices):,}")
print(f"   (should equal {len(linked_ids):,})")

# --- 3. Parse variants ---
print("\n[3] Parsing variants (CHROM:POS as feature names)...")
variant_ids = []       # e.g. "LMHECDEF_03475:10"
variant_rows = []      # list of lists: GT per kept sample (in keep_col_indices order)

def gt_to_binary(gt_str):
    """Convert GT string like '0/0','0/1','1/1','./.' to 0/1/NaN."""
    if gt_str is None:
        return np.nan
    gt_part = gt_str.split(":")[0]  # drop :PL suffix
    if gt_part == "." or gt_part == "./." or gt_part == "":
        return np.nan
    # split alleles
    alleles = re.split(r"[/|]", gt_part)
    alleles = [a for a in alleles if a != "."]
    if len(alleles) == 0:
        return np.nan
    # any allele != '0' means alt present -> 1
    try:
        vals = [int(a) for a in alleles]
    except ValueError:
        return np.nan
    return 1 if any(v != 0 for v in vals) else 0

with gzip.open(VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        parts = line.rstrip().split("\t")
        chrom = parts[0]
        pos = parts[1]
        variant_id = f"{chrom}:{pos}"
        gts = parts[9:]  # one GT:PL per sample
        # extract only kept columns
        kept_gts = [gt_to_binary(gts[i]) for i in keep_col_indices]
        variant_ids.append(variant_id)
        variant_rows.append(kept_gts)
        n_variants += 1

print(f"   Total variants parsed: {n_variants:,}")

# --- 4. Build DataFrame: rows = strains, columns = variants ---
print("\n[4] Building strain x variant matrix...")
# variant_rows is n_variants x n_strains; transpose
X = np.array(variant_rows, dtype=float).T  # shape: n_strains x n_variants
feature_df = pd.DataFrame(X, columns=variant_ids, index=keep_col_geno)

print(f"   Feature matrix shape: {feature_df.shape} (strains x variants)")

# --- 5. Merge with labels ---
print("\n[5] Merging with trimethoprim labels...")
labels_indexed = linked.set_index("genome_name")["phenotype"]
feature_df = feature_df.join(labels_indexed, how="inner")
feature_df = feature_df.rename(columns={"phenotype": "resistant"})

# Encode target: Resistant=1, Susceptible=0
feature_df["resistant"] = (feature_df["resistant"] == "Resistant").astype(int)

print(f"   Final matrix shape: {feature_df.shape}")
print(f"   Target distribution: {feature_df['resistant'].value_counts().to_dict()}")

# --- 6. Missing value report ---
print("\n[6] Missing value report (genotype calls)...")
n_missing = feature_df.iloc[:, :-1].isna().sum().sum()
total_cells = feature_df.iloc[:, :-1].size
print(f"   Total genotype cells: {total_cells:,}")
print(f"   Missing calls: {n_missing:,} ({n_missing/total_cells*100:.2f}%)")
missing_per_variant = feature_df.iloc[:, :-1].isna().sum()
print(f"   Variants with >50% missing: {(missing_per_variant > len(feature_df)*0.5).sum()}")
print(f"   Strains with >20% missing: {(feature_df.iloc[:, :-1].isna().sum(axis=1) > feature_df.shape[1]*0.2).sum()}")

# Save
out_path = os.path.join(OUT_DIR, "trimethoprim_feature_matrix.csv")
feature_df.to_csv(out_path)
print(f"\n   Saved to: {out_path}")

print("\nDone.")
