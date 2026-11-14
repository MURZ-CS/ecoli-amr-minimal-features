import pandas as pd
import gzip
import os

# ============================================================
# STEP 4: LINK LABELS TO GENOMES (VCF samples <-> labels)
# ============================================================

VCF_PATH = r"data\ecoli_7000_amr\dataset_analysis\data\antimicrobial_resistance_analysis\resistance_output.non_silent.vcf.gz"
MAP_PATH = r"data\ecoli_7000_amr\dataset_analysis\data\antimicrobial_resistance_analysis\SRA_to_genome_name.csv"
LABELS_PATH = r"data\processed\trimethoprim_labels.csv"
OUT_DIR = r"data\processed"
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 70)
print("STEP 4: LINK LABELS TO GENOMES")
print("=" * 70)

# --- 1. Get sample IDs from VCF ---
print("\n[1] Reading VCF sample IDs...")
with gzip.open(VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#CHROM"):
            vcf_samples = line.rstrip().split("\t")[9:]
            break
print(f"   VCF samples: {len(vcf_samples):,}")
print(f"   First 5: {vcf_samples[:5]}")
print(f"   Last 5: {vcf_samples[-5:]}")

# --- 2. Load SRA -> Genome Name mapping ---
print("\n[2] Loading SRA -> Genome Name mapping...")
map_df = pd.read_csv(MAP_PATH)
# Clean up columns (there's an Unnamed: 0 index col)
map_df = map_df[["Genome.Name", "SRA.Accession"]].copy()
map_df.columns = ["genome_name", "sra_accession"]
map_df["sra_accession"] = map_df["sra_accession"].astype(str).str.strip()
map_df["genome_name"] = map_df["genome_name"].astype(str).str.strip()

print(f"   Mapping rows: {len(map_df):,}")
print(f"   Unique SRA: {map_df['sra_accession'].nunique():,}")
print(f"   Unique genome names: {map_df['genome_name'].nunique():,}")

# Check for duplicate SRA in mapping
sra_dupes = map_df["sra_accession"].duplicated().sum()
print(f"   Duplicate SRA accessions in mapping: {sra_dupes}")

# Check for duplicate genome names mapping to multiple SRA
geno_multi = map_df.groupby("genome_name")["sra_accession"].nunique()
multi_sra = (geno_multi > 1).sum()
print(f"   Genome names mapped to >1 SRA: {multi_sra}")

# --- 3. Load trimethoprim labels ---
print("\n[3] Loading trimethoprim labels...")
labels = pd.read_csv(LABELS_PATH)
labels.columns = ["genome_name", "phenotype"]
labels["genome_name"] = labels["genome_name"].astype(str).str.strip()
print(f"   Labeled strains: {len(labels):,}")
print(f"   Phenotype distribution: {labels['phenotype'].value_counts().to_dict()}")

# --- 4. Map VCF samples to genome names ---
print("\n[4] Mapping VCF samples to genome names...")
sra_to_geno = dict(zip(map_df["sra_accession"], map_df["genome_name"]))

vcf_to_geno = []
unmapped_sra = []
for sra in vcf_samples:
    g = sra_to_geno.get(sra)
    if g is None:
        unmapped_sra.append(sra)
    vcf_to_geno.append(g)

print(f"   VCF samples mapped to a genome name: {len(vcf_samples) - len(unmapped_sra):,}")
print(f"   VCF samples NOT found in mapping: {len(unmapped_sra):,}")
if len(unmapped_sra) > 0:
    print(f"   Examples of unmapped: {unmapped_sra[:5]}")

# --- 5. Intersect with trimethoprim labels ---
print("\n[5] Intersecting VCF samples with trimethoprim labels...")
label_set = set(labels["genome_name"])

# VCF samples that have a genome name AND that genome name is in our labels
matched = []
lost_no_vcf = []   # in labels but no VCF data
lost_no_label = [] # in VCF but no trimethoprim label

for sra, g in zip(vcf_samples, vcf_to_geno):
    if g is None:
        continue
    if g in label_set:
        matched.append((sra, g))
    else:
        lost_no_label.append((sra, g))

# Strains in labels but not in VCF at all
vcf_geno_set = set(g for g in vcf_to_geno if g is not None)
for _, row in labels.iterrows():
    if row["genome_name"] not in vcf_geno_set:
        lost_no_vcf.append(row["genome_name"])

print(f"   Strains with BOTH VCF variants + trimethoprim label: {len(matched):,}")
print(f"   Strains in VCF but NO trimethoprim label: {len(lost_no_label):,}")
print(f"   Strains with trimethoprim label but NO VCF data: {len(lost_no_vcf):,}")

# --- 6. Build final linked dataframe ---
linked = pd.DataFrame(matched, columns=["sra_accession", "genome_name"])
linked = linked.merge(labels, on="genome_name", how="left")
print(f"\n[6] Final linked dataset: {len(linked):,} rows")
print(f"   Phenotype distribution in linked set:")
print(linked["phenotype"].value_counts().to_string())

# Save
linked_out = os.path.join(OUT_DIR, "trimethoprim_linked.csv")
linked.to_csv(linked_out, index=False)
print(f"\n   Saved to: {linked_out}")

# Summary
print("\n" + "=" * 70)
print("STEP 4 SUMMARY")
print("=" * 70)
print(f"VCF samples:           {len(vcf_samples):,}")
print(f"Mapped to genome name: {len(vcf_samples) - len(unmapped_sra):,}")
print(f"Unmapped SRA:          {len(unmapped_sra):,}")
print(f"Trimethoprim labels:   {len(labels):,}")
print(f"Linked (both):         {len(linked):,}")
print(f"  - Resistant:  {(linked['phenotype']=='Resistant').sum():,}")
print(f"  - Susceptible: {(linked['phenotype']=='Susceptible').sum():,}")
print(f"Lost - label but no VCF: {len(lost_no_vcf):,}")
print(f"Lost - VCF but no label: {len(lost_no_label):,}")
print("\nDone.")
