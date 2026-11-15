"""
Phase B: Genome Linking and Antibiotic Selection
================================================
Goal: Link cleaned labels to VCF sample IDs via SRA_to_genome_name.csv,
then select ONE antibiotic for modeling based on:
  - At least ~1,000 linked strains (minimum 800)
  - Minority class >= 15% and >= 150 strains
  - Mechanism plausibly SNP-driven

STOP POINT: Print antibiotic table and gyrA/parC check, wait for confirmation.
"""

import pandas as pd
import numpy as np
import gzip
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# DATA_ROOT - single source of truth for relative paths
# ============================================================
DATA_ROOT = Path("data/ecoli_7000_amr")
PROCESSED_DIR = Path("data/processed")
IMAGES_DIR = Path("images")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

# ============================================================
# Step B1: Load cleaned labels and mapping file
# ============================================================
print("=" * 70)
print("PHASE B: GENOME LINKING AND ANTIBIOTIC SELECTION")
print("=" * 70)

LABELS_PATH = PROCESSED_DIR / "amr_labels_clean.csv"
MAPPING_PATH = DATA_ROOT / "dataset_analysis" / "data" / "antimicrobial_resistance_analysis" / "SRA_to_genome_name.csv"
BIG_VCF_PATH = DATA_ROOT / "dataset_generation" / "results" / "vcf" / "output.non_silent.vcf.gz"

print("\n[B1] Loading cleaned labels and SRA mapping")
labels = pd.read_csv(LABELS_PATH)
print(f"  Labels shape: {labels.shape}")
print(f"  Unique strains: {labels['Genome Name'].nunique():,}")
print(f"  Unique antibiotics: {labels['Antibiotic'].nunique():,}")

mapping = pd.read_csv(MAPPING_PATH)
mapping.columns = ["index", "Genome.Name", "SRA.Accession"]
mapping = mapping[["Genome.Name", "SRA.Accession"]].copy()
mapping["Genome.Name"] = mapping["Genome.Name"].astype(str).str.strip()
mapping["SRA.Accession"] = mapping["SRA.Accession"].astype(str).str.strip()

print(f"  Mapping rows: {len(mapping):,}")
print(f"  Unique SRA accessions: {mapping['SRA.Accession'].nunique():,}")
print(f"  Unique genome names: {mapping['Genome.Name'].nunique():,}")

# Check 1:1 mapping
sra_dupes = mapping["SRA.Accession"].duplicated().sum()
name_dupes = mapping["Genome.Name"].duplicated().sum()
print(f"  Duplicate SRA accessions: {sra_dupes}")
print(f"  Duplicate genome names in mapping: {name_dupes}")

# ============================================================
# Step B2: Read big VCF header - get sample IDs
# ============================================================
print("\n[B2] Reading big VCF header for sample IDs")
vcf_samples = []
with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#CHROM"):
            cols = line.rstrip().split("\t")
            vcf_samples = cols[9:]  # sample columns start at index 9
            break
        if line.startswith("#"):
            continue

print(f"  VCF samples: {len(vcf_samples):,}")
print(f"  First 5: {vcf_samples[:5]}")
print(f"  Last 5: {vcf_samples[-5:]}")

# ============================================================
# Step B3: Map VCF samples to genome names
# ============================================================
print("\n[B3] Mapping VCF samples to genome names")

sra_to_name = dict(zip(mapping["SRA.Accession"], mapping["Genome.Name"]))

vcf_sample_to_name = []
unmapped_sra = []
for sra in vcf_samples:
    name = sra_to_name.get(sra)
    if name is None:
        unmapped_sra.append(sra)
    vcf_sample_to_name.append(name)

print(f"  VCF samples mapped to genome name: {len(vcf_samples) - len(unmapped_sra):,}")
print(f"  VCF samples NOT in mapping: {len(unmapped_sra):,}")
if len(unmapped_sra) > 0:
    print(f"  Examples of unmapped: {unmapped_sra[:5]}")

# Check if unmapped SRA IDs have labels
unmapped_with_labels = labels[labels["Genome Name"].isin(unmapped_sra)]
print(f"  Unmapped SRA IDs that appear in labels (as Genome Name): {len(unmapped_with_labels):,}")
# Note: unmapped SRA IDs are SRA accessions, not genome names, so they won't match Genome Name directly.
# We need to check if any mapped genome name from unmapped SRA is in labels.
# Actually, unmapped_sra are SRA accessions not in the mapping file.
# The genome names associated with those SRA accessions are unknown (not in mapping).
# So we can't check if they have labels.

# ============================================================
# Step B4: For every antibiotic, compute linked strain stats
# ============================================================
print("\n[B4] Computing linked strain stats per antibiotic")

# Genome names present in VCF (mapped)
vcf_genome_names = set(n for n in vcf_sample_to_name if n is not None)
print(f"  Unique genome names in VCF: {len(vcf_genome_names):,}")

antibiotic_stats = []
for ab in sorted(labels["Antibiotic"].unique()):
    ab_labels = labels[labels["Antibiotic"] == ab]
    total_labeled = len(ab_labels)
    
    # Linked = strain is in VCF
    ab_labels["linked"] = ab_labels["Genome Name"].isin(vcf_genome_names)
    linked = ab_labels[ab_labels["linked"]]
    
    n_linked = len(linked)
    n_resistant = int((linked["Resistant Phenotype"] == "Resistant").sum())
    n_susceptible = int((linked["Resistant Phenotype"] == "Susceptible").sum())
    resistant_rate = n_resistant / n_linked if n_linked > 0 else 0
    minority_count = min(n_resistant, n_susceptible)
    minority_pct = minority_count / n_linked if n_linked > 0 else 0
    
    antibiotic_stats.append({
        "Antibiotic": ab,
        "total_labeled": total_labeled,
        "linked_strains": n_linked,
        "resistant": n_resistant,
        "susceptible": n_susceptible,
        "resistant_rate": resistant_rate,
        "minority_count": minority_count,
        "minority_pct": minority_pct,
    })

ab_stats_df = pd.DataFrame(antibiotic_stats)
ab_stats_df = ab_stats_df.sort_values("linked_strains", ascending=False)

print("\n  Antibiotic stats (top 20 by linked strains):")
print(ab_stats_df.head(20).to_string(index=False))

# Save full table
ab_stats_df.to_csv(PROCESSED_DIR / "antibiotic_selection_stats.csv", index=False)
print(f"\n  Saved to data/processed/antibiotic_selection_stats.csv")

# ============================================================
# Step B5: Antibiotic selection
# ============================================================
print("\n[B5] Antibiotic selection")

# Criteria:
#   - linked_strains >= 800 (minimum), target ~1,000+
#   - minority_pct >= 0.15 AND minority_count >= 150
#   - Mechanism plausibly SNP-driven

candidates = ab_stats_df[
    (ab_stats_df["linked_strains"] >= 800) &
    (ab_stats_df["minority_pct"] >= 0.15) &
    (ab_stats_df["minority_count"] >= 150)
].copy()

print(f"\n  Antibiotics meeting all criteria ({len(candidates)}):")
for _, row in candidates.iterrows():
    print(f"    {row['Antibiotic']}: {row['linked_strains']} linked, "
          f"{row['resistant_rate']*100:.1f}% resistant, "
          f"minority={row['minority_count']} ({row['minority_pct']*100:.1f}%)")

# Check trimethoprim specifically
tm = ab_stats_df[ab_stats_df["Antibiotic"] == "trimethoprim"]
if len(tm) > 0:
    tm = tm.iloc[0]
    print(f"\n  TRIMETHOPRIM (REJECTED candidate):")
    print(f"    Linked strains: {tm['linked_strains']}")
    print(f"    Resistant rate: {tm['resistant_rate']*100:.1f}%")
    print(f"    Minority: {tm['minority_count']} ({tm['minority_pct']*100:.1f}%)")
    print(f"    REASONS FOR REJECTION:")
    print(f"      1. Only {tm['linked_strains']} of {tm['total_labeled']} labeled strains have genome data")
    print(f"      2. Trimethoprim resistance is mostly caused by acquired dfr genes, not SNPs")
    print(f"      3. Previous EDA showed weak/confounded signal (dfr variants not associated, tet gene was top hit)")
    print(f"      4. Susceptible strains carried MORE variants than resistant (counter-intuitive)")

# Select primary and backup
if len(candidates) >= 2:
    primary = candidates.iloc[0]["Antibiotic"]
    backup = candidates.iloc[1]["Antibiotic"]
elif len(candidates) == 1:
    primary = candidates.iloc[0]["Antibiotic"]
    backup = None
else:
    primary = None
    backup = None

print(f"\n  PRIMARY SELECTION: {primary}")
print(f"  BACKUP SELECTION: {backup}")

# ============================================================
# Step B6: Plot linked strains vs resistant rate
# ============================================================
print("\n[B6] Creating antibiotic selection plot")

fig, ax = plt.subplots(1, 1, figsize=(10, 6))
scatter = ax.scatter(
    ab_stats_df["linked_strains"],
    ab_stats_df["resistant_rate"] * 100,
    s=50,
    alpha=0.6,
    c=ab_stats_df["minority_count"],
    cmap="viridis",
)
ax.set_xlabel("Linked Strains (label + genome)")
ax.set_ylabel("Resistant Rate (%)")
ax.set_title("Antibiotic Selection: Linked Strains vs Resistant Rate")
ax.grid(True, alpha=0.3)
plt.colorbar(scatter, label="Minority Class Count")

# Highlight primary
if primary is not None:
    p_row = ab_stats_df[ab_stats_df["Antibiotic"] == primary].iloc[0]
    ax.scatter(p_row["linked_strains"], p_row["resistant_rate"] * 100,
               s=200, c="red", marker="*", edgecolor="black", zorder=10,
               label=f"Primary: {primary}")
    ax.legend()

plt.tight_layout()
plt.savefig(IMAGES_DIR / "antibiotic_selection_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved to images/antibiotic_selection_scatter.png")

# ============================================================
# Step B7: Check gyrA and parC variants in big VCF
# ============================================================
print("\n[B7] Checking gyrA and parC variants in big VCF")

# Read first 50,000 variant lines to check for gyrA/parC
# Also check the ANN field format
gyra_variants = []
parc_variants = []
ann_examples = []
variant_count = 0

with gzip.open(BIG_VCF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        variant_count += 1
        parts = line.rstrip().split("\t")
        info = parts[7] if len(parts) > 7 else ""
        
        # Parse ANN field
        ann_match = re.search(r"ANN=([^;]+)", info)
        if ann_match:
            ann_str = ann_match.group(1)
            if len(ann_examples) < 3:
                ann_examples.append(ann_str)
            # Check for gyrA or parC in annotation
            if "gyrA" in ann_str or "parC" in ann_str:
                ann_fields = ann_str.split("|")
                if len(ann_fields) > 3:
                    gene = ann_fields[3]
                    effect = ann_fields[1] if len(ann_fields) > 1 else ""
                    protein_change = ann_fields[10] if len(ann_fields) > 10 else ""
                    if "gyrA" in gene:
                        gyra_variants.append({
                            "chrom": parts[0],
                            "pos": parts[1],
                            "ref": parts[3],
                            "alt": parts[4],
                            "gene": gene,
                            "effect": effect,
                            "protein_change": protein_change,
                        })
                    elif "parC" in gene:
                        parc_variants.append({
                            "chrom": parts[0],
                            "pos": parts[1],
                            "ref": parts[3],
                            "alt": parts[4],
                            "gene": gene,
                            "effect": effect,
                            "protein_change": protein_change,
                        })
        
        if variant_count >= 50000:
            break

print(f"  Scanned {variant_count} variant lines from big VCF")
print(f"  gyrA variants found: {len(gyra_variants)}")
for v in gyra_variants[:10]:
    print(f"    {v['chrom']}:{v['pos']} {v['ref']}>{v['alt']} | {v['gene']} | {v['effect']} | {v['protein_change']}")
print(f"  parC variants found: {len(parc_variants)}")
for v in parc_variants[:10]:
    print(f"    {v['chrom']}:{v['pos']} {v['ref']}>{v['alt']} | {v['gene']} | {v['effect']} | {v['protein_change']}")

# Show ANN field examples
print(f"\n  ANN field examples (first 3):")
for ex in ann_examples:
    print(f"    {ex[:200]}")

# Selection summary
print("\n" + "=" * 70)
print("PHASE B SUMMARY - STOP POINT")
print("=" * 70)
print(f"  Primary antibiotic: {primary}")
print(f"  Backup antibiotic: {backup}")
print(f"  gyrA variants in VCF: {len(gyra_variants)}")
print(f"  parC variants in VCF: {len(parc_variants)}")
print()
print(">>> WAITING FOR CONFIRMATION BEFORE CONTINUING TO PHASE C <<<")

# Save primary/backup selection for next phase
selection = {
    "primary": primary,
    "backup": backup,
    "gyra_variants": len(gyra_variants),
    "parc_variants": len(parc_variants),
}
import json
with open(PROCESSED_DIR / "antibiotic_selection.json", "w") as f:
    json.dump(selection, f, indent=2)
print(f"  Saved selection to data/processed/antibiotic_selection.json")