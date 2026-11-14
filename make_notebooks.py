import nbformat as nbf
import os

NB_DIR = r"notebooks"
os.makedirs(NB_DIR, exist_ok=True)

def new_md(text):
    return nbf.v4.new_markdown_cell(text)

def new_code(code):
    return nbf.v4.new_code_cell(code)

# ============================================================
# NOTEBOOK 1: 01_cleaning.ipynb
# ============================================================
nb1 = nbf.v4.new_notebook()
nb1.cells = [
    new_md("# 01 — Clean AMR Labels\n\n**Goal:** Load the raw antibiotic-resistance label file, standardize text, remove duplicates and conflicting labels, keep only Resistant vs Susceptible, and save a cleaned label table.\n\n**Data source:** `data/ecoli_7000_amr/dataset_analysis/data/dataset_analysis/BVBRC_genome_amr_May31.csv` (30 MB, from Arcadia Science Zenodo DOI 10.5281/zenodo.12692732)."),
    new_md("## 1. Load and inspect the raw labels file"),
    new_code(r"""import pandas as pd
import os

RAW = r"data\ecoli_7000_amr\dataset_analysis\data\dataset_analysis\BVBRC_genome_amr_May31.csv"
df = pd.read_csv(RAW, low_memory=False)

print("Shape:", df.shape)
print("\nColumns:")
for i, c in enumerate(df.columns):
    print(f"  {i:2d}. {c}")
print("\nKey columns sample:")
print(df[["Genome Name", "Antibiotic", "Resistant Phenotype"]].head(10).to_string())
print("\nResistant Phenotype value counts:")
print(df["Resistant Phenotype"].value_counts(dropna=False).to_string())
print("\nUnique strains:", df["Genome Name"].nunique())
print("Unique antibiotics:", df["Antibiotic"].nunique())"""),
    new_md("## 2. Standardize text and keep key columns\n\n- Antibiotic names: strip whitespace and lower-case (fixes `cefotaxime/clavulanic acid\\xa0` variant)\n- Genome Name: strip whitespace\n- Keep only `Genome Name`, `Antibiotic`, `Resistant Phenotype`"),
    new_code(r"""key = ["Genome Name", "Antibiotic", "Resistant Phenotype"]
dfk = df[key].copy()
dfk["Antibiotic"] = (
    dfk["Antibiotic"].astype(str).str.strip()
    .str.replace(r"\s+", " ", regex=True).str.lower()
)
dfk["Genome Name"] = dfk["Genome Name"].astype(str).str.strip()
print("After standardization:")
print("  Unique antibiotics:", dfk["Antibiotic"].nunique(), "(was 92)")
print("  Rows:", len(dfk))"""),
    new_md("## 3. Remove exact duplicate rows\n\nDrop rows where (strain, antibiotic, phenotype) are identical — the same measurement recorded multiple times."),
    new_code(r"""before = len(dfk)
dfk = dfk.drop_duplicates(subset=key, keep="first")
print(f"Removed {before - len(dfk):,} exact duplicates. Rows remaining: {len(dfk):,}")"""),
    new_md("## 4. Keep only Resistant vs Susceptible\n\nCleaning decisions (documented):\n- `resistant` → Resistant\n- `nonsusceptible` → Resistant (means \"not susceptible\"; only 6 rows)\n- `susceptible` → Susceptible\n- `susceptible-dose dependent` → Susceptible (only 4 rows)\n- `intermediate` → **DROPPED** (neither clearly resistant nor susceptible; 2,013 rows)\n- missing / NaN → **DROPPED** (no label; ~94k rows)"),
    new_code(r"""phen_map = {
    "resistant": "Resistant",
    "nonsusceptible": "Resistant",
    "susceptible": "Susceptible",
    "susceptible-dose dependent": "Susceptible",
}
dfk["Resistant Phenotype"] = (
    dfk["Resistant Phenotype"].astype(str).str.lower().str.strip().map(phen_map)
)
before = len(dfk)
dfk = dfk[dfk["Resistant Phenotype"].notna()].copy()
print(f"Dropped {before - len(dfk):,} rows (intermediate + missing). Kept: {len(dfk):,}")
print(dfk["Resistant Phenotype"].value_counts().to_string())"""),
    new_md("## 5. Resolve conflicting labels\n\nFor the same strain + antibiotic with different phenotypes, use **majority vote**. If tied (1 Resistant vs 1 Susceptible), drop the combination."),
    new_code(r"""import numpy as np
grp = dfk.groupby(["Genome Name", "Antibiotic"])["Resistant Phenotype"].agg(
    n_resistant=lambda s: int((s == "Resistant").sum()),
    n_susceptible=lambda s: int((s == "Susceptible").sum()),
    n_rows="size",
).reset_index()
grp["label"] = np.where(
    grp["n_resistant"] > grp["n_susceptible"], "Resistant",
    np.where(grp["n_susceptible"] > grp["n_resistant"], "Susceptible", None)
)
n_conflict = int(((grp["n_resistant"] > 0) & (grp["n_susceptible"] > 0)).sum())
print(f"Conflicting strain+antibiotic combos: {n_conflict:,}")
dfk = grp[["Genome Name", "Antibiotic", "label"]].rename(columns={"label": "Resistant Phenotype"})
dfk = dfk[dfk["Resistant Phenotype"].notna()].reset_index(drop=True)
print(f"Rows after conflict resolution: {len(dfk):,}")"""),
    new_md("## 6. Save cleaned labels\n\nSaved to `data/processed/amr_labels_clean.csv`"),
    new_code(r"""os.makedirs("data/processed", exist_ok=True)
out = "data/processed/amr_labels_clean.csv"
dfk.to_csv(out, index=False)
print("Saved:", out)
print("Final shape:", dfk.shape)
print("Unique strains:", dfk["Genome Name"].nunique())
print("Unique antibiotics:", dfk["Antibiotic"].nunique())
print(dfk["Resistant Phenotype"].value_counts().to_string())"""),
    new_md("## Summary\n\n- Raw: 195,795 rows × 12,747 strains × 92 antibiotics\n- Cleaned: 88,260 rows × 8,803 strains × 77 antibiotics\n- Phenotype split: 67,871 Susceptible (76.9%) / 20,389 Resistant (23.1%)")
]

# ============================================================
# NOTEBOOK 2: 02_eda.ipynb
# ============================================================
nb2 = nbf.v4.new_notebook()
nb2.cells = [
    new_md("# 02 — Choose Antibiotic + EDA\n\n**Goal:** Count labeled strains per antibiotic, pick one target with a balanced Resistant/Susceptible split, and visualize class balance.\n\n**Primary choice:** trimethoprim (most balanced among antibiotics with 1,000+ strains). **Backup:** trimethoprim/sulfamethoxazole."),
    new_md("## 1. Load cleaned labels and count per antibiotic"),
    new_code(r"""import pandas as pd
import matplotlib.pyplot as plt
import os

LABELS = "data/processed/amr_labels_clean.csv"
df = pd.read_csv(LABELS)

stats = (
    df.groupby(["Antibiotic", "Resistant Phenotype"])
    .size()
    .unstack(fill_value=0)
)
stats["total"] = stats.sum(axis=1)
stats["resistant_rate"] = stats.get("Resistant", 0) / stats["total"]
stats = stats.sort_values("total", ascending=False)

print("Top 20 antibiotics by labeled strain count:")
print(stats.head(20).to_string())
print(f"\nTotal antibiotics: {len(stats)}")"""),
    new_md("## 2. Pick the target antibiotic\n\nCriteria: many labeled strains AND a reasonably balanced Resistant/Susceptible split.\n\n- **trimethoprim**: 1,204 strains, 43.9% resistant ← PRIMARY\n- trimethoprim/sulfamethoxazole: 4,090 strains, 33.7% resistant ← BACKUP"),
    new_code(r"""PRIMARY = "trimethoprim"
BACKUP = "trimethoprim/sulfamethoxazole"
print(f"PRIMARY: {PRIMARY}")
print(stats.loc[PRIMARY].to_string())
print(f"\nBACKUP: {BACKUP}")
print(stats.loc[BACKUP].to_string())"""),
    new_md("## 3. Plot class balance for the primary antibiotic"),
    new_code(r"""IMG = "images"
os.makedirs(IMG, exist_ok=True)

sub = df[df["Antibiotic"] == PRIMARY]
counts = sub["Resistant Phenotype"].value_counts()

fig, ax = plt.subplots(1, 1, figsize=(6, 5))
colors = ["#7A77AB", "#F7B846"]
bars = ax.bar(["Susceptible (0)", "Resistant (1)"], [counts.get("Susceptible", 0), counts.get("Resistant", 0)], color=colors, edgecolor="black")
ax.set_ylabel("Number of strains")
ax.set_title(f"{PRIMARY} — Class Balance (n={len(sub)})")
for b, v in zip(bars, [counts.get("Susceptible", 0), counts.get("Resistant", 0)]):
    ax.text(b.get_x() + b.get_width()/2, v + 15, str(v), ha="center", fontweight="bold")
ax.set_ylim(0, max(counts.get("Susceptible", 0), counts.get("Resistant", 0)) * 1.15)
plt.tight_layout()
plt.savefig(os.path.join(IMG, "trimethoprim_class_balance.png"), dpi=150)
plt.show()

print(f"{PRIMARY}: {counts.get('Susceptible', 0)} Susceptible / {counts.get('Resistant', 0)} Resistant "
      f"({counts.get('Resistant', 0)/len(sub)*100:.1f}% resistant)")"""),
    new_md("## 4. Save primary-antibiotic label subset"),
    new_code(r"""sub_out = sub[["Genome Name", "Resistant Phenotype"]].copy()
sub_out.to_csv("data/processed/trimethoprim_labels.csv", index=False)
print("Saved data/processed/trimethoprim_labels.csv:", len(sub_out), "strains")"""),
    new_md("## Justification\n\nTrimethoprim was chosen because it has the most balanced resistant/susceptible split (43.9% resistant) among antibiotics with over 1,000 labeled strains. A balanced target makes the first classification model easier to train without heavy class-weighting. Highly imbalanced antibiotics (e.g. meropenem at 1.6% resistant) would be poor choices for a first model.")
]

# ============================================================
# NOTEBOOK 3: 03_preprocessing.ipynb
# ============================================================
nb3 = nbf.v4.new_notebook()
nb3.cells = [
    new_md("# 03 — Build + Clean Feature Matrix\n\n**Goal:** Link trimethoprim labels to VCF variant data, build a strain × variant binary matrix, clean constant/near-constant variants, and save the model-ready dataset.\n\n**No scaling applied** — all features are binary 0/1 on a common scale."),
    new_md("## 1. Load labels + SRA→genome mapping + VCF sample IDs"),
    new_code(r"""import pandas as pd
import gzip
import os
import numpy as np
import re

LABELS = "data/processed/trimethoprim_labels.csv"
MAP = r"data\ecoli_7000_amr\dataset_analysis\data\antimicrobial_resistance_analysis\SRA_to_genome_name.csv"
VCF = r"data\ecoli_7000_amr\dataset_analysis\data\antimicrobial_resistance_analysis\resistance_output.non_silent.vcf.gz"

labels = pd.read_csv(LABELS)
labels.columns = ["genome_name", "phenotype"]
labels["genome_name"] = labels["genome_name"].astype(str).str.strip()
label_set = set(labels["genome_name"])
print("Trimethoprim labels:", len(labels))
print(labels["phenotype"].value_counts().to_string())

mapping = pd.read_csv(MAP)[["Genome.Name", "SRA.Accession"]].copy()
mapping.columns = ["genome_name", "sra_accession"]
mapping["genome_name"] = mapping["genome_name"].astype(str).str.strip()
mapping["sra_accession"] = mapping["sra_accession"].astype(str).str.strip()
sra_to_geno = dict(zip(mapping["sra_accession"], mapping["genome_name"]))

with gzip.open(VCF, "rt") as f:
    for line in f:
        if line.startswith("#CHROM"):
            vcf_samples = line.rstrip().split("\t")[9:]
            break
print("VCF samples:", len(vcf_samples))"""),
    new_md("## 2. Link VCF samples to trimethoprim labels"),
    new_code(r"""linked = []
for sra in vcf_samples:
    g = sra_to_geno.get(sra)
    if g is not None and g in label_set:
        linked.append((sra, g))

linked_df = pd.DataFrame(linked, columns=["sra_accession", "genome_name"])
linked_df = linked_df.merge(labels, on="genome_name", how="left")
linked_df["resistant"] = (linked_df["phenotype"] == "Resistant").astype(int)
print("Linked strains (VCF + label):", len(linked_df))
print(linked_df["resistant"].value_counts().to_string())"""),
    new_md("## 3. Parse VCF into strain × variant binary matrix\n\nOnly variants in known resistance genes (144 variants). GT = `0/0`→0, `0/1`/`1/1`→1, `./.`→NaN."),
    new_code(r"""# Map VCF column index -> genome name (only for linked strains)
vcf_col_to_geno = [sra_to_geno.get(s) for s in vcf_samples]
keep_idx = [i for i, g in enumerate(vcf_col_to_geno) if g is not None and g in label_set]
keep_geno = [vcf_col_to_geno[i] for i in keep_idx]
print("VCF columns for linked strains:", len(keep_idx))

def gt_to_binary(gt_str):
    if gt_str is None:
        return np.nan
    gt_part = gt_str.split(":")[0]
    if gt_part in (".", "./.", ""):
        return np.nan
    alleles = [a for a in re.split(r"[/|]", gt_part) if a != "."]
    if len(alleles) == 0:
        return np.nan
    try:
        vals = [int(a) for a in alleles]
    except ValueError:
        return np.nan
    return 1 if any(v != 0 for v in vals) else 0

variant_ids = []
variant_rows = []
with gzip.open(VCF, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        parts = line.rstrip().split("\t")
        vid = f"{parts[0]}:{parts[1]}"
        gts = parts[9:]
        kept = [gt_to_binary(gts[i]) for i in keep_idx]
        variant_ids.append(vid)
        variant_rows.append(kept)

X = np.array(variant_rows, dtype=float).T
feat = pd.DataFrame(X, columns=variant_ids, index=keep_geno)
print("Feature matrix shape:", feat.shape)"""),
    new_md("## 4. Merge with labels and handle missing data\n\nMissing (`./.`) genotype calls are treated as **0 (reference allele)**. Justification: the VCF stores only variant sites; an uncalled genotype at a known resistance-variant position means the strain did not carry the alt allele. Dropping all >50%-missing variants would remove all 144 variants."),
    new_code(r"""feat = feat.join(labels.set_index("genome_name")["phenotype"], how="inner")
feat = feat.rename(columns={"phenotype": "phenotype"})
feat["resistant"] = (feat["phenotype"] == "Resistant").astype(int)
feat = feat.drop(columns=["phenotype"])
feature_cols = [c for c in feat.columns if c != "resistant"]

print("Missing before fillna:", int(feat[feature_cols].isna().sum().sum()))
feat[feature_cols] = feat[feature_cols].fillna(0)
print("Missing after fillna:", int(feat[feature_cols].isna().sum().sum()))
print("Shape:", feat.shape)"""),
    new_md("## 5. Remove constant / near-constant variants"),
    new_code(r"""# Remove variants with <=1 unique value (constant)
const_mask = feat[feature_cols].nunique() <= 1
const_cols = feat[feature_cols].columns[const_mask].tolist()
print("Constant variants:", len(const_cols))

# Remove near-constant (<1% strains carry alt allele)
freq = feat[feature_cols].mean()
rare_cols = freq[freq < 0.01].index.tolist()
print("Near-constant (<1% freq):", len(rare_cols))

to_remove = set(const_cols) | set(rare_cols)
feat = feat.drop(columns=list(to_remove))
feature_cols = [c for c in feat.columns if c != "resistant"]
print(f"Remaining variants: {len(feature_cols)} (removed {len(to_remove)})")"""),
    new_md("## 6. Scaling decision\n\n**No scaling.** All features are binary 0/1 on a common 0–1 scale. Logistic Regression (L1), Random Forest, and XGBoost handle binary features natively."),
    new_code(r"""print("All values are 0 or 1:", set(feat[feature_cols].values.flatten()) <= {0, 1})
print("Missing values:", int(feat[feature_cols].isna().sum().sum()))
print("\nFinal variant frequencies:")
print(feat[feature_cols].mean().sort_values(ascending=False).round(4).to_string())"""),
    new_md("## 7. Save model-ready dataset"),
    new_code(r"""OUT = "data/processed/trimethoprim_feature_matrix_clean.csv"
feat.to_csv(OUT)
print("Saved:", OUT)
print("Final shape:", feat.shape)
print("Target distribution:", feat["resistant"].value_counts().to_dict())"""),
    new_md("## Insights\n\n- **700 strains × 13 variants**, binary 0/1, 0% missing, 48.7% resistant — well balanced.\n- Top variant: LMHECDEF_03475:374 at 26.1% frequency.\n- drfD variants (NGHFEPFE_01999:413/416, the trimethoprim target gene) show no resistance association — present equally in resistant and susceptible strains.\n- Features (13) << samples (700): good for interpretable modeling, low overfitting risk.\n\nReady for Phase 2 modeling (Logistic Regression L1, Random Forest, XGBoost).")
]

for name, nb in [("01_cleaning.ipynb", nb1), ("02_eda.ipynb", nb2), ("03_preprocessing.ipynb", nb3)]:
    nbf.write(nb, os.path.join(NB_DIR, name))
    print("Wrote", name)
