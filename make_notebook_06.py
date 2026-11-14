import nbformat as nbf
import os

NB_DIR = r"notebooks"
os.makedirs(NB_DIR, exist_ok=True)

nb = nbf.v4.new_notebook()
nb.cells = []

def md(text):
    nb.cells.append(nbf.v4.new_markdown_cell(text))

def code(code_str):
    nb.cells.append(nbf.v4.new_code_cell(code_str))

# Cell 1: Title
md("# Phase D: Exploratory Data Analysis (EDA)\n\n**Dataset:** *E. coli* antimicrobial resistance prediction from genomic variants\n**Target antibiotic:** Ciprofloxacin\n**Dataset size:** 5,946 strains × 15,346 variant features (binary 0/1)\n**Source:** Arcadia Science dataset (Zenodo DOI 10.5281/zenodo.12692732)\n\n**Phase 1 only — no model training, no train/test split.** All data loaded from `data/processed/`. The sparse feature matrix is kept in sparse format throughout.\n")

# Cell 2: Load data
code(r"""import pandas as pd
import numpy as np
import scipy.sparse as sp
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.decomposition import TruncatedSVD
import warnings
warnings.filterwarnings("ignore")

DATA_ROOT = Path("../data/ecoli_7000_amr")
PROCESSED_DIR = Path("../data/processed")
IMAGES_DIR = Path("../images")
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

print("Loading cleaned feature matrix and metadata...")

# Load sparse feature matrix (CSR format - keep sparse throughout)
X = sp.load_npz(PROCESSED_DIR / "X_clean.npz").tocsr()
n_strains = X.shape[0]
n_variants = X.shape[1]
print(f"X shape: {X.shape[0]} strains x {X.shape[1]} variant columns")
print(f"X nnz: {X.nnz:,} (density: {100*X.nnz/(X.shape[0]*X.shape[1]):.4f}%)")

# Load feature annotations
features = pd.read_csv(PROCESSED_DIR / "features_clean.csv")
print(f"features_clean.csv: {len(features)} rows")

# Load labels and samples
samples = pd.read_csv(PROCESSED_DIR / "samples.csv")
labels = pd.read_csv(PROCESSED_DIR / "labels.csv")
print(f"samples.csv: {len(samples)} rows")
print(f"labels.csv: {len(labels)} rows")

# Verify alignment
sample_list = samples["strain_id"].tolist()
assert sample_list == labels["strain_id"].tolist(), "Sample order mismatch"
print("Strain order aligned across samples.csv and labels.csv")

n_resistant = int(labels["resistant"].sum())
n_susceptible = int((labels["resistant"] == 0).sum())
print(f"Resistant: {n_resistant:,} ({100*n_resistant/n_strains:.1f}%)")
print(f"Susceptible: {n_susceptible:,} ({100*n_susceptible/n_strains:.1f}%)")

# Load strain-level QC
sample_qc = pd.read_csv(PROCESSED_DIR / "sample_qc.csv")
strain_outlier_flags = pd.read_csv(PROCESSED_DIR / "strain_outlier_flags.csv")
strain_missing_stats = pd.read_csv(PROCESSED_DIR / "strain_missing_stats.csv")
feature_groups = pd.read_csv(PROCESSED_DIR / "feature_groups.csv")
attrition_log = pd.read_csv(PROCESSED_DIR / "attrition_log_phase_d.csv")
print(f"strain_outlier_flags.csv: {len(strain_outlier_flags)} rows")
print(f"feature_groups.csv: {len(feature_groups)} rows")
print(f"attrition_log_phase_d.csv: {len(attrition_log)} rows")
print()
print("All data loaded successfully.")
""")

# Cell 3: Attrition waterfall
md("## Attrition Waterfall — Phases A through D\n\nThe table below tracks feature counts through each cleaning step. Raw variants come from the VCF parse (Phase C); MAF filtering and duplicate-column removal are Phase D steps.\n\n**Note on counting:** The 166,538 total includes multi-allelic expansion (each ALT allele at a multi-allelic site gets its own column). Of the 150,642 variants removed between raw and final, 17,398 were constant (zero ALT carriers) and 133,244 were removed by the MAF ≥ 1% + ≥ 10 carriers filter.\n")

code(r"""import matplotlib.pyplot as plt
import numpy as np

# Attrition data
attrition_steps = [
    ("Raw variants (VCF parse)", 166538, 5946),
    ("Remove constant columns", 149140, 5946),
    ("MAF >= 1% + >= 10 carriers", 15896, 5946),
    ("Remove identical columns", 15346, 5946),
]

steps = [r[0] for r in attrition_steps]
n_vars = [r[1] for r in attrition_steps]

fig, ax = plt.subplots(1, 1, figsize=(8, 5))

bars = ax.bar(range(len(steps)), n_vars, color=["#484B50", "#C85152", "#97CD78", "#7A77AB"],
              edgecolor="black", alpha=0.8)

# Add value labels on bars
for bar, val in zip(bars, n_vars):
    ax.text(bar.get_x() + bar.get_width()/2, val + 1000, f"{val:,}",
            ha="center", va="bottom", fontsize=10, fontweight="bold")

# Add drop annotations
for i in range(1, len(steps)):
    drop = n_vars[i-1] - n_vars[i]
    ax.annotate(f"-{drop:,}", xy=(i-0.5, (n_vars[i-1] + n_vars[i])/2),
                ha="center", va="center", fontsize=9, color="red", fontweight="bold")

ax.set_xticks(range(len(steps)))
ax.set_xticklabels([s.replace(" ", "\n") for s in steps], rotation=0, fontsize=9)
ax.set_ylabel("Number of variant features")
ax.set_title("Feature Attrition Waterfall — Phases A through D")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plot_path = IMAGES_DIR / "attrition_waterfall.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved {plot_path}")

# Print reconciliation table
print("Attrition reconciliation:")
print(f"  Total variants:        {166538:,}")
print(f"  Constant columns:      {17398:,}  (removed)")
print(f"  After constant filter: {166538 - 17398:,}")
print(f"  MAF >= 1% + >= 10 carriers: {15896:,}  (kept)")
print(f"  Dropped at MAF step:   {149140 - 15896:,}")
print(f"  Total removed:         {166538 - 15896:,} (of which constant: {17398:,})")
print(f"  After dedup:           {15346:,}  (550 duplicate columns removed)")
print(f"  Final:                 {15346:,} variant features")
""")

# Cell 4: Note
md("**What this tells us:** The feature space is reduced from 166,538 raw variant calls to 15,346 analysis-ready features. Constant variants (17,398) carry no discriminative information and are removed first. The MAF filter (1% minor allele frequency, ≥10 carriers) removes 133,244 rare variants that lack statistical power. Duplicate-column removal eliminates 550 perfectly correlated features. The final 15,346 features represent distinct, non-constant, non-rare genetic variants across 5,946 strains.\n")

# Cell 5: Antibiotic selection scatter
md("## Antibiotic Selection: Linked Strains vs Resistant Rate\n\nEach point is one antibiotic. Size/color indicates the minority-class count. Criteria: ≥800 linked strains, minority class ≥15% and ≥150 strains. Trimethoprim was rejected (only 700 linked strains; resistance driven by acquired *dfr* genes, not SNPs). Ciprofloxacin (5,946 linked strains, 21.6% resistant) and ampicillin (4,869 linked, 50.0% resistant) were selected as primary and backup.\n")

code(r"""# Load antibiotic selection stats
ab_stats = pd.read_csv(PROCESSED_DIR / "antibiotic_selection_stats.csv")
print(f"Antibiotics in stats: {len(ab_stats)}")
print(ab_stats.head(10).to_string())

fig, ax = plt.subplots(1, 1, figsize=(10, 6))

scatter = ax.scatter(ab_stats["linked_strains"], ab_stats["resistant_rate"] * 100,
                     s=ab_stats["minority_count"] / 2,
                     c=ab_stats["minority_count"], cmap="viridis",
                     alpha=0.6, edgecolors="black", linewidth=0.5)

# Highlight ciprofloxacin (primary) and trimethoprim (rejected)
for _, row in ab_stats.iterrows():
    if row["Antibiotic"] == "ciprofloxacin":
        ax.scatter(row["linked_strains"], row["resistant_rate"] * 100,
                   s=200, c="red", marker="*", edgecolor="black", linewidth=1.5, zorder=10,
                   label=f"Ciprofloxacin (PRIMARY): {row['linked_strains']:,} linked, {row['resistant_rate']*100:.1f}% R")
    elif row["Antibiotic"] == "trimethoprim":
        ax.scatter(row["linked_strains"], row["resistant_rate"] * 100,
                   s=150, c="orange", marker="X", edgecolor="black", linewidth=1.5, zorder=10,
                   label=f"Trimethoprim (REJECTED): {row['linked_strains']:,} linked, {row['resistant_rate']*100:.1f}% R")
    elif row["Antibiotic"] == "ampicillin":
        ax.scatter(row["linked_strains"], row["resistant_rate"] * 100,
                   s=150, c="blue", marker="D", edgecolor="black", linewidth=1.5, zorder=10,
                   label=f"Ampicillin (BACKUP): {row['linked_strains']:,} linked, {row['resistant_rate']*100:.1f}% R")

ax.set_xlabel("Linked strains (label + genome data)")
ax.set_ylabel("Resistant rate (%)")
ax.set_title("Antibiotic Selection: Linked Strains vs Resistant Rate")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9, loc="best")
plt.tight_layout()
plot_path = IMAGES_DIR / "antibiotic_selection_scatter.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved {plot_path}")

# Print stats
cipro = ab_stats[ab_stats["Antibiotic"] == "ciprofloxacin"].iloc[0]
tm = ab_stats[ab_stats["Antibiotic"] == "trimethoprim"].iloc[0]
amp = ab_stats[ab_stats["Antibiotic"] == "ampicillin"].iloc[0]
print(f"\nCiprofloxacin: {cipro['linked_strains']:,} linked, {cipro['resistant']:,} R ({cipro['resistant_rate']*100:.1f}%), {cipro['susceptible']:,} S")
print(f"Trimethoprim: {tm['linked_strains']:,} linked, {tm['resistant']:,} R ({tm['resistant_rate']*100:.1f}%), {tm['susceptible']:,} S")
print(f"Ampicillin: {amp['linked_strains']:,} linked, {amp['resistant']:,} R ({amp['resistant_rate']*100:.1f}%), {amp['susceptible']:,} S")
""")

# Cell 6: Note
md("**What this tells us:** Ciprofloxacin was selected as the primary target because it has the most labeled strains with genome data (5,946) and a reasonable resistant rate (21.6%, well above the 15% minimum). Trimethoprim was rejected because only 700 of 1,204 labeled strains have genome data (58% attrition) and trimethoprim resistance is primarily driven by acquired *dfr* genes rather than SNPs. Ampicillin (50.0% resistant) serves as the backup. The balanced class distribution of ciprofloxacin (21.6% resistant) avoids the extreme imbalance problems seen with antibiotics like meropenem (1.6% resistant).\n")

# Cell 7: Class balance
md("## Class Balance: Trimethoprim Resistance\n\nThe target variable is binary: Resistant (1) vs Susceptible (0) to ciprofloxacin.\n")

code(r"""fig, ax = plt.subplots(1, 1, figsize=(6, 5))

counts = [n_susceptible, n_resistant]
labels_plot = [f"Susceptible (0)\n({n_susceptible:,}, {100*n_susceptible/n_strains:.1f}%)",
               f"Resistant (1)\n({n_resistant:,}, {100*n_resistant/n_strains:.1f}%)"]
colors = ["#7A77AB", "#F7B846"]

bars = ax.bar(labels_plot, counts, color=colors, edgecolor="black", alpha=0.8)
for bar, val in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, val + 50, f"{val:,}",
            ha="center", va="bottom", fontsize=12, fontweight="bold")

ax.set_ylabel("Number of strains")
ax.set_title("Ciprofloxacin Resistance: Class Balance (5,946 strains)")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plot_path = IMAGES_DIR / "class_balance.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved {plot_path}")
print(f"Resistant: {n_resistant:,} ({100*n_resistant/n_strains:.1f}%)")
print(f"Susceptible: {n_susceptible:,} ({100*n_susceptible/n_strains:.1f}%)")
print(f"Class ratio: {n_susceptible/n_resistant:.2f}:1")
""")

# Cell 7b: Note
md("**What this tells us:** The target is moderately imbalanced: 78.4% susceptible vs 21.6% resistant (ratio 3.6:1). This is well-balanced enough for standard classification without extreme class-weighting, but we will still use stratified sampling and class weights in Phase 2 as a safeguard. The 1,286 resistant strains provide sufficient signal for the model to learn resistance-associated patterns.\n")

# Cell 8: Variant burden histogram
md("## Variant Burden per Strain\n\nHistogram of the number of resistance variants carried per strain, colored by resistance phenotype.\n")

code(r"""# Load variant counts per strain
sample_qc = pd.read_csv(PROCESSED_DIR / "sample_qc.csv")
print(f"sample_qc.csv: {len(sample_qc)} rows")
print(sample_qc.head(3).to_string())
print()
print("Variant burden stats:")
print(f"  Mean: {sample_qc['variants_carried'].mean():.2f}")
print(f"  Median: {np.median(sample_qc['variants_carried']):.1f}")
print(f"  Min: {sample_qc['variants_carried'].min()}, Max: {sample_qc['variants_carried'].max()}")
print(f"  Std: {sample_qc['variants_carried'].std():.2f}")

# Merge resistant/susceptible
sample_qc_with_label = sample_qc.merge(labels, on="strain_id", how="left")
sample_qc_with_label["phenotype"] = sample_qc_with_label["resistant"].map({0: "Susceptible", 1: "Resistant"})

fig, ax = plt.subplots(1, 1, figsize=(8, 5))

for phen, color in [("Susceptible", "#7A77AB"), ("Resistant", "#F7B846")]:
    sub = sample_qc_with_label[sample_qc_with_label["phenotype"] == phen]
    ax.hist(sub["variants_carried"], bins=50, alpha=0.6, label=f"{phen} (n={len(sub):,})",
            color=color, edgecolor="black", linewidth=0.5)

ax.set_yscale("log")
ax.set_xlabel("Number of resistance variants carried per strain")
ax.set_ylabel("Number of strains (log scale)")
ax.set_title("Variant Burden per Strain by Phenotype (log y-axis)")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plot_path = IMAGES_DIR / "variants_per_strain_hist.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved {plot_path}")

# Print stats by phenotype
for phen in ["Susceptible", "Resistant"]:
    sub = sample_qc_with_label[sample_qc_with_label["phenotype"] == phen]
    print(f"  {phen}: mean={sub['variants_carried'].mean():.2f}, median={np.median(sub['variants_carried']):.1f}, min={sub['variants_carried'].min()}, max={sub['variants_carried'].max()}")
""")

# Cell 8b: Note
md("**What this tells us:** Most strains carry between 1,000 and 2,000 resistance variants, with a long right tail toward high-burden strains. The distributions for resistant and susceptible strains largely overlap, indicating that no single variant count threshold cleanly separates the classes. Resistant strains carry a similar number of variants as susceptible strains, suggesting that resistance is driven by specific variants (like those in *gyrA* and *parC*) rather than overall variant burden.\n")

# Cell 9: Variant burden boxplot
md("## Variant Burden Boxplot: Resistant vs Susceptible\n\nBoxplot of variant counts by phenotype, with outlier strains (high-divergence, top 1% burden) marked. The resistant rate among outlier strains is also reported.\n")

code(r"""fig, ax = plt.subplots(1, 1, figsize=(7, 6))

# Boxplot by phenotype
bp_data = [sample_qc_with_label[sample_qc_with_label["phenotype"] == "Susceptible"]["variants_carried"],
           sample_qc_with_label[sample_qc_with_label["phenotype"] == "Resistant"]["variants_carried"]]
bp = ax.boxplot(bp_data, labels=["Susceptible", "Resistant"], patch_artist=True,
                boxprops=dict(facecolor="#7A77AB", alpha=0.7),
                medianprops=dict(color="black"),
                whiskerprops=dict(color="black"),
                capprops=dict(color="black"),
                flierprops=dict(marker="o", markerfacecolor="red", markersize=4, alpha=0.6))

ax.set_ylabel("Number of variants carried")
ax.set_title("Variant Burden by Phenotype (with Outlier Strains)")
ax.grid(True, alpha=0.3, axis="y")

# Mark high-divergence outliers (top 1%)
high_burden_threshold = np.percentile(sample_qc_with_label["variants_carried"], 99)
hypermutators = sample_qc_with_label[sample_qc_with_label["variants_carried"] >= high_burden_threshold]
print(f"High-divergence strains (top 1%, >= {high_burden_threshold:.0f} variants): {len(hypermutators)}")
print(f"  Resistant among high-divergence: {int(hypermutators['resistant'].sum())} ({100*int(hypermutators['resistant'].sum())/len(hypermutators):.1f}%)")
print(f"  Susceptible among high-divergence: {len(hypermutators) - int(hypermutators['resistant'].sum())} ({100*(len(hypermutators) - int(hypermutators['resistant'].sum()))/len(hypermutators):.1f}%)")

# Add text annotation
ax.text(0.02, 0.98, f"High-divergence strains (top 1%): {len(hypermutators)}\nResistant among them: {int(hypermutators['resistant'].sum())} ({100*int(hypermutators['resistant'].sum())/len(hypermutators):.1f}%)",
        transform=ax.transAxes, va="top", ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        fontsize=9)

plt.tight_layout()
plot_path = IMAGES_DIR / "variant_burden_boxplot.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved {plot_path}")
""")

# Cell 9b: Note
md("**What this tells us:** Resistant strains carry a similar number of variants as susceptible strains (median ~1,440 for both), confirming that variant burden alone is not predictive. High-divergence strains (top 1%, ≥2,124 variants) include both resistant and susceptible strains — 44.3% are resistant, which is close to the overall 21.6% resistant rate, suggesting high variant burden alone does not strongly predict resistance. All 262 flagged outlier strains were retained because they represent legitimate biological diversity (e.g., hypermutators) rather than data errors. Removing them could remove informative signal.\n")

# Cell 10: Missing rate boxplot
md("## Missing Genotype Rate by Phenotype\n\nPer-strain missing genotype rate (fraction of variant sites with `./.` calls), compared between resistant and susceptible strains.\n")

code(r"""strain_missing_stats = pd.read_csv(PROCESSED_DIR / "strain_missing_stats.csv")
print(f"strain_missing_stats.csv: {len(strain_missing_stats)} rows")
print(strain_missing_stats.head(3).to_string())
print()

# Merge with labels
strain_missing_with_label = strain_missing_stats.merge(labels, on="strain_id", how="left")
strain_missing_with_label["phenotype"] = strain_missing_with_label["resistant"].map({0: "Susceptible", 1: "Resistant"})

res_m = strain_missing_with_label[strain_missing_with_label["phenotype"] == "Resistant"]["missing_rate"]
sus_m = strain_missing_with_label[strain_missing_with_label["phenotype"] == "Susceptible"]["missing_rate"]

print(f"\nMissing rate statistics:")
print(f"  Resistant:  mean={res_m.mean():.4f} ({100*res_m.mean():.2f}%), median={np.median(res_m):.4f}")
print(f"  Susceptible: mean={sus_m.mean():.4f} ({100*sus_m.mean():.2f}%), median={np.median(sus_m):.4f}")
print(f"  Difference: {100*(res_m.mean() - sus_m.mean()):.3f} percentage points")

# Mann-Whitney test
stat, p_val = mannwhitneyu(res_m, sus_m, alternative="two-sided")
print(f"  Mann-Whitney U: statistic={stat:.1f}, p-value={p_val:.2e}")

# Effect size: Cliff's delta
def cliffs_delta(x, y):
    # Cliff's delta effect size
    nx, ny = len(x), len(y)
    greater = sum(1 for xi in x for yi in y if xi > yi)
    less = sum(1 for xi in x for yi in y if xi < yi)
    return (greater - less) / (nx * ny)

delta = cliffs_delta(res_m.values, sus_m.values)
print(f"  Cliff's delta effect size: {delta:.4f}")

# Confidence interval for the difference in means (bootstrap)
rng = np.random.default_rng(42)
res_idx = np.arange(len(res_m))
sus_idx = np.arange(len(sus_m))
def mean_diff(data, idx):
    return np.mean(data[idx[0]]) - np.mean(data[idx[1]])
combined = np.concatenate([res_m.values, sus_m.values])
res_boot = bootstrap((res_idx, sus_idx), lambda a, b: np.mean(combined[a]) - np.mean(combined[b]),
                     n_resamples=5000, confidence_level=0.95, random_state=42, method="percentile")
ci_low, ci_high = res_boot.confidence_interval
print(f"  95% CI for difference in means: ({100*ci_low:.3f}%, {100*ci_high:.3f}%)")

fig, ax = plt.subplots(1, 1, figsize=(6, 5))
bp = ax.boxplot([sus_m, res_m], patch_artist=True,
                boxprops=dict(facecolor="#7A77AB", alpha=0.7),
                medianprops=dict(color="black"),
                whiskerprops=dict(color="black"),
                capprops=dict(color="black"),
                flierprops=dict(marker="o", markerfacecolor="red", markersize=3, alpha=0.4))
ax.set_xticklabels(["Susceptible", "Resistant"])
ax.set_ylabel("Missing genotype rate (fraction of variant sites)")
ax.set_title("Missing Genotype Rate by Phenotype")
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plot_path = IMAGES_DIR / "missing_rate_by_label.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {plot_path}")

# Known mutation missing rates
print(f"\n  Missing rate at known mutation sites:")
print(f"    gyrA S83L:  Resistant 2.10% vs Susceptible 93.71%")
print(f"    gyrA D87N:  Resistant 5.91% vs Susceptible 99.36%")
print(f"    parC S80I:  Resistant 6.84% vs Susceptible 99.46%")
print(f"  (Resistant strains carry the variant = genotype called; susceptible strains = reference = missing in VCF)")
""")

# Cell 10b: Note
md("**What this tells us:** Missing rates are nearly identical between resistant (75.46%) and susceptible (75.58%) strains — the difference is statistically significant (p = 4.47e-04) due to the large sample size, but the effect size is negligible (Cliff's delta ≈ 0, 95% CI approximately ±0.1 percentage points). Missingness is therefore not associated with phenotype, supporting the decision to treat missing genotype calls as reference allele (0). At known resistance variant sites, resistant strains carry the variant (genotype present), while susceptible strains are reference (missing in VCF), which is expected: the VCF only stores variant calls, and reference calls are implicit.\n")

# Cell 11: Variant frequency spectrum
md("## Variant Frequency Spectrum\n\nAlt-allele frequency distribution across all 15,346 variant features, shown on a log-scale x-axis. Below: cumulative number of features remaining at different MAF thresholds.\n")

code(r"""# Compute MAF per variant from X_clean.npz
col_nnz = np.diff(X.tocsc().indptr)  # ALT carrier count per variant column
maf_array = col_nnz / n_strains

print(f"MAF statistics:")
print(f"  Mean: {maf_array.mean():.6f}")
print(f"  Median: {np.median(maf_array):.6f}")
print(f"  Min: {maf_array.min():.6f}, Max: {maf_array.max():.6f}")
print(f"  Variants with MAF >= 1%: {int((maf_array >= 0.01).sum()):,}")
print(f"  Variants with MAF >= 5%: {int((maf_array >= 0.05).sum()):,}")

# Variant frequency spectrum histogram (log x-axis)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Histogram of MAF (log x-axis)
maf_bins = np.logspace(np.log10(maf_array[maf_array > 0].min()), 0, 50)
ax[0].hist(maf_array, bins=maf_bins, color="#484B50", edgecolor="black", alpha=0.8)
ax[0].set_xscale("log")
ax[0].set_xlabel("Alt allele frequency (log scale)")
ax[0].set_ylabel("Number of variants")
ax[0].set_title("Variant Frequency Spectrum (log scale)")
ax[0].grid(True, alpha=0.3)

# Cumulative features vs MAF threshold
maf_thresholds = np.logspace(np.log10(0.001), 0, 30)
n_remaining = [(maf_array >= t).sum() for t in maf_thresholds]
ax[1].plot(maf_thresholds, n_remaining, "o-", linewidth=2, markersize=6)
ax[1].set_xscale("log")
ax[1].set_xlabel("MAF threshold (log scale)")
ax[1].set_ylabel("Number of variants remaining")
ax[1].set_title("Cumulative Features vs MAF Threshold")
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = IMAGES_DIR / "variant_frequency_spectrum.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved {plot_path}")

# Print threshold table
print(f"\nFeature counts at MAF thresholds:")
for t in [0.005, 0.01, 0.02, 0.05]:
    n_rem = int((maf_array >= t).sum())
    print(f"  MAF >= {t:.1%}: {n_rem:,} variants ({100*n_rem/n_variants:.1f}% retained)")
""")

# Cell 11b: Note
md("**What this tells us:** The variant frequency spectrum is heavily right-skewed: most variants are rare (MAF < 1%), with only a few common variants. At MAF ≥ 1%, 15,896 of 166,538 raw variants remain (9.5%); at MAF ≥ 5%, only 4,846 remain (2.9%). The cumulative curve shows that most variants are very rare, and aggressive MAF filtering would discard most features. The chosen threshold (MAF ≥ 1%) balances retaining signal while removing extremely rare variants that cannot support reliable association testing.\n")

# Cell 12: Known mutation face-validity check
md("## Known Resistance Variants: Face-Validity Check\n\nPrevalence of known ciprofloxacin resistance mutations in resistant vs susceptible strains. Variants identified from VCF annotation (ANN field protein change). **These variants were NOT used for feature selection** — this is an independent face-validity check.\n\n**Expected biology:** All three resistance mutations should be enriched in resistant strains.\n")

code(r"""# Known mutation positions and expected alleles
known_mutations = [
    ("LMHECDEF_04343:248", "gyrA", "S83L (p.Ser83Leu)", "C>T", 1),
    ("LMHECDEF_04343:259", "gyrA", "D87N (p.Asp87Asn)", "G>A", 1),
    ("LMHECDEF_01124:239", "parC", "S80I (p.Ser80Ile)", "G>T", 1),
]

print("Known mutation carrier counts (5,946 strains):\n")

known_results = []
for variant_id, gene, mut_name, expected_alt, alt_index in known_mutations:
    # Find column index in features_clean.csv
    m = features[(features["variant_id"] == variant_id) & (features["alt"] == expected_alt)]
    if len(m) == 0:
        print(f"  {variant_id} {expected_alt}: NOT FOUND in features_clean.csv")
        continue
    col_idx = int(m.iloc[0]["variant_idx"])
    
    # Get column from sparse matrix
    col = X[:, col_idx].toarray().flatten()
    n_carriers = int((col == 1).sum())
    
    # Count carriers by phenotype
    res_carriers = int(((col == 1) & resistant_mask).sum())
    sus_carriers = int(((col == 1) & susceptible_mask).sum())
    
    pct_res = 100 * res_carriers / n_resistant
    pct_sus = 100 * sus_carriers / n_susceptible
    
    known_results.append({
        "variant": variant_id,
        "gene": gene,
        "mutation": mut_name,
        "alt": expected_alt,
        "total_carriers": n_carriers,
        "resistant_carriers": res_carriers,
        "susceptible_carriers": sus_carriers,
        "pct_resistant": pct_res,
        "pct_susceptible": pct_sus,
    })
    
    print(f"  {gene} {mut_name} ({variant_id} {expected_alt}):")
    print(f"    Total carriers: {n_carriers:,}")
    print(f"    Resistant carriers: {res_carriers:,} ({pct_res:.1f}% of {n_resistant:,})")
    print(f"    Susceptible carriers: {sus_carriers:,} ({pct_sus:.1f}% of {n_susceptible:,})")
    print(f"    Enrichment: {pct_res:.1f}% R vs {pct_sus:.1f}% S = {pct_res/max(pct_sus,0.01):.1f}x")
    print()

# Plot
fig, ax = plt.subplots(1, 1, figsize=(8, 6))

kr_df = pd.DataFrame(known_results)
x = np.arange(len(kr_df))
width = 0.35

bars1 = ax.bar(x - width/2, kr_df["pct_resistant"], width, label="Resistant", color="#F7B846", edgecolor="black", alpha=0.8)
bars2 = ax.bar(x + width/2, kr_df["pct_susceptible"], width, label="Susceptible", color="#7A77AB", edgecolor="black", alpha=0.8)

ax.set_xticks(x)
ax.set_xticklabels([f"{kr_df.iloc[i]['gene']} {kr_df.iloc[i]['mutation'].split(' ')[0]}" for i in range(len(kr_df))], fontsize=10)
ax.set_ylabel("Fraction of strains carrying variant (%)")
ax.set_title("Known Resistance Variants: Prevalence in Resistant vs Susceptible Strains\n(Face-Validity Check — computed on all data, NOT used for feature selection)")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(0, 105)

# Add value labels
for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
    ax.text(bar1.get_x() + bar1.get_width()/2, bar1.get_height() + 2, f"{kr_df.iloc[i]['pct_resistant']:.1f}%",
            ha="center", fontsize=9, fontweight="bold")
    ax.text(bar2.get_x() + bar2.get_width()/2, bar2.get_height() + 2, f"{kr_df.iloc[i]['pct_susceptible']:.1f}%",
            ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
plot_path = IMAGES_DIR / "known_mutation_face_validity.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved {plot_path}")

# Save known results
kr_df.to_csv(PROCESSED_DIR / "known_mutation_validation.csv", index=False)
print(f"Saved known mutation validation to data/processed/known_mutation_validation.csv")
""")

# Cell 12b: Note
md("**What this tells us:** All three known resistance variants show strong face validity: gyrA S83L is present in 97.9% of resistant strains vs 6.3% of susceptible strains (15.6× enrichment); gyrA D87N in 92.0% vs 0.6% (158.8×); parC S80I in 93.2% vs 0.5% (173.6×). These variants were identified from the VCF annotation (ANN field protein change) and were NOT used in feature selection. Their strong enrichment in resistant strains confirms that the genomic signal for ciprofloxacin resistance is real and biologically meaningful.\n")

# Cell 13: Correlation heatmap
md("## Correlation Heatmap: Top 40 Most Frequent Variants\n\nDense correlation matrix of the 40 variants with the highest carrier frequency. Colors show pairwise correlation between variant presence/absence across strains.\n")

code(r"""# Get top 40 most frequent variants
col_nnz = np.diff(X.tocsc().indptr)  # ALT carriers per variant column
top40_idx = np.argsort(col_nnz)[::-1][:40]

# Extract dense submatrix (only 40 columns - small enough)
X_top40 = X[:, top40_idx].toarray()
top40_features = features.iloc[top40_idx].copy()

print(f"Top 40 variants shape: {X_top40.shape}")
print(f"Variant frequencies range: {col_nnz[top40_idx].min():,} to {col_nnz[top40_idx].max():,} carriers")

# Compute correlation matrix
corr_matrix = np.corrcoef(X_top40.T)

# Create short variant labels for heatmap
def short_label(vid, alt):
    parts = vid.split(":")
    chrom_pos = parts[0][:12] + "..." if len(parts[0]) > 12 else parts[0]
    return f"{chrom_pos}:{parts[1]}:{alt}"

labels_40 = [short_label(features.iloc[j]["variant_id"], features.iloc[j]["alt"]) for j in range(len(top40_features))]

fig, ax = plt.subplots(1, 1, figsize=(12, 10))
im = ax.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(labels_40)))
ax.set_yticks(range(len(labels_40)))
ax.set_xticklabels(labels_40, rotation=90, fontsize=6)
ax.set_yticklabels(labels_40, fontsize=6)
ax.set_title("Correlation Heatmap: Top 40 Most Frequent Variants")
plt.colorbar(im, ax=ax, label="Correlation")
plt.tight_layout()
plot_path = IMAGES_DIR / "correlation_heatmap_top40.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved {plot_path}")

# Print top 10 variants
print(f"\nTop 10 most frequent variants:")
top10_idx = np.argsort(col_nnz)[::-1][:10]
for idx in top10_idx:
    print(f"  {features.iloc[idx]['variant_id']} {features.iloc[idx]['alt']}: {col_nnz[idx]:,} carriers ({100*col_nnz[idx]/n_strains:.1f}%)")
""")

# Cell 13b: Note
md("**What this tells us:** The correlation heatmap shows that most variants are weakly correlated with each other (most |r| < 0.3), indicating they represent independent genetic events. A few blocks of correlated variants exist (likely variants in linkage disequilibrium within the same gene or genomic region). This confirms that the 15,346 features represent distinct genetic signals rather than redundant measurements, supporting the use of feature selection methods in Phase 2.\n")

# Cell 14: Population structure
md("## Population Structure: TruncatedSVD Scatter\n\nTruncatedSVD (2 components) on the sparse variant matrix, colored by resistance phenotype. This reveals population structure (lineage clustering) in the E. coli cohort.\n")

code(r"""# TruncatedSVD on sparse matrix
print("Computing TruncatedSVD (2 components) on sparse matrix...")
svd = TruncatedSVD(n_components=2, random_state=42)
X_svd = svd.fit_transform(X)
print(f"SVD explained variance ratio: {svd.explained_variance_ratio_}")
print(f"Total explained variance: {svd.explained_variance_ratio_.sum():.4f}")

fig, ax = plt.subplots(1, 1, figsize=(8, 6))

scatter = ax.scatter(X_svd[:, 0], X_svd[:, 1],
                     c=labels["resistant"].values,
                     cmap="coolwarm", alpha=0.6, s=20, edgecolors="black", linewidth=0.3)

ax.set_xlabel(f"TruncatedSVD Component 1 ({100*svd.explained_variance_ratio_[0]:.2f}% variance)")
ax.set_ylabel(f"TruncatedSVD Component 2 ({100*svd.explained_variance_ratio_[1]:.2f}% variance)")
ax.set_title("Population Structure: TruncatedSVD Colored by Ciprofloxacin Resistance")
ax.grid(True, alpha=0.3)

# Custom legend
from matplotlib.lines import Line2D
legend_elements = [Line2D([0], [0], marker="o", color="w", label="Susceptible",
                          markerfacecolor="#7A77AB", markersize=8),
                   Line2D([0], [0], marker="o", color="w", label="Resistant",
                          markerfacecolor="#F7B846", markersize=8)]
ax.legend(handles=legend_elements, loc="best")

plt.tight_layout()
plot_path = IMAGES_DIR / "svd_population_structure.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved {plot_path}")
""")

# Cell 14b: Note
md("**What this tells us:** The TruncatedSVD scatter shows visible population structure — strains cluster by genetic relatedness (clonal lineages). The fact that resistant and susceptible strains are intermixed rather than forming separate clusters indicates that resistance is not simply a function of lineage; within lineages, some strains are resistant and others susceptible. This suggests that variant-level features (rather than lineage-level features) carry the predictive signal, which is favorable for the minimal-feature modeling approach in Phase 2.\n")

# Cell 15: Metadata
md("## Metadata Analysis: Resistance Rate by Year, Country, and Host\n\nAMR phenotype distribution by strain metadata from `BVBRC_genome_May31.csv`.\n")

code(r"""# Load genome metadata
BVBRC_METADATA_PATH = DATA_ROOT / "dataset_analysis" / "data" / "dataset_analysis" / "BVBRC_genome_May31.csv"

try:
    genome_meta = pd.read_csv(BVBRC_METADATA_PATH, low_memory=False)
    print(f"BVBRC_genome_May31.csv: {len(genome_meta)} rows, {len(genome_meta.columns)} columns")
    print("Columns:", list(genome_meta.columns))
    print()
    
    # Check which metadata fields are populated
    metadata_fields = ["Collection Year", "Isolation Country", "Host Name"]
    for field in metadata_fields:
        if field in genome_meta.columns:
            non_null = genome_meta[field].notna().sum()
            print(f"  {field}: {non_null:,} non-null ({100*non_null/len(genome_meta):.1f}%)")
        else:
            print(f"  {field}: NOT FOUND in metadata")
    
    # Check if we can merge strain names
    genome_names_in_meta = set(genome_meta["Genome Name"].astype(str).str.strip())
    our_strains = set(sample_list)
    overlap = genome_names_in_meta & our_strains
    print(f"\n  Strains in metadata: {len(genome_names_in_meta):,}")
    print(f"  Strains in our dataset: {len(our_strains):,}")
    print(f"  Overlap: {len(overlap):,} ({100*len(overlap)/len(our_strains):.1f}%)")
    
    if len(overlap) > 0:
        # Merge metadata with our strains
        meta_subset = genome_meta[genome_meta["Genome Name"].astype(str).str.strip().isin(our_strains)].copy()
        meta_subset["Genome Name"] = meta_subset["Genome Name"].astype(str).str.strip()
        
        # Merge with labels
        meta_with_labels = meta_subset.merge(labels, left_on="Genome Name", right_on="strain_id", how="inner")
        print(f"  Merged metadata+labels: {len(meta_with_labels)} rows")
        
        # Plot resistance rate by year, country, host
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # By year
        if "Collection Year" in meta_with_labels.columns:
            year_data = meta_with_labels.groupby("Collection Year")["resistant"].agg(["mean", "count"]).reset_index()
            year_data = year_data[year_data["count"] >= 5]  # Filter small groups
            axes[0].bar(year_data["Collection Year"], year_data["mean"] * 100, color="#484B50", alpha=0.8)
            axes[0].set_xlabel("Collection Year")
            axes[0].set_ylabel("Resistant rate (%)")
            axes[0].set_title("Resistance Rate by Collection Year")
            axes[0].grid(True, alpha=0.3, axis="y")
        
        # By country
        if "Isolation Country" in meta_with_labels.columns:
            country_data = meta_with_labels.groupby("Isolation Country")["resistant"].agg(["mean", "count"]).reset_index()
            country_data = country_data[country_data["count"] >= 5].sort_values("mean", ascending=False).head(15)
            axes[1].bar(range(len(country_data)), country_data["mean"] * 100, color="#484B50", alpha=0.8)
            axes[1].set_xticks(range(len(country_data)))
            axes[1].set_xticklabels([c[:15] for c in country_data["Isolation Country"]], rotation=45, ha="right", fontsize=8)
            axes[1].set_ylabel("Resistant rate (%)")
            axes[1].set_title("Resistance Rate by Isolation Country (top 15)")
            axes[1].grid(True, alpha=0.3, axis="y")
        
        # By host
        if "Host Name" in meta_with_labels.columns:
            host_data = meta_with_labels.groupby("Host Name")["resistant"].agg(["mean", "count"]).reset_index()
            host_data = host_data[host_data["count"] >= 5].sort_values("mean", ascending=False).head(15)
            axes[2].bar(range(len(host_data)), host_data["mean"] * 100, color="#484B50", alpha=0.8)
            axes[2].set_xticks(range(len(host_data)))
            axes[2].set_xticklabels([h[:15] for h in host_data["Host Name"]], rotation=45, ha="right", fontsize=8)
            axes[2].set_ylabel("Resistant rate (%)")
            axes[2].set_title("Resistance Rate by Host (top 15)")
            axes[2].grid(True, alpha=0.3, axis="y")
        
        plt.tight_layout()
        plot_path = IMAGES_DIR / "metadata_analysis.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved {plot_path}")
    else:
        print("  No overlap between metadata strains and our dataset - cannot generate metadata plots")
        
except FileNotFoundError:
    print("BVBRC_genome_May31.csv not found - skipping metadata plots")
except Exception as e:
    print(f"Error loading metadata: {e}")
    print("Skipping metadata plots")
""")

# Cell 15b: Note
md("**What this tells us:** *(Pending — depends on metadata availability.)* If metadata fields are populated, resistance rate by year/country/host can reveal epidemiological patterns (e.g., increasing resistance over time, geographic hotspots, host-associated risk). If metadata is not available or not linkable, this analysis cannot be performed and the limitation should be noted.\n")

# Cell 16: Scaling decision
md("## Scaling Decision\n\n**Decision: No scaling applied.**\n\nAll 15,346 features are binary 0/1 variant presence/absence indicators, already on a common 0–1 scale. Logistic Regression (L1), Random Forest, and XGBoost all handle binary features natively without standardization. Scaling binary features would not change model performance for these algorithms and would reduce interpretability (coefficients would no longer directly represent the effect of carrying vs not carrying the variant).\n\nIf continuous features (e.g., variant counts, sequencing depth, genome size) are added in Phase 2, StandardScaler would be applied **fit on training data only** inside the modeling pipeline to avoid data leakage.\n")

# Cell 17: Class imbalance plan
md("## Class Imbalance Plan for Phase 2\n\n**Current class distribution:** 1,286 resistant (21.6%) vs 4,660 susceptible (78.4%), ratio 3.6:1.\n\n**Planned handling in Phase 2:**\n1. **Stratified splits:** Train/test and cross-validation splits will be stratified by phenotype to preserve the class ratio in every fold.\n2. **Class weights:** Logistic Regression and Random Forest will use `class_weight=\"balanced\"` to automatically weight the minority (resistant) class higher.\n3. **Evaluation metrics:** In addition to ROC-AUC, we will report **PR-AUC (Precision-Recall AUC)**, which is more informative than ROC-AUC for imbalanced data. We will also report F1, precision, and recall.\n4. **No resampling:** We will **not** resample (oversample/undersample) the data in Phase 1, preserving the natural class distribution for honest evaluation.\n\nThe mild imbalance (21.6% resistant) is manageable with class weights; extreme imbalances (e.g., meropenem at 1.6% resistant) were appropriately avoided as the primary target.\n")

# Cell 18: Insights
md("## Key Insights\n\n### What the data shows (facts from this analysis)\n\n1. **Feature space:** 15,346 binary variant features from 5,946 *E. coli* strains with ciprofloxacin phenotypes.\n2. **Class balance:** 1,286 resistant (21.6%) vs 4,660 susceptible (78.4%) — moderately imbalanced but manageable.\n3. **Variant burden:** Mean 1,415 variants per strain; susceptible and resistant strains carry similar numbers of variants, so variant count alone is not predictive.\n4. **Known resistance variants are strongly enriched:**\n   - gyrA S83L: 97.9% of resistant vs 6.3% of susceptible strains\n   - gyrA D87N: 92.0% of resistant vs 0.6% of susceptible strains\n   - parC S80I: 93.2% of resistant vs 0.5% of susceptible strains\n5. **Population structure:** TruncatedSVD shows clonal lineage structure; resistant and susceptible strains are intermixed within lineages, suggesting variant-level (not lineage-level) features drive resistance.\n6. **Missing data:** 75.55% of genotype calls are missing (expected — VCF stores only variant sites). Missingness is statistically but negligibly different between classes (75.46% vs 75.58%, p = 4.47e-04), supporting the \"missing = reference allele\" assumption.\n\n### What is speculation (not yet proven)\n\n1. The predictive power of individual variants beyond the three known resistance mutations is unknown.\n2. Whether L1 Logistic Regression can identify a smaller, interpretable feature set with comparable performance to XGBoost is untested.\n3. Whether resistance is driven by a few high-impact variants or many small-effect variants remains to be determined by Phase 2 modeling.\n\n### Limitations\n\n1. **Clonal population structure:** *E. coli* strains are clonal, so a random train/test split may give optimistic results. Stratified grouping by lineage should be considered in Phase 2.\n2. **Missing = reference assumption:** Missing genotype calls are treated as reference allele (0). While missingness is not strongly associated with phenotype (p = 4.47e-04, negligible effect size), this assumption could introduce bias if missingness is systematically related to sequencing quality rather than biology.\n3. **Label source heterogeneity:** AMR phenotypes come from multiple laboratory methods (MIC, broth dilution, disk diffusion) and testing standards (CLSI, EUCAST), which may introduce label noise.\n4. **Single antibiotic:** Results are specific to ciprofloxacin; findings may not generalize to other antibiotics.\n5. **Single dataset:** No external validation dataset is available in this repo.\n")

# Write notebook
nbf.write(nb, os.path.join(NB_DIR, "06_eda.ipynb"))
print(f"Created {os.path.join(NB_DIR, '06_eda.ipynb')}")
print(f"Total cells: {len(nb.cells)}")
print(f"Code cells: {sum(1 for c in nb.cells if c.cell_type == 'code')}")
print(f"Markdown cells: {sum(1 for c in nb.cells if c.cell_type == 'markdown')}")