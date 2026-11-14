import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ============================================================
# STEP 7: EDA WITH VISUALIZATIONS
# ============================================================

MATRIX_PATH = r"data\processed\trimethoprim_feature_matrix_clean.csv"
IMG_DIR = r"images"
os.makedirs(IMG_DIR, exist_ok=True)

df = pd.read_csv(MATRIX_PATH, index_col=0)
feature_cols = [c for c in df.columns if c != "resistant"]
target = "resistant"

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120

print("=" * 70)
print("STEP 7: EDA VISUALIZATIONS")
print("=" * 70)

# -----------------------------------------------------------
# Plot 1: Class balance bar chart
# -----------------------------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(6, 5))
counts = df[target].value_counts().sort_index()
labels = ["Susceptible (0)", "Resistant (1)"]
colors = ["#7A77AB", "#F7B846"]
bars = ax.bar(labels, counts.values, color=colors, edgecolor="black")
ax.set_ylabel("Number of strains")
ax.set_title("Trimethoprim: Class Balance (n=700)")
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width()/2, v + 8, str(v), ha="center", fontweight="bold")
ax.set_ylim(0, max(counts.values) * 1.15)
p1 = os.path.join(IMG_DIR, "01_class_balance.png")
plt.tight_layout(); plt.savefig(p1); plt.close()
print(f"[1] Saved {p1}  -> Susceptible:{counts.get(0,0)}, Resistant:{counts.get(1,0)}")

# -----------------------------------------------------------
# Plot 2: Variant frequency histogram
# -----------------------------------------------------------
freq = df[feature_cols].mean().sort_values(ascending=False)
fig, ax = plt.subplots(1, 1, figsize=(7, 5))
ax.bar(range(len(freq)), freq.values * 100, color="#484B50", edgecolor="black")
ax.set_xlabel("Variant (sorted by frequency, descending)")
ax.set_ylabel("Alt allele frequency (%)")
ax.set_title("Variant Frequency Across 700 Strains")
ax.set_xticks(range(len(freq)))
ax.set_xticklabels([c.split(":")[1] for c in freq.index], rotation=45, ha="right")
for i, v in enumerate(freq.values):
    ax.text(i, v*100 + 0.5, f"{v*100:.1f}", ha="center", fontsize=8)
p2 = os.path.join(IMG_DIR, "02_variant_frequency.png")
plt.tight_layout(); plt.savefig(p2); plt.close()
print(f"[2] Saved {p2}  -> top variant freq: {freq.iloc[0]*100:.1f}%")

# -----------------------------------------------------------
# Plot 3: Number of variants per strain (histogram)
# -----------------------------------------------------------
var_per_strain = df[feature_cols].sum(axis=1)
fig, ax = plt.subplots(1, 1, figsize=(6, 5))
ax.hist(var_per_strain, bins=range(0, int(var_per_strain.max())+2), 
        color="#7A77AB", edgecolor="black", alpha=0.8)
ax.set_xlabel("Number of resistance variants carried per strain")
ax.set_ylabel("Number of strains")
ax.set_title("Variant Count per Strain")
ax.axvline(var_per_strain.mean(), color="red", linestyle="--",
           label=f"mean = {var_per_strain.mean():.2f}")
ax.legend()
p3 = os.path.join(IMG_DIR, "03_variants_per_strain.png")
plt.tight_layout(); plt.savefig(p3); plt.close()
print(f"[3] Saved {p3}  -> mean variants/strain: {var_per_strain.mean():.2f}")

# -----------------------------------------------------------
# Plot 4: Missing value summary (before fillna) - shown as bar
# We already filled missing with 0, but report original missingness.
# Show per-variant missingness from the raw parse was 74-100%.
fig, ax = plt.subplots(1, 1, figsize=(6, 5))
ax.text(0.5, 0.5, "All 144 raw variants had 74-100% missing genotype calls.\n"
                  "Missing values were treated as 0 (reference allele)\n"
                  "because the VCF stores only variant sites.\n\nAfter cleaning: 0% missing.",
        ha="center", va="center", fontsize=12, 
        bbox=dict(boxstyle="round", facecolor="#EBEDE8", edgecolor="#484B50"))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.set_title("Missing Value Summary")
p4 = os.path.join(IMG_DIR, "04_missing_summary.png")
plt.tight_layout(); plt.savefig(p4); plt.close()
print(f"[4] Saved {p4}")

# -----------------------------------------------------------
# Plot 5: Correlation heatmap of most frequent variants
# -----------------------------------------------------------
top_n = min(10, len(feature_cols))
top_cols = freq.head(top_n).index.tolist()
corr = df[top_cols].corr()
fig, ax = plt.subplots(1, 1, figsize=(7, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            square=True, cbar_kws={"shrink": 0.7}, ax=ax,
            xticklabels=[c.split(":")[1] for c in top_cols],
            yticklabels=[c.split(":")[1] for c in top_cols])
ax.set_title(f"Correlation Heatmap: Top {top_n} Variants")
p5 = os.path.join(IMG_DIR, "05_correlation_heatmap.png")
plt.tight_layout(); plt.savefig(p5); plt.close()
print(f"[5] Saved {p5}")

# -----------------------------------------------------------
# Plot 6: Variant count comparison Resistant vs Susceptible (boxplot)
# -----------------------------------------------------------
df_plot = df.copy()
df_plot["variant_count"] = var_per_strain
df_plot["phenotype"] = df_plot[target].map({0: "Susceptible", 1: "Resistant"})
fig, ax = plt.subplots(1, 1, figsize=(6, 5))
sns.boxplot(data=df_plot, x="phenotype", y="variant_count",
            palette=["#7A77AB", "#F7B846"], ax=ax)
sns.stripplot(data=df_plot, x="phenotype", y="variant_count",
              color="black", size=2, alpha=0.4, ax=ax)
ax.set_xlabel("Phenotype")
ax.set_ylabel("Number of resistance variants")
ax.set_title("Variant Count: Resistant vs Susceptible")
p6 = os.path.join(IMG_DIR, "06_variant_count_by_phenotype.png")
plt.tight_layout(); plt.savefig(p6); plt.close()
print(f"[6] Saved {p6}")
# Print stats
for ph in ["Susceptible", "Resistant"]:
    sub = df_plot[df_plot["phenotype"] == ph]["variant_count"]
    print(f"    {ph}: mean={sub.mean():.2f}, median={sub.median():.1f}")

# -----------------------------------------------------------
# Plot 7: Top variants by class (frequency in Resistant vs Susceptible)
# -----------------------------------------------------------
res_freq = df[df[target] == 1][feature_cols].mean()
sus_freq = df[df[target] == 0][feature_cols].mean()
comp = pd.DataFrame({"Resistant": res_freq, "Susceptible": sus_freq})
comp["diff"] = comp["Resistant"] - comp["Susceptible"]
comp = comp.sort_values("diff", ascending=False)

top7 = comp.head(7)
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
x = np.arange(len(top7))
width = 0.35
ax.bar(x - width/2, top7["Susceptible"]*100, width, label="Susceptible",
       color="#7A77AB", edgecolor="black")
ax.bar(x + width/2, top7["Resistant"]*100, width, label="Resistant",
       color="#F7B846", edgecolor="black")
ax.set_xticks(x)
ax.set_xticklabels([c.split(":")[1] for c in top7.index], rotation=45, ha="right")
ax.set_ylabel("Alt allele frequency (%)")
ax.set_title("Top Variants: Frequency in Resistant vs Susceptible Strains")
ax.legend()
p7 = os.path.join(IMG_DIR, "07_top_variants_by_class.png")
plt.tight_layout(); plt.savefig(p7); plt.close()
print(f"[7] Saved {p7}")
print("    Top variant by resistance association:", comp.index[0].split(":")[1],
      f"(diff={comp['diff'].iloc[0]*100:.1f}%)")

# -----------------------------------------------------------
# Summary statistics
# -----------------------------------------------------------
print("\n" + "=" * 70)
print("EDA SUMMARY STATISTICS")
print("=" * 70)
print(f"Strains: {len(df):,}  |  Variants: {len(feature_cols)}  |  Target: trimethoprim")
print(f"Class balance: {counts.get(0,0)} Susceptible / {counts.get(1,0)} Resistant "
      f"({counts.get(1,0)/len(df)*100:.1f}% resistant)")
print(f"Mean variants per strain: {var_per_strain.mean():.2f} "
      f"(Resistant: {df_plot[df_plot['phenotype']=='Resistant']['variant_count'].mean():.2f}, "
      f"Susceptible: {df_plot[df_plot['phenotype']=='Susceptible']['variant_count'].mean():.2f})")
print(f"\nVariant frequencies (descending):")
for c, v in freq.items():
    print(f"   {c.split(':')[1]}: {v*100:.2f}%")
print(f"\nTop variant-resistance associations (diff = Resistant freq - Susceptible freq):")
print(comp.head(7).round(4).to_string())
print(f"\nAll 7 plots saved to: {os.path.abspath(IMG_DIR)}/")
