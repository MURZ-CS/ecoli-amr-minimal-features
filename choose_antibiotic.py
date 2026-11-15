import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================================================
# STEP 3: CHOOSE ONE ANTIBIOTIC
# ============================================================

LABELS_PATH = r"data\processed\amr_labels_clean.csv"
IMG_DIR = r"images"
os.makedirs(IMG_DIR, exist_ok=True)

df = pd.read_csv(LABELS_PATH)

print("=" * 70)
print("STEP 3: CHOOSE ONE ANTIBIOTIC")
print("=" * 70)

# --- Count labeled strains per antibiotic ---
ab_stats = df.groupby(["Antibiotic", "Resistant Phenotype"]).size().unstack(fill_value=0)
ab_stats["total"] = ab_stats.sum(axis=1)
ab_stats["resistant_rate"] = (ab_stats.get("Resistant", 0) / ab_stats["total"]).round(3)
ab_stats = ab_stats.sort_values("total", ascending=False)

print(f"\nTotal antibiotics with labels: {len(ab_stats)}")
print(f"\nTop 20 antibiotics by number of labeled strains:")
print(ab_stats.head(20).to_string())

# --- Balance score: how close to 50/50 ---
ab_stats["balance"] = (1 - abs(ab_stats["resistant_rate"] - 0.5) * 2).round(3)
print(f"\nTop 10 most balanced (balance score closer to 1 = more balanced):")
print(ab_stats.sort_values("balance", ascending=False)[["total", "resistant_rate", "balance"]].head(10).to_string())

# --- CHOICE ---
PRIMARY = "trimethoprim"
BACKUP = "trimethoprim/sulfamethoxazole"

print(f"\n>>> PRIMARY CHOICE: {PRIMARY}")
print(f">>> BACKUP CHOICE: {BACKUP}")

sub_p = ab_stats.loc[PRIMARY]
sub_b = ab_stats.loc[BACKUP]
print(f"\nPrimary ({PRIMARY}): {int(sub_p['total'])} strains, "
      f"{int(sub_p.get('Resistant', 0))} resistant ({sub_p['resistant_rate']*100:.1f}%), "
      f"{int(sub_p.get('Susceptible', 0))} susceptible")
print(f"Backup ({BACKUP}): {int(sub_b['total'])} strains, "
      f"{int(sub_b.get('Resistant', 0))} resistant ({sub_b['resistant_rate']*100:.1f}%), "
      f"{int(sub_b.get('Susceptible', 0))} susceptible")

# --- Justification ---
print("\nJustification:")
print(f"- {PRIMARY} has the most balanced resistant/susceptible split "
      f"({sub_p['resistant_rate']*100:.1f}% resistant), which is ideal for a first classification model")
print(f"- {BACKUP} has more labeled strains ({int(sub_b['total'])}) but a more imbalanced split "
      f"({sub_b['resistant_rate']*100:.1f}% resistant), so it's the backup")
print("- Balance matters because highly imbalanced targets (e.g. meropenem at 1.6%) make it hard "
      "for a model to learn the minority class without class weights")

# --- Plot: rows per antibiotic + resistant rate ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

top20 = ab_stats.head(20).iloc[::-1]  # reverse for horizontal bar

axes[0].barh(top20.index, top20["total"], color="#484B50")
axes[0].set_xlabel("Number of labeled strains")
axes[0].set_title("Top 20 antibiotics by labeled strain count")
axes[0].axvline(ab_stats["total"].mean(), color="red", linestyle="--",
                label=f"mean = {ab_stats['total'].mean():.0f}")
axes[0].legend()

axes[1].barh(top20.index, top20["resistant_rate"] * 100, color="#7A77AB")
axes[1].set_xlabel("Resistant rate (%)")
axes[1].set_title("Resistant rate for top 20 antibiotics")
axes[1].axvline(50, color="red", linestyle="--", label="50% (perfect balance)")
axes[1].legend()

plt.tight_layout()
plot_path = os.path.join(IMG_DIR, "antibiotic_selection.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"\nSaved plot: {plot_path}")

# --- Plot: primary antibiotic class balance ---
fig, ax = plt.subplots(1, 1, figsize=(6, 5))
counts = [int(sub_p.get("Susceptible", 0)), int(sub_p.get("Resistant", 0))]
labels = ["Susceptible", "Resistant"]
colors = ["#7A77AB", "#F7B846"]
ax.bar(labels, counts, color=colors)
ax.set_ylabel("Number of strains")
ax.set_title(f"{PRIMARY} class balance\n({counts[0]} susceptible / {counts[1]} resistant)")
for i, v in enumerate(counts):
    ax.text(i, v + max(counts)*0.01, str(v), ha="center", fontweight="bold")
plt.tight_layout()
plot_path2 = os.path.join(IMG_DIR, "trimethoprim_class_balance.png")
plt.savefig(plot_path2, dpi=150, bbox_inches="tight")
print(f"Saved plot: {plot_path2}")

# Save the chosen antibiotic label subset for next step
primary_subset = df[df["Antibiotic"] == PRIMARY][["Genome Name", "Resistant Phenotype"]].copy()
primary_subset.to_csv(os.path.join(r"data\processed", "trimethoprim_labels.csv"), index=False)
print(f"\nSaved primary labels to data\\processed\\trimethoprim_labels.csv "
      f"({len(primary_subset)} strains)")

print("\nDone.")
