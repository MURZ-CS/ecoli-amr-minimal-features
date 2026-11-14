import pandas as pd

path = r"data\ecoli_7000_amr\dataset_analysis\data\dataset_analysis\BVBRC_genome_amr_May31.csv"
df = pd.read_csv(path)

print("=" * 60)
print("FOCUSED INSPECTION: key columns")
print("=" * 60)

print("\n--- Genome Name ---")
print("dtype:", df["Genome Name"].dtype)
print("non-null:", df["Genome Name"].notna().sum(), "of", len(df))
print("unique strains:", df["Genome Name"].nunique())
print("sample:", df["Genome Name"].dropna().unique()[:8])

print("\n--- Antibiotic ---")
print("dtype:", df["Antibiotic"].dtype)
print("non-null:", df["Antibiotic"].notna().sum(), "of", len(df))
print("unique antibiotics:", df["Antibiotic"].nunique())
ant_counts = df["Antibiotic"].value_counts(dropna=False)
print("\nTop 30 antibiotics by row count:")
print(ant_counts.head(30).to_string())

print("\n--- Resistant Phenotype ---")
print("dtype:", df["Resistant Phenotype"].dtype)
print("non-null:", df["Resistant Phenotype"].notna().sum(), "of", len(df))
phen_counts = df["Resistant Phenotype"].value_counts(dropna=False)
print("\nPhenotype value counts:")
print(phen_counts.to_string())

print("\n--- Genome ID ---")
print("dtype:", df["Genome ID"].dtype)
print("non-null:", df["Genome ID"].notna().sum(), "of", len(df))
print("unique Genome ID:", df["Genome ID"].nunique())

print("\n--- Rows with non-null Resistant Phenotype per antibiotic (top 20) ---")
sub = df[df["Resistant Phenotype"].notna()]
print(sub["Antibiotic"].value_counts().head(20).to_string())

print("\n--- Taxon ID unique ---")
print(df["Taxon ID"].unique())

print("\n--- Evidence unique ---")
print(df["Evidence"].unique())

print("\n--- Source unique ---")
print(df["Source"].dropna().unique())
