import pandas as pd
import scipy.sparse as sp
import os

base = r"C:\Users\Muneeb Ur Rehman\Desktop\Semester 7\ecoli-amr-minimal-features\data\processed"

# Check features_clean.csv
f = pd.read_csv(os.path.join(base, "features_clean.csv"))
print("features_clean.csv columns:", list(f.columns))
print("features_clean.csv shape:", f.shape)
print(f.head(3).to_string())
print()

# Check labels.csv
l = pd.read_csv(os.path.join(base, "labels.csv"))
print("labels.csv columns:", list(l.columns))
print("labels.csv shape:", l.shape)
print(l.head(3).to_string())
print()

# Check samples.csv
s = pd.read_csv(os.path.join(base, "samples.csv"))
print("samples.csv columns:", list(s.columns))
print("samples.csv shape:", s.shape)
print(s.head(3).to_string())
print()

# Check strain_outlier_flags.csv
o = pd.read_csv(os.path.join(base, "strain_outlier_flags.csv"))
print("strain_outlier_flags.csv columns:", list(o.columns))
print(o.head(3).to_string())
print()

# Check feature_groups.csv
g = pd.read_csv(os.path.join(base, "feature_groups.csv"))
print("feature_groups.csv columns:", list(g.columns))
print(g.head(3).to_string())
print()

# Check X_clean.npz
X = sp.load_npz(os.path.join(base, "X_clean.npz"))
print("X_clean.npz shape:", X.shape)
print("X_clean.npz nnz:", X.nnz)
print("X_clean.npz dtype:", X.dtype)
print()

# Check known variants exist in features_clean.csv
known = ["LMHECDEF_04343:248", "LMHECDEF_04343:259", "LMHECDEF_01124:239"]
for v in known:
    m = f[f["variant_id"] == v]
    if len(m) > 0:
        row = m.iloc[0]
        print(v + ": FOUND - gene=" + str(row["gene"]) + ", protein_change=" + str(row["protein_change"]) + ", alt=" + str(row["alt"]))
    else:
        print(v + ": NOT FOUND")
