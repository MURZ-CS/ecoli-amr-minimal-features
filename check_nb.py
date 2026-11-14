import json
with open("C:/Users/Muneeb Ur Rehman/Desktop/Semester 7/ecoli-amr-minimal-features/notebooks/06_eda.ipynb", "r") as f:
    nb = json.load(f)
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        src = "".join(cell["source"])
        if "n_strains" in src or "X.shape" in src:
            print(f"=== Cell {i} (code) ===")
            print(src[:2000])
            print("...")
            print(src[-500:])
            print()
