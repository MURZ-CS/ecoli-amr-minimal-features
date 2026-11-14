import nbformat as nbf
from nbclient import NotebookClient
import os

REPO_ROOT = r"C:\Users\Muneeb Ur Rehman\Desktop\Semester 7\ecoli-amr-minimal-features"
os.chdir(REPO_ROOT)

for nb_name in ["01_cleaning.ipynb", "02_eda.ipynb", "03_preprocessing.ipynb"]:
    nb_path = os.path.join(REPO_ROOT, "notebooks", nb_name)
    print(f"Executing {nb_name} ...")
    with open(nb_path, encoding="utf-8") as f:
        nb = nbf.read(f, as_version=4)
    client = NotebookClient(nb, cwd=REPO_ROOT, timeout=600, kernel_name="ecoli_amr_venv")
    client.execute()
    nbf.write(nb, nb_path)
    print(f"  Done: {nb_name}")

print("All notebooks executed with outputs embedded.")
