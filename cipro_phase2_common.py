"""
Shared helpers for the ciprofloxacin Phase 2 scripts.

Loads the Phase D output (X_clean.npz: 5,946 strains x 15,346 variant columns),
binarises it, and provides the stratified split, the known-mutation columns and
the metric helper used by cipro_phase2_baseline.py and
cipro_phase2_minimal_features.py.

Run the scripts from the repository root so the relative paths resolve.
"""

import os
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

# requirements.txt is unpinned, so keep penalty="l1" (works on old and new scikit-learn)
# and silence the deprecation notices that scikit-learn >= 1.8 emits for it.
warnings.filterwarnings("ignore", message=".*penalty.*", category=FutureWarning)
warnings.filterwarnings("ignore", message="Inconsistent values: penalty", category=UserWarning)

PROC = os.path.join("data", "processed")
IMAGES = "images"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Known fluoroquinolone-resistance substitutions: name -> (variant_id, ALT allele).
# variant_id is "<contig>:<position>"; the ALT allele disambiguates multi-allelic sites.
KNOWN_SITES = {
    "gyrA S83L": ("LMHECDEF_04343:248", "T"),
    "gyrA D87N": ("LMHECDEF_04343:259", "A"),
    "parC S80I": ("LMHECDEF_01124:239", "T"),
}


def load_cipro_data():
    """Return (X, y, features) for the cleaned ciprofloxacin matrix.

    X is a binary float32 CSR matrix (strain carries the ALT allele or not).
    X_clean.npz stores the ALT allele index (1..n) for multi-allelic sites, so the
    values are collapsed to 0/1 here. y is 1 for resistant, 0 for susceptible.
    """
    X = sp.load_npz(os.path.join(PROC, "X_clean.npz")).tocsr()
    X.data[:] = 1
    X = X.astype(np.float32)

    features = pd.read_csv(os.path.join(PROC, "features_clean.csv"), low_memory=False)
    samples = pd.read_csv(os.path.join(PROC, "samples_clean.csv"))
    labels = pd.read_csv(os.path.join(PROC, "labels_clean.csv"))

    if not samples["strain_id"].equals(labels["strain_id"]):
        raise ValueError("samples_clean.csv and labels_clean.csv are not in the same order")
    if X.shape != (len(samples), len(features)):
        raise ValueError(
            f"X_clean shape {X.shape} does not match {len(samples)} samples x {len(features)} features"
        )

    y = labels["resistant"].to_numpy()
    return X, y, features


def stratified_split(y):
    """80/20 stratified split of strain row indices (fixed seed)."""
    idx = np.arange(len(y))
    idx_train, idx_test = train_test_split(
        idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return idx_train, idx_test


def known_site_columns(features):
    """Map each known mutation name to its column index in X_clean."""
    cols = {}
    for name, (variant_id, alt) in KNOWN_SITES.items():
        hits = features.index[(features["variant_id"] == variant_id) & (features["alt"] == alt)]
        if len(hits) != 1:
            raise ValueError(f"{name}: expected 1 column for {variant_id} ALT={alt}, found {len(hits)}")
        cols[name] = int(hits[0])
    return cols


def score(y_true, y_pred, y_score=None):
    """F1 / precision / recall (positive class = resistant) and optional ROC-AUC."""
    return {
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score) if y_score is not None else np.nan,
    }


def feature_label(features, col):
    """Readable label for a column: variant id plus gene/protein change when annotated."""
    row = features.iloc[col]
    label = f"{row['variant_id']}>{row['alt']}"
    if pd.notna(row.get("gene")) and pd.notna(row.get("protein_change")):
        label += f" ({row['gene']} {row['protein_change']})"
    return label
