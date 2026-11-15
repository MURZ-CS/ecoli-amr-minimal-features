import scipy.sparse as sp
import numpy as np
import pandas as pd
from pathlib import Path

P = Path('data/processed')
X = sp.load_npz(P / 'X_clean.npz')
feats = pd.read_csv(P / 'features_clean.csv')
labels = pd.read_csv(P / 'labels.csv')

y = labels['resistant'].values
n_res = int(y.sum())
n_sus = int(len(y) - n_res)

X_csc = X.tocsc()

targets = [
    ('gyrA S83L', 'LMHECDEF_04343:248', 'T'),
    ('gyrA D87N', 'LMHECDEF_04343:259', 'A'),
    ('parC S80I', 'LMHECDEF_01124:239', 'T'),
]

carrier_arrays = {}
for name, vid, alt in targets:
    mask = (feats['variant_id'] == vid) & (feats['alt'] == alt)
    hits = feats[mask]
    iloc_pos = feats.index.get_loc(hits.index[0])
    col_data = X_csc[:, iloc_pos].toarray().ravel()
    carrier_arrays[name] = col_data > 0

s83l = carrier_arrays['gyrA S83L']
d87n = carrier_arrays['gyrA D87N']
s80i = carrier_arrays['parC S80I']

r_mask = y == 1
s_mask = y == 0

# Multi-mutation combos in resistant
at_least_2_res = ((s83l & d87n) | (s83l & s80i) | (d87n & s80i)) & r_mask
all_3_res = (s83l & d87n & s80i) & r_mask
print(f'Resistant with >= 2 of the 3 mutations: {at_least_2_res.sum()}/{n_res} = {100*at_least_2_res.sum()/n_res:.1f}%')
print(f'Resistant with all 3 mutations: {all_3_res.sum()}/{n_res} = {100*all_3_res.sum()/n_res:.1f}%')

# Multi-mutation combos in susceptible
at_least_2_sus = ((s83l & d87n) | (s83l & s80i) | (d87n & s80i)) & s_mask
all_3_sus = (s83l & d87n & s80i) & s_mask
print(f'Susceptible with >= 2 of the 3 mutations: {at_least_2_sus.sum()}/{n_sus} = {100*at_least_2_sus.sum()/n_sus:.2f}%')
print(f'Susceptible with all 3 mutations: {all_3_sus.sum()}/{n_sus} = {100*all_3_sus.sum()/n_sus:.2f}%')

# S83L alone vs with another
s83l_only_sus = (s83l & ~d87n & ~s80i) & s_mask
print(f'\nSusceptible with ONLY S83L (not D87N, not S80I): {s83l_only_sus.sum()}/{n_sus} = {100*s83l_only_sus.sum()/n_sus:.1f}%')

# Check missing phenotype file
miss = pd.read_csv(P / 'amr_labels_missing_phenotype.csv')
print(f'\namr_labels_missing_phenotype.csv rows: {len(miss)}')
print(f'columns: {list(miss.columns)}')
# Find rows with MIC
if 'Measurement Value' in miss.columns:
    has_mic = miss['Measurement Value'].notna()
    print(f'Rows with non-null Measurement Value: {has_mic.sum()}')
elif 'mic_value' in miss.columns:
    has_mic = miss['mic_value'].notna()
    print(f'Rows with non-null mic_value: {has_mic.sum()}')
else:
    print('MIC column not found, available:', [c for c in miss.columns if 'mic' in c.lower() or 'measure' in c.lower()])

# Attrition logs
print('\n--- Attrition log ---')
atr = pd.read_csv(P / 'attrition_log.csv')
print(atr.to_string())

print('\n--- Phase D attrition ---')
try:
    atr_d = pd.read_csv(P / 'attrition_log_phase_d.csv')
    print(atr_d.to_string())
except FileNotFoundError:
    print('attrition_log_phase_d.csv not found')
    # Check what files exist
    for f in P.iterdir():
        if 'attrition' in f.name.lower():
            print(f'  Found: {f.name}')
