import json

nb = json.load(open('notebooks/06_scaling_and_insights.ipynb'))
for i, cell in enumerate(nb['cells']):
    src = ''.join(cell['source'])
    if 'claimed' in src.lower() or 'verification' in src.lower() or 'verify' in src.lower():
        ct = cell['cell_type']
        print(f'Cell {i} ({ct}):')
        print(src[:1200])
        print('---')

