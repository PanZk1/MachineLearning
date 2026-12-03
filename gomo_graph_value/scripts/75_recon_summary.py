"""Summarise the broken-sensor reconstruction ablation (73_recon.sh runs of 72 TARGET=recon) + 74 baselines.
Table 1: MAE on masked sensors, mean +- std over seeds, per variant x mask rate (true graph / no graph).
Table 2: graph-variant sensitivity to graph errors (del / rev / mix at 20%).
Table 3: per-node-class MAE at mask rate 0.3 (pass-through / junction / boundary; motorway-trunk / primary / minor).
Usage: 75_recon_summary.py [TAG] -> results/75_recon_summary_TAG.json (+ printed tables)"""
import sys, json, glob, re, numpy as np
from collections import defaultdict
P = '/home/pzhou27/project/ML_task'; TAG = sys.argv[1] if len(sys.argv) > 1 else 'h1_c500_dense'
R = f'{P}/results/cpiri_graph'
runs = defaultdict(dict); pern = defaultdict(dict)
for f in glob.glob(f'{R}/{TAG}__recon_*__s[0-9]__nodemiss.json'):
    m = re.match(rf'.*/{TAG}__recon_(.+)__s(\d)__nodemiss.json', f); v, s = m.group(1), int(m.group(2))
    runs[v][s] = json.load(open(f))['res']
    pf = f.replace('__nodemiss.json', '__pernode.npz')
    try: pern[v][s] = dict(np.load(pf))
    except FileNotFoundError: pass
ORDER = ['none', 'id', 'geo', 'data', 'graphonly', 'graph', 'all', 'geo_id', 'graph_id', 'all_id', 'graph_aug', 'all_aug']
DESC = {'none': 'nothing (others\' data only)', 'id': 'sensor identity', 'geo': 'geometry, no graph',
        'data': 'historical correlation, no geo/graph', 'graphonly': 'true graph, no geometry', 'graph': 'geometry + true graph',
        'all': 'geometry + graph + data', 'geo_id': 'geometry + identity', 'graph_id': 'geometry + graph + identity',
        'all_id': 'geometry + graph + data + identity', 'graph_aug': 'graph, trained w/ corrupted graphs', 'all_aug': 'all, trained w/ corrupted graphs'}
RATES = ['0.1', '0.3', '0.5']
clean = lambda r, rate: r.get(f'{rate}|clean', r.get(f'{rate}|nograph'))
out = {'tag': TAG, 'table1': {}, 'table2': {}, 'table3': {}}
print(f'\nTable 1  MAE on masked sensors (veh/h), true graph; mean +- std over seeds   [{TAG}]')
print(f'{"variant":10s} {"knows about the masked sensor":38s} ' + ' '.join(f'{"rate " + r:>14s}' for r in RATES) + '  seeds')
for v in [v for v in ORDER if v in runs] + sorted(set(runs) - set(ORDER)):
    row = {}
    for rate in RATES:
        xs = [clean(runs[v][s], rate)['MAE_miss'] for s in runs[v] if clean(runs[v][s], rate)]
        row[rate] = (float(np.mean(xs)), float(np.std(xs)))
    out['table1'][v] = row
    print(f'{v:10s} {DESC.get(v, ""):38s} ' + ' '.join(f'{row[r][0]:8.2f}+-{row[r][1]:4.2f}' for r in RATES) + f'  {len(runs[v])}')
try:
    B = json.load(open(f'{R}/{TAG}__recon_baselines.json')); out['baselines'] = B
    print('\nnon-learned baselines (same masks):')
    for k in ['global_tow', 'HA', 'nbr_graph', 'knn_euclid', 'nbr_graph_sc', 'knn_euclid_sc']:
        print(f'  {k:14s} ' + ' '.join(f'{B[r][k]:14.2f}' for r in RATES))
except FileNotFoundError: pass

print('\nTable 2  graph errors at test time (mask rate 0.3): MAE on masked sensors')
for v in [v for v in ORDER if v in runs]:
    s0 = next(iter(runs[v].values()))
    if '0.3|del:0.2' not in s0: continue
    row = {c: float(np.mean([runs[v][s][f'0.3|{c}']['MAE_miss'] for s in runs[v]])) for c in ['clean', 'del:0.2', 'rev:0.2', 'mix:0.2']}
    out['table2'][v] = row; print(f'  {v:10s} ' + '  '.join(f'{c}={x:7.2f}' for c, x in row.items()))

# node classes from the true graph + matched road class
g = np.load(f'{P}/data/gomo/slice_{TAG}/graph.npz'); A = g['A']; o, i = A.sum(1), A.sum(0)
cls = {'pass-through (in=out=1)': (o == 1) & (i == 1), 'junction (in or out >=2)': ((o >= 2) | (i >= 2)) & (o > 0) & (i > 0),
       'boundary (source/sink)': (o == 0) | (i == 0)}
try:
    import pandas as pd
    M = pd.read_csv(f'{P}/data/gomo/sensor_to_rng.csv').set_index('sensor_id').reindex(g['ids'])
    hw = M.highway.astype(str).values
    cls['motorway/trunk'] = np.isin(hw, ['motorway', 'motorway_link', 'trunk', 'trunk_link'])
    cls['primary'] = np.isin(hw, ['primary', 'primary_link'])
    cls['secondary/tertiary'] = np.isin(hw, ['secondary', 'secondary_link', 'tertiary', 'tertiary_link'])
except Exception as e: print('road class unavailable:', e)
key = '0.3|clean'
print(f'\nTable 3  MAE on masked sensors by node class (rate 0.3, true graph; node-weighted)')
vs = [v for v in ORDER if v in pern]
print(f'{"class":28s} {"n":>4s} ' + ' '.join(f'{v:>9s}' for v in vs))
for c, m in cls.items():
    row = {}
    for v in vs:
        k = key if key in next(iter(pern[v].values())) else '0.3|nograph'
        row[v] = float(np.mean([pern[v][s][k][m & (pern[v][s][f'n|{k}'] > 0)].mean() for s in pern[v]]))
    out['table3'][c] = {'n': int(m.sum()), **row}
    print(f'{c:28s} {int(m.sum()):4d} ' + ' '.join(f'{row[v]:9.2f}' for v in vs))
json.dump(out, open(f'{P}/results/75_recon_summary_{TAG}.json', 'w'), indent=1)
