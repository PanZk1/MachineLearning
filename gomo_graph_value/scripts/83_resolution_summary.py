"""Summarise 82_resolution: relative graph gain g = (MAE_identity - MAE_true) / MAE_identity per dataset x sampling interval.
Gain is reported at 1 step ahead, at 60 min wall clock and over all 12 steps; mean +- std of seed-paired gains.
Usage: 83_resolution_summary.py -> results/83_resolution_summary_v2.json"""
import json, glob, numpy as np
from collections import defaultdict
P = '/home/pzhou27/project/ML_task'; R = defaultdict(dict)
for f in glob.glob(f'{P}/results/resolution_v2/*.json'):
    d = json.load(open(f))
    if d.get('resid'): continue  # RESID=1 runs store graph='true' etc. too; this summary is about plain models
    R[(d['ds'], d['dt'], d['graph'])][d['seed']] = d['test']
out = {}
print(f'{"dataset":8s} {"dt":>3s} {"MAE id":>8s} {"MAE true":>8s}  ' + '  '.join(f'{"gain " + k:>18s}' for k in ['@1', '@60', 'all']) + '  seeds')
for ds in ['PEMS04', 'PEMS08', 'gomo']:
    for dt in [5, 15, 30, 60]:
        a, b = R.get((ds, dt, 'identity'), {}), R.get((ds, dt, 'true'), {}); s = sorted(set(a) & set(b))
        if not s: continue
        row = {'seeds': len(s), 'MAE_id': float(np.mean([a[i]['MAE@1'] for i in s])), 'MAE_true': float(np.mean([b[i]['MAE@1'] for i in s]))}
        for k, m in [('@1', 'MAE@1'), ('@60', 'MAE@60'), ('all', 'MAE_all')]:
            if m not in a[s[0]]: row[k] = None; continue
            g = [(a[i][m] - b[i][m]) / a[i][m] for i in s]; row[k] = (float(np.mean(g)), float(np.std(g)))
        out[f'{ds}|{dt}'] = row
        print(f'{ds:8s} {dt:3d} {row["MAE_id"]:8.2f} {row["MAE_true"]:8.2f}  ' +
              '  '.join(f'{100 * row[k][0]:8.2f}%+-{100 * row[k][1]:5.2f}' if row[k] else f'{"-":>18s}' for k in ['@1', '@60', 'all']) + f'  {len(s)}')
json.dump(out, open(f'{P}/results/83_resolution_summary_v2.json', 'w'), indent=1)
