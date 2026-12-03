"""Regression check: stdata.py reproduces, bit for bit, the inline data code the forecasting scripts had before the
2026-12-02 refactor (snapshots in scratch/pre_refactor/): 82 data + calendar block for every dataset x DT of the study,
85's STID day-of-week index, and 95's un-aggregated GO-MO arrays. Usage: python scripts/check_stdata.py (CPU, ~1 min)."""
import sys, os, numpy as np, pandas as pd, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stdata
P = stdata.P; OLD = f'{P}/scratch/pre_refactor'
L82 = open(f'{OLD}/82_resolution.py').read().splitlines()
blk = '\n'.join(L82[30:40]) + '\n' + '\n'.join(L82[48:69])  # data load/aggregate .. windows (82 lines 31-40, 49-69)
L85 = open(f'{OLD}/85_model_zoo.py').read().splitlines(); dow85 = [l for l in L85 if l.startswith('dow0 =')][0]
grid = [(d, t) for d in ['PEMS04', 'PEMS08'] for t in [5, 15, 30, 60]] + [('gomo', t) for t in [15, 30, 60]] + \
       [('gomo_h1_urb', 15), ('gomo_h1_hwy_q06', 15)]
for DS, DT in grid:
    ns = {'np': np, 'pd': pd, 'json': json, 'P': P, 'DS': DS, 'DT': DT}; exec(blk, ns); exec(dow85, ns)
    D = stdata.load(DS, DT); PROF, Rres, rsd, PEAK, dow = stdata.calendar_profile(DS, D.V, DT, D.TR, D.S)
    pairs = {'V': (D.V, ns['V']), 'W': (D.W, ns['W']), 'data': (D.data, ns['data']), 'itr': (D.itr, ns['itr']),
             'iva': (D.iva, ns['iva']), 'ite': (D.ite, ns['ite']), 'PROF': (PROF, ns['PROF']), 'Rres': (Rres, ns['Rres']),
             'rsd': (rsd, ns['rsd']), 'PEAK': (PEAK, ns['PEAK']), 'dow(STID)': (dow, ns['dow'])}
    bad = [k for k, (a, b) in pairs.items() if not (a.shape == b.shape and np.array_equal(a, b))]
    assert (D.TR, D.VA, D.T, D.N) == (ns['TR'], ns['VA'], ns['T'], ns['N'])
    print(f'{DS:16s} dt{DT:<3d} T={D.T:6d} N={D.N:4d} ', 'OK' if not bad else f'MISMATCH {bad}'); assert not bad
# 95 used the raw 15-min GO-MO array without the aggregation step
V95 = np.load(f'{P}/data/gomo/slice_h1_c500_dense/flow.npy').astype(np.float32); D = stdata.load('gomo', 15)
assert np.array_equal(V95, D.V), '95: aggregation at DT=BASE changes the raw array'; print('95 raw array             OK')
print('all identical')
