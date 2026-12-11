"""Real sensor outages in GO-MO (Madrid) 2024, Jan-Jun (= the h1_c500_dense slice period), and a bank of real outage
masks for missing-input forecasting (108 / 72 MASK=real).
A 15-min reading is GOOD iff a row exists, err==0, (interp & 4)==0 and flow>=0 (exactly the rule of 33_gomo_slice.py);
everything else is MISSING.
Populations:
  all      : every sensor with >=1 good reading in the period
  inservice: monthly good fraction >= 0.6 in every month (the slice's eligibility rule) -> comparable to slice sensors
  slice    : the 500 sensors of h1_c500_dense
Mask bank: donors = in-service sensors NOT in the slice, split 50/50 into train / test donors (seeded). Their missing
pattern is time-aligned with the slice (same 15-min steps), so city-wide simultaneous outages are preserved.
Usage: 107_missing_stats.py [TAG=h1_c500_dense] -> results/107_missing_stats.json,
       data/gomo/slice_TAG/realmask_bank.npz (bad_tr (T,Ntr) bool, bad_te (T,Nte) bool, ids_tr, ids_te, bad_slice (T,N))"""
import sys, json, numpy as np, pandas as pd, pyarrow.dataset as ds
P = '/home/pzhou27/project/ML_task'; TAG = sys.argv[1] if len(sys.argv) > 1 else 'h1_c500_dense'
S = f'{P}/data/gomo/slice_{TAG}'; meta = json.load(open(f'{S}/meta.json'))
YEAR, M0, M1 = meta['year'], meta['m0'], meta['m1']
t0 = (pd.Timestamp(f'{YEAR}-{M0:02d}-01') - pd.Timestamp(f'{YEAR}-01-01')) // pd.Timedelta('15min')
t1 = (pd.Timestamp(f'{YEAR}-{M1:02d}-01') + pd.offsets.MonthBegin(1) - pd.Timestamp(f'{YEAR}-01-01')) // pd.Timedelta('15min')
T = int(t1 - t0); assert T == np.load(f'{S}/flow.npy', mmap_mode='r').shape[0]
sl_ids = np.load(f'{S}/graph.npz')['ids']
Q = np.load(f'{P}/results/30_quality_{YEAR}.npz')

tb = ds.dataset(f'{P}/data/gomo/traffic_{YEAR}.parquet').to_table(
    columns=['sensor', 't', 'flow', 'err', 'interp'], filter=(ds.field('t') >= t0) & (ds.field('t') < t1))
sen = tb['sensor'].to_numpy(); good = ((tb['err'].to_numpy() == 0) & ((tb['interp'].to_numpy() & 4) == 0)
                                       & (tb['flow'].to_numpy() >= 0)); tt = tb['t'].to_numpy() - t0; del tb
ids = np.unique(sen[good]); col = np.searchsorted(ids, sen); keep = good & (ids[np.minimum(col, len(ids) - 1)] == sen)
G = np.zeros((T, len(ids)), bool); G[tt[keep], col[keep]] = True; del sen, tt, good, col, keep
print(f'period {YEAR}-{M0:02d}..{M1:02d}: T={T} steps, sensors with data {len(ids)}', flush=True)

qi = {s: k for k, s in enumerate(Q['ids'])}; qg = np.array([Q['good'][qi[s], M0 - 1:M1].min() if s in qi else 0 for s in ids])
pops = {'all': np.ones(len(ids), bool), 'inservice': qg >= 0.6, 'slice': np.isin(ids, sl_ids)}
assert pops['slice'].sum() == len(sl_ids), 'slice sensors missing from parquet'


def runs(bad):
    """outage run lengths (steps) of one column."""
    d = np.diff(np.r_[0, bad.astype(np.int8), 0]); s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]; return e - s


def stats(B):
    """B (T, n) bool missing."""
    L = np.concatenate([runs(B[:, j]) for j in range(B.shape[1])]) if B.shape[1] else np.zeros(0, int)
    day = B.reshape(T // 96, 96, -1); conc = B.mean(1)
    lab = lambda x: float(x)
    return {'n_sensors': int(B.shape[1]), 'missing_frac': lab(B.mean()),
            'missing_frac_by_month': [lab(B[(m := (pd.Timestamp(f'{YEAR}-01-01') + pd.to_timedelta((np.arange(T) + t0) * 15, 'min')).month) == k].mean())
                                      for k in range(M0, M1 + 1)],
            'sensors_with_any_outage_ge_1h': lab((np.array([(runs(B[:, j]) >= 4).any() for j in range(B.shape[1])])).mean()),
            'sensors_with_any_outage_ge_1d': lab((np.array([(runs(B[:, j]) >= 96).any() for j in range(B.shape[1])])).mean()),
            'sensor_days_with_any_missing': lab(day.any(1).mean()),
            'sensor_days_with_ge_1h_missing': lab((day.sum(1) >= 4).mean()),
            'daily_frac_sensors_down_ge_1h_mean': lab((day.sum(1) >= 4).mean(1).mean()),
            'n_outages': int(len(L)), 'outages_per_sensor_month': lab(len(L) / max(B.shape[1], 1) / (M1 - M0 + 1)),
            'run_len_h_pct_50_90_99': (np.percentile(L, [50, 90, 99]) / 4).tolist() if len(L) else None,
            'share_missing_time_in_runs': {k: lab(L[L >= v].sum() / max(L.sum(), 1)) for k, v in
                                           [('<1h', 0), ('>=1h', 4), ('>=6h', 24), ('>=1d', 96), ('>=7d', 672)]},
            'concurrent_frac_down_pct_50_90_99_max': np.percentile(conc, [50, 90, 99, 100]).tolist(),
            'steps_with_ge_10pct_down': lab((conc >= .1).mean())}


out = {'period': f'{YEAR}-{M0:02d}..{YEAR}-{M1:02d}', 'T': T, 'rule': 'good = row exists & err==0 & (interp&4)==0 & flow>=0'}
for k, m in pops.items():
    out[k] = stats(~G[:, m]); print(k, json.dumps(out[k]), flush=True)
out['all']['share_missing_time_in_runs']['note'] = '<1h key = all runs (fractions are of total missing time)'

# ---- mask bank: in-service donors outside the slice
don = np.nonzero(pops['inservice'] & ~pops['slice'])[0]; rng = np.random.default_rng(107); don = rng.permutation(don)
h = len(don) // 2; dtr, dte = np.sort(don[:h]), np.sort(don[h:])
bs = np.zeros((T, len(sl_ids)), bool); bs[:, :] = ~G[:, np.searchsorted(ids, sl_ids)]
np.savez_compressed(f'{S}/realmask_bank.npz', bad_tr=~G[:, dtr], bad_te=~G[:, dte], ids_tr=ids[dtr], ids_te=ids[dte], bad_slice=bs)
out['bank'] = {'donors_train': int(len(dtr)), 'donors_test': int(len(dte)),
               'missing_frac_train_donors': float((~G[:, dtr]).mean()), 'missing_frac_test_donors': float((~G[:, dte]).mean())}
print('bank', out['bank'], flush=True)
json.dump(out, open(f'{P}/results/107_missing_stats.json', 'w'), indent=1)
