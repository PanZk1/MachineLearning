"""Which DATA improves GO-MO forecasting fastest?  (extension of 97: same profile, splits, windows, ridge protocol)
  y(t+h) = calendar profile (node x calendar class x time of day)  +  ridge on per-node standardised residual features
Feature groups added on top of AR_own (own last 12 residuals):
  occ     : own occupancy residual, last 12 steps (occ.npy: already in the data set, unused so far)
  speed   : own speed residual, last 12 steps (re-read from the parquet; GO-MO speed is mostly empty in the city -> sparse)
  day     : own residual at t+h-1 day  (same time yesterday, each target horizon)
  week    : own residual at t+h-7 days (same time last week)
  wx_now  : weather observed at t (precipitation, rain flag, temperature, wind; Open-Meteo archive, Madrid centre)
  wx_fcst : weather at t+1..t+3 h taken from the archive = an ORACLE weather forecast (upper bound of forecast value)
  graph   : upstream / downstream road-graph neighbour residual means, last 4 steps (= 97 AR_graph)
Models: AR_own, AR_own+<one group>, AR_cheap (occ+day+week), AR_all (everything).
Per-node ridge per horizon, lambda in {1,30,1000} on validation. Metrics as 97 incl. normal / abnormal (|z|>2) strata,
plus 'rain' stratum (precipitation > 0 in the forecast hour).
Usage: 110_data_ablation.py -> results/110_data_ablation_gomo.json   (CPU)"""
import json, numpy as np, pandas as pd, pyarrow.dataset as ds
P = '/home/pzhou27/project/ML_task'; L, LN, HZ, SPD = 12, 4, 12, 96
S = f'{P}/data/gomo/slice_h1_c500_dense'; V = np.load(f'{S}/flow.npy').astype(np.float32); OC = np.load(f'{S}/occ.npy').astype(np.float32)
g = np.load(f'{S}/graph.npz'); A = g['A'].astype(bool); N = V.shape[1]; T = len(V); TR, VA = int(T * .7), int(T * .8); OBS = V > 0
ts = pd.Timestamp('2024-01-01') + pd.to_timedelta(np.arange(T) * 15, 'min'); day = ts.normalize(); tod = np.arange(T) % SPD; dow = ts.dayofweek.values
hol = np.asarray(day.isin(pd.to_datetime(['2024-01-01', '2024-01-06', '2024-03-28', '2024-03-29', '2024-05-01', '2024-05-02', '2024-05-15'])))
brk = np.zeros(T, bool)
for a, b in [('2024-01-01', '2024-01-07'), ('2024-03-22', '2024-04-01'), ('2024-05-03', '2024-05-03')]: brk |= np.asarray((day >= a) & (day <= b))
cal = np.where(hol, 6, np.where(brk & (dow < 5), 5, dow))

# speed from the parquet (same GOOD rule as 33)
ids = g['ids']; col = {s: k for k, s in enumerate(ids)}
tb = ds.dataset(f'{P}/data/gomo/traffic_2024.parquet').to_table(columns=['sensor', 't', 'speed', 'err', 'interp', 'flow'],
                                                               filter=(ds.field('t') < T) & ds.field('sensor').isin(ids.tolist())).to_pandas()
gd = (tb.err.values == 0) & ((tb.interp.values & 4) == 0) & (tb.flow.values >= 0) & (tb.speed.values > 0)
SP = np.zeros((T, N), np.float32); SP[tb.t.values[gd], tb.sensor.map(col).values[gd]] = tb.speed.values[gd]; del tb
print(f'speed coverage {(SP > 0).mean():.3f}, occ coverage {(OC > 0).mean():.3f}, flow {OBS.mean():.3f}', flush=True)


def profile(M, ob, cls):
    K = cls.max() + 1; key = cls * SPD + tod; s = np.zeros((K * SPD, N)); n = np.zeros((K * SPD, N))
    np.add.at(s, key[:TR], np.where(ob[:TR], M[:TR], 0)); np.add.at(n, key[:TR], ob[:TR])
    st = np.zeros((SPD, N)); nt = np.zeros((SPD, N)); np.add.at(st, tod[:TR], np.where(ob[:TR], M[:TR], 0)); np.add.at(nt, tod[:TR], ob[:TR])
    ft = np.where(nt > 0, st / np.maximum(nt, 1), (M[:TR] * ob[:TR]).sum(0) / np.maximum(ob[:TR].sum(0), 1))
    return np.where(n > 0, s / np.maximum(n, 1), ft[np.arange(K * SPD) % SPD])[key].astype(np.float32)


def zres(M, ob):
    Pm = profile(M, ob, cal); R = np.where(ob, M - Pm, 0.0); sd = np.array([R[:TR, n][ob[:TR, n]].std() + 1e-6 if ob[:TR, n].any() else 1.0 for n in range(N)])
    return Pm, (R / sd).astype(np.float32), sd


PROF, Rn, sd = zres(V, OBS); _, Ro, _ = zres(OC, OC > 0); _, Rs, _ = zres(SP, SP > 0)
idx = np.arange(7 * SPD + L, T - HZ)  # start after one week so the weekly lag exists for every window
itr = idx[idx + HZ < TR]; iva = idx[(idx - L + 1 >= TR) & (idx + HZ < VA)]; ite = idx[idx - L + 1 >= VA]
pos = {k: np.searchsorted(idx, v) for k, v in [('tr', itr), ('va', iva), ('te', ite)]}
Yraw = np.stack([V[idx + h] for h in range(1, HZ + 1)], -1); Ymask = Yraw > 0
Pf = np.stack([PROF[idx + h] for h in range(1, HZ + 1)], -1); Ytgt = np.stack([Rn[idx + h] for h in range(1, HZ + 1)], -1)

# weather (hourly, local time, 24 values per day -> step k uses hour k // 4)
w = json.load(open(f'{P}/data/weather/madrid_2024H1_hourly.json'))['hourly']; assert len(w['time']) * 4 == T
wh = lambda k: np.nan_to_num(np.asarray(w[k], float))
pr, tmp, wnd = wh('precipitation'), wh('temperature_2m'), wh('wind_speed_10m'); hstep = np.arange(T) // 4
WX = np.stack([np.log1p(pr), (pr > 0) * 1.0, (tmp - tmp.mean()) / tmp.std(), (wnd - wnd.mean()) / wnd.std()], -1)[hstep].astype(np.float32)  # (T, 4)
rainy = (pr[hstep] > 0)
print(f'rain steps {rainy.mean():.3f}', flush=True)


def lags(M, nl): return np.stack([M[idx - j] for j in range(nl)], -1)


def nbr_mean(Wb):
    Wf = Wb.astype(np.float32); num = Rn @ Wf.T; den = OBS.astype(np.float32) @ Wf.T
    return np.where(den > 0, num / np.maximum(den, 1), 0.0).astype(np.float32)


bc = lambda X: np.broadcast_to(X[:, None, :], (len(idx), N, X.shape[-1]))
feats = {'own': lags(Rn, L), 'occ': lags(Ro, L), 'speed': lags(Rs, L),
         'day': np.stack([Rn[idx + h - SPD] for h in range(1, HZ + 1)], -1), 'week': np.stack([Rn[idx + h - 7 * SPD] for h in range(1, HZ + 1)], -1),
         'wx_now': bc(WX[idx]), 'wx_fcst': bc(np.concatenate([WX[idx + 4 * k] for k in (1, 2, 3)], -1)),
         'graph': np.concatenate([lags(nbr_mean(A.T), LN), lags(nbr_mean(A), LN)], -1)}
MODELS = {'AR_own': ['own']} | {f'AR_own+{k}': ['own', k] for k in ['occ', 'speed', 'day', 'week', 'wx_now', 'wx_fcst', 'graph']}
MODELS |= {'AR_cheap': ['own', 'occ', 'day', 'week'], 'AR_cheap+wx': ['own', 'occ', 'day', 'week', 'wx_now', 'wx_fcst'],
           'AR_all': list(feats)}


def design(names):
    X = np.concatenate([feats[n] for n in names], -1).astype(np.float32); return np.concatenate([X, np.ones(X.shape[:2] + (1,), np.float32)], -1)


def fit(X):
    Xtr, Ytr, Mtr = X[pos['tr']], Ytgt[pos['tr']], Ymask[pos['tr']]; F = X.shape[-1]; best = None; Xt = Xtr.transpose(1, 0, 2)
    for lam in [1.0, 30.0, 1000.0]:
        Pr = np.zeros((len(idx), N, HZ), np.float32)
        for h in range(HZ):
            wt = Mtr[..., h].astype(np.float32); G = np.matmul(Xt.transpose(0, 2, 1), Xt * wt.T[..., None]) + lam * np.eye(F)[None]
            b = np.einsum('ntf,nt->nf', Xt, wt.T * Ytr[..., h].T); beta = np.linalg.solve(G, b[..., None])[..., 0]
            Pr[..., h] = np.einsum('wnf,nf->wn', X, beta)
        raw = Pf + Pr * sd[None, :, None]; p = pos['va']; v = (np.abs(raw[p] - Yraw[p]) * Ymask[p]).sum() / Ymask[p].sum()
        if best is None or v < best[0]: best = (float(v), lam, raw)
    return best


p = pos['te']; r0z = Rn[ite]; m = Ymask[p]
strata = {'all': m, 'normal': (np.abs(r0z) <= 2)[..., None] & m, 'abnormal': (np.abs(r0z) > 2)[..., None] & m,
          'rain': np.stack([rainy[ite + h] for h in range(1, HZ + 1)], -1)[:, None, :] & m}
strata['dry'] = m & ~strata['rain']


def summ(raw):
    e = np.abs(raw[p] - Yraw[p]); out = {f'MAE_{k}': float((e * s).sum() / max(s.sum(), 1)) for k, s in strata.items()}
    out |= {f'frac_{k}': float(s.sum() / m.sum()) for k, s in strata.items()}
    for h, nm in [(0, '@1'), (3, '@4'), (11, '@12')]: out['MAE' + nm] = float((e[..., h] * m[..., h]).sum() / m[..., h].sum())
    out['per_node_mae'] = ((e * m).sum((0, 2)) / np.maximum(m.sum((0, 2)), 1)).tolist(); return out


res = {'HA_cal': summ(Pf)}; print('HA_cal', round(res['HA_cal']['MAE_all'], 2), flush=True)
for name, fs in MODELS.items():
    v, lam, raw = fit(design(fs)); res[name] = summ(raw) | {'lambda': lam, 'val_MAE': v}
    print(name, {k: round(x, 2) for k, x in res[name].items() if k.startswith('MAE')}, flush=True)
# paired node-level bootstrap of each model vs AR_own
rng = np.random.default_rng(0); base = np.array(res['AR_own']['per_node_mae'])
for name in res:
    d = np.array(res[name]['per_node_mae']) - base; bs = [d[rng.integers(0, N, N)].mean() for _ in range(2000)]
    res[name]['delta_vs_AR_own'] = {'mean': float(d.mean()), 'ci': np.percentile(bs, [2.5, 97.5]).tolist(), 'frac_nodes_better': float((d < 0).mean())}
json.dump(res, open(f'{P}/results/110_data_ablation_gomo.json', 'w'), indent=1)
