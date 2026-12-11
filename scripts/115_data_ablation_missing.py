"""110 data ablation, but with REAL OUTAGES on the input (same donor masks as 108/109).
Question: when a detector's own input is missing, which extra data source helps the forecast most?
Protocol = 110 (calendar profile + ridge on per-node standardised residual, horizons 1..12 = next 3 h), plus:
  * input masking: fit / validation use the TRAIN donor assignment (sundial_L336_s4_mtr0_assign), test is scored on the
    three TEST donor assignments mte0..2 (pooled) -> every masked reading is set to 0 (= profile) and flagged unavailable.
    The target is always the true reading (masked or not), exactly as 108.
  * every group carries its availability flags (zero-imputation + indicator); 'own' also carries log age of the current outage.
  * two regimes, routed on whether the sensor's reading at forecast time t is available:
      up   : per-node ridge (as 110), fitted on up windows only
      down : one ridge pooled over all nodes (per-node down samples are too few), fitted on down windows only
  * occupancy and speed come from the same detector -> they go missing with it; weather is never missing;
    graph = up/downstream 1-hop neighbour residual means over AVAILABLE neighbours (neighbours carry their own donor masks).
Strata as 108 (donor-mask age at t): clean12 / gap12 / down<1h / down1-24h / down>=1d, plus down_all and all.
Delta vs AR_own per stratum with a paired detector bootstrap (ratio of sums, 2000 resamples).
Usage: 115_data_ablation_missing.py -> results/115_data_ablation_missing_gomo.json   (CPU, ~40 GB)"""
import json, numpy as np, pandas as pd, pyarrow.dataset as ds
P = '/home/pzhou27/project/ML_task'; L, LN, HZ, SPD = 12, 4, 12, 96
S = f'{P}/data/gomo/slice_h1_c500_dense'; V = np.load(f'{S}/flow.npy').astype(np.float32); OC = np.load(f'{S}/occ.npy').astype(np.float32)
g = np.load(f'{S}/graph.npz'); A = g['A'].astype(bool); N = V.shape[1]; T = len(V); TR, VA = int(T * .7), int(T * .8); OBS = V > 0
ts = pd.Timestamp('2024-01-01') + pd.to_timedelta(np.arange(T) * 15, 'min'); day = ts.normalize(); tod = np.arange(T) % SPD; dow = ts.dayofweek.values
hol = np.asarray(day.isin(pd.to_datetime(['2024-01-01', '2024-01-06', '2024-03-28', '2024-03-29', '2024-05-01', '2024-05-02', '2024-05-15'])))
brk = np.zeros(T, bool)
for a, b in [('2024-01-01', '2024-01-07'), ('2024-03-22', '2024-04-01'), ('2024-05-03', '2024-05-03')]: brk |= np.asarray((day >= a) & (day <= b))
cal = np.where(hol, 6, np.where(brk & (dow < 5), 5, dow))

ids = g['ids']; col = {s: k for k, s in enumerate(ids)}
tb = ds.dataset(f'{P}/data/gomo/traffic_2024.parquet').to_table(columns=['sensor', 't', 'speed', 'err', 'interp', 'flow'],
                                                               filter=(ds.field('t') < T) & ds.field('sensor').isin(ids.tolist())).to_pandas()
gd = (tb.err.values == 0) & ((tb.interp.values & 4) == 0) & (tb.flow.values >= 0) & (tb.speed.values > 0)
SP = np.zeros((T, N), np.float32); SP[tb.t.values[gd], tb.sensor.map(col).values[gd]] = tb.speed.values[gd]; del tb


def profile(M, ob, cls):
    K = cls.max() + 1; key = cls * SPD + tod; s = np.zeros((K * SPD, N)); n = np.zeros((K * SPD, N))
    np.add.at(s, key[:TR], np.where(ob[:TR], M[:TR], 0)); np.add.at(n, key[:TR], ob[:TR])
    st = np.zeros((SPD, N)); nt = np.zeros((SPD, N)); np.add.at(st, tod[:TR], np.where(ob[:TR], M[:TR], 0)); np.add.at(nt, tod[:TR], ob[:TR])
    ft = np.where(nt > 0, st / np.maximum(nt, 1), (M[:TR] * ob[:TR]).sum(0) / np.maximum(ob[:TR].sum(0), 1))
    return np.where(n > 0, s / np.maximum(n, 1), ft[np.arange(K * SPD) % SPD])[key].astype(np.float32)


def zres(M, ob):  # profile / standardisation from the clean training period (the calendar reference of 108 is clean too)
    Pm = profile(M, ob, cal); R = np.where(ob, M - Pm, 0.0); sd = np.array([R[:TR, n][ob[:TR, n]].std() + 1e-6 if ob[:TR, n].any() else 1.0 for n in range(N)])
    return Pm, (R / sd).astype(np.float32), sd


PROF, Rn, sd = zres(V, OBS); _, Ro, _ = zres(OC, OC > 0); _, Rs, _ = zres(SP, SP > 0)
idx = np.arange(7 * SPD + L, T - HZ)
itr = idx[idx + HZ < TR]; iva = idx[(idx - L + 1 >= TR) & (idx + HZ < VA)]; ite = idx[idx - L + 1 >= VA]
pos = {k: np.searchsorted(idx, v) for k, v in [('tr', itr), ('va', iva), ('te', ite)]}
Yraw = np.stack([V[idx + h] for h in range(1, HZ + 1)], -1); Ymask = Yraw > 0
Pf = np.stack([PROF[idx + h] for h in range(1, HZ + 1)], -1); Ytgt = np.stack([Rn[idx + h] for h in range(1, HZ + 1)], -1)

w = json.load(open(f'{P}/data/weather/madrid_2024H1_hourly.json'))['hourly']; assert len(w['time']) * 4 == T
wh = lambda k: np.nan_to_num(np.asarray(w[k], float))
pr, tmp, wnd = wh('precipitation'), wh('temperature_2m'), wh('wind_speed_10m'); hstep = np.arange(T) // 4
WX = np.stack([np.log1p(pr), (pr > 0) * 1.0, (tmp - tmp.mean()) / tmp.std(), (wnd - wnd.mean()) / wnd.std()], -1)[hstep].astype(np.float32)

bank = np.load(f'{S}/realmask_bank.npz')
donor = lambda pool, k: bank[f'bad_{pool}'][:, np.load(f'{S}/sundial_L336_s4_m{pool}{k}_assign.npy')]  # (T, N) True = masked


def run_age(M):
    age = np.zeros(M.shape, np.int32); r = np.zeros(N, np.int32)
    for t in range(T): r = np.where(M[t], r + 1, 0); age[t] = r
    return age


def lags(M, nl): return np.stack([M[idx - j] for j in range(nl)], -1)


bc = lambda X: np.broadcast_to(X[:, None, :], (len(idx), N, X.shape[-1]))
GROUPS = ['own', 'occ', 'speed', 'day', 'week', 'wx_now', 'wx_fcst', 'graph']


def build(B):
    """features for donor mask B (T,N). returns feats, up (W,N) regime flag, donor age at t (W,N)."""
    ob = OBS & ~B; R = np.where(ob, Rn, 0).astype(np.float32); obf = ob.astype(np.float32)
    oo = (OC > 0) & ~B; so = (SP > 0) & ~B; age = run_age(~ob)
    nb = lambda Wb: (lambda num, den: (np.where(den > 0, num / np.maximum(den, 1), 0).astype(np.float32), (den / np.maximum(Wb.sum(1), 1)[None]).astype(np.float32)))(
        R @ Wb.astype(np.float32).T, obf @ Wb.astype(np.float32).T)
    (gu, au), (gdn, ad) = nb(A.T), nb(A)
    sh = lambda M, o: np.stack([M[idx + h - o] for h in range(1, HZ + 1)], -1)
    F = {'own': np.concatenate([lags(R, L), lags(obf, L), np.log1p(age[idx])[..., None].astype(np.float32) / np.log1p(7 * SPD)], -1),
         'occ': np.concatenate([lags(np.where(oo, Ro, 0), L), lags(oo.astype(np.float32), L)], -1),
         'speed': np.concatenate([lags(np.where(so, Rs, 0), L), lags(so.astype(np.float32), L)], -1),
         'day': np.concatenate([sh(R, SPD), sh(obf, SPD)], -1), 'week': np.concatenate([sh(R, 7 * SPD), sh(obf, 7 * SPD)], -1),
         'wx_now': bc(WX[idx]), 'wx_fcst': bc(np.concatenate([WX[idx + 4 * k] for k in (1, 2, 3)], -1)),
         'graph': np.concatenate([lags(gu, LN), lags(gdn, LN), au[idx][..., None], ad[idx][..., None]], -1)}
    return {k: v.astype(np.float32) for k, v in F.items()}, ob[idx], run_age(B)[idx]


MODELS = {'AR_own': ['own']} | {f'AR_own+{k}': ['own', k] for k in GROUPS[1:]}
MODELS |= {'AR_cheap': ['own', 'occ', 'day', 'week'], 'AR_cheap+graph': ['own', 'occ', 'day', 'week', 'graph'], 'AR_all': GROUPS}


def design(F, names):
    X = np.concatenate([F[n] for n in names], -1); return np.concatenate([X, np.ones(X.shape[:2] + (1,), np.float32)], -1)


def ridge_up(X, up, lam):  # per-node, up windows of the training period
    p = pos['tr']; Xt = X[p].transpose(1, 0, 2); Fd = X.shape[-1]; beta = np.zeros((N, HZ, Fd), np.float32)
    for h in range(HZ):
        wt = (Ymask[p, :, h] & up[p]).astype(np.float32).T
        G = np.matmul(Xt.transpose(0, 2, 1), Xt * wt[..., None]) + lam * np.eye(Fd)[None]
        beta[:, h] = np.linalg.solve(G, np.einsum('ntf,nt->nf', Xt, wt * Ytgt[p, :, h].T)[..., None])[..., 0]
    return beta


def ridge_down(X, up, lam):  # pooled over nodes, down windows of the training period
    p = pos['tr']; dn = ~up[p]; Xd = X[p][dn]; Yd = Ytgt[p][dn]; Md = Ymask[p][dn]; Fd = X.shape[-1]; beta = np.zeros((HZ, Fd), np.float32)
    for h in range(HZ):
        Xh = Xd[Md[:, h]]; beta[h] = np.linalg.solve(Xh.T.astype(np.float64) @ Xh + lam * np.eye(Fd), Xh.T.astype(np.float64) @ Yd[Md[:, h], h])
    return beta


def predict(X, up, bu, bd, p):
    zu = np.einsum('wnf,nhf->wnh', X, bu); zd = np.einsum('wnf,hf->wnh', X, bd)
    return Pf[p] + np.where(up[..., None], zu, zd) * sd[None, :, None]


def mae(raw, p, sel): e = np.abs(raw - Yraw[p]) * Ymask[p] * sel; return e.sum() / max((Ymask[p] * sel).sum(), 1)


import os, pickle
CK = f'{P}/scratch/115_betas.pkl'
if os.path.exists(CK): BETA = pickle.load(open(CK, 'rb')); print('loaded betas', CK, flush=True)
else:
    print('building train-donor features', flush=True)
    Ftr, UPtr, _ = build(donor('tr', 0)); print(f'down fraction (train donors) {1 - UPtr.mean():.4f}', flush=True)
    BETA = {}
    for name, fs in MODELS.items():
        X = design(Ftr, fs); pv = pos['va']; best_u = best_d = None
        for lam in [1.0, 30.0, 1000.0]:
            bu = ridge_up(X, UPtr, lam); v = mae(Pf[pv] + np.einsum('wnf,nhf->wnh', X[pv], bu) * sd[None, :, None], pv, UPtr[pv][..., None])
            if best_u is None or v < best_u[0]: best_u = (v, lam, bu)
        for lam in [1.0, 100.0, 1e4, 1e5]:
            bd = ridge_down(X, UPtr, lam); v = mae(Pf[pv] + np.einsum('wnf,hf->wnh', X[pv], bd) * sd[None, :, None], pv, ~UPtr[pv][..., None])
            if best_d is None or v < best_d[0]: best_d = (v, lam, bd)
        BETA[name] = (best_u[2], best_d[2]); print(name, 'lam up/down', best_u[1], best_d[1], 'val up/down', round(best_u[0], 2), round(best_d[0], 2), flush=True)
        del X
    del Ftr
    pickle.dump(BETA, open(CK, 'wb'))

ST = ['all', 'clean12', 'gap12', 'down<1h', 'down1-24h', 'down>=1d', 'down_all']
acc = {m: {s: [np.zeros(N), np.zeros(N)] for s in ST} for m in ['HA_cal'] + list(MODELS)}
p = pos['te']
for k in range(3):
    print(f'test donors mte{k}', flush=True); Bte = donor('te', k); F, UP, dage = build(Bte)
    gap = np.stack([Bte[idx - j] for j in range(L)], -1).any(-1)
    lab = {'all': np.ones_like(UP), 'clean12': ~gap, 'gap12': gap & (dage == 0), 'down<1h': (dage > 0) & (dage <= 4),
           'down1-24h': (dage > 4) & (dage <= SPD), 'down>=1d': dage > SPD, 'down_all': dage > 0}
    preds = {'HA_cal': Pf[p]} | {m: predict(design(F, fs)[p], UP[p], *BETA[m], p) for m, fs in MODELS.items()}
    for m, raw in preds.items():
        e = np.abs(raw - Yraw[p]) * Ymask[p]
        for s in ST:
            sel = lab[s][p][..., None] & Ymask[p]; acc[m][s][0] += (e * sel).sum((0, 2)); acc[m][s][1] += sel.sum((0, 2))
    del F, preds

rng = np.random.default_rng(0); BS = rng.integers(0, N, (2000, N)); res = {'strata': ST, 'models': {}}
for m in acc:
    res['models'][m] = {}
    for s in ST:
        se, cn = acc[m][s]; be, bc_ = acc['AR_own'][s]; r = {'MAE': float(se.sum() / max(cn.sum(), 1)), 'count': int(cn.sum()), 'n_nodes': int((cn > 0).sum())}
        d = (se[BS].sum(1) - be[BS].sum(1)) / np.maximum(cn[BS].sum(1), 1)
        pn = np.where(cn > 0, se / np.maximum(cn, 1) - be / np.maximum(bc_, 1), np.nan)
        r['delta_vs_AR_own'] = {'mean': r['MAE'] - float(be.sum() / max(bc_.sum(), 1)), 'ci': np.percentile(d, [2.5, 97.5]).tolist(),
                                'frac_nodes_better': float((pn[np.isfinite(pn)] < 0).mean()) if np.isfinite(pn).any() else None}
        res['models'][m][s] = r
    print(m, {s: round(res['models'][m][s]['MAE'], 2) for s in ST}, flush=True)
json.dump(res, open(f'{P}/results/115_data_ablation_missing_gomo.json', 'w'), indent=1)
