"""Where does forecast error come from? Additive, interpretable decomposition with linear models.
  y(t+h) = profile(node, calendar class, time of day)  +  residual r(t+h)
Step 1 'classification' : how finely the calendar is split for the profile (HA_tod < HA_tow < HA_cal)
Step 2 'own temporal'   : per-node ridge AR on the node's own residual lags (AR_own); pooled (shared across nodes) variant
                          AR_own_pooled isolates the value of node identity in the linear world
Step 3 'neighbours'     : add neighbour residual lags: road graph upstream/downstream means (AR_graph), Euclidean kNN mean
                          (AR_knn, GO-MO only: PEMS has no coordinates), top-k train-correlation mean (AR_corr), all (AR_all)
Strata at the forecast origin (per node-window): abnormal = |r(t0)| > 2 sd of the node's train residual; peak = 07-10 h or
17-20 h on weekdays. Reported: masked MAE on the raw scale (all 12 horizons, @1, @4, @12) overall and per stratum.
Same splits/aggregation/windows as 82 (gomo 70/10/20, PEMS 60/20/20, 12 in / 12 out). Ridge lambda chosen on validation.
Usage: 97_residual_decomp.py DATASET DT -> results/97_residual_decomp_DATASET_dtDT.json   (CPU; avoid node7)"""
import sys, json, numpy as np, pandas as pd
P = '/home/pzhou27/project/ML_task'; DS, DT = sys.argv[1], int(sys.argv[2]); L, LN, HZ = 12, 4, 12
HOL = {'PEMS04': ['2018-01-01', '2018-01-15', '2018-02-19'], 'PEMS08': ['2016-07-04'],
       'gomo': ['2024-01-01', '2024-01-06', '2024-03-28', '2024-03-29', '2024-05-01', '2024-05-02', '2024-05-15']}
BRK = {'gomo': [('2024-01-01', '2024-01-07'), ('2024-03-22', '2024-04-01'), ('2024-05-03', '2024-05-03')], 'PEMS04': [], 'PEMS08': []}
START = {'PEMS04': '2018-01-01', 'PEMS08': '2016-07-01', 'gomo': '2024-01-01'}
if DS.startswith('PEMS'):
    BASE = 5; V = np.load(f'{P}/data/pems_raw/astgcn/data/{DS}/pems{DS[-2:]}.npz')['data'][..., 0].astype(np.float32); N = V.shape[1]
    E = pd.read_csv(f'{P}/data/pems_raw/astgcn/data/{DS}/distance.csv'); A = np.zeros((N, N), bool); A[E['from'].values, E['to'].values] = True
    xy = None; SPLIT = (.6, .8)
else:
    BASE = 15; S = f'{P}/data/gomo/slice_h1_c500_dense'; V = np.load(f'{S}/flow.npy').astype(np.float32); g = np.load(f'{S}/graph.npz')
    A = g['A'].astype(bool); xy = g['xy']; N = V.shape[1]; SPLIT = (.7, .8)
k = DT // BASE; T0 = (len(V) // k) * k; B = V[:T0].reshape(-1, k, N); c = (B > 0).sum(1)
V = np.where(c > 0, B.sum(1) / np.maximum(c, 1), 0.0).astype(np.float32); T = len(V); SPD = 1440 // DT
TR, VA = int(T * SPLIT[0]), int(T * SPLIT[1]); OBS = V > 0
ts = pd.Timestamp(START[DS]) + pd.to_timedelta(np.arange(T) * DT, 'min'); day = ts.normalize()
tod = np.arange(T) % SPD; dow = ts.dayofweek.values
hol = np.asarray(day.isin(pd.to_datetime(HOL[DS]))); brk = np.zeros(T, bool)
for a, b in BRK[DS]: brk |= np.asarray((day >= a) & (day <= b))
# calendar classes: dow 0-6; holiday -> Sunday class; school break / bridge day -> Saturday class
cal = np.where(hol, 6, np.where(brk & (dow < 5), 5, dow))
hr = tod * DT / 60; peak = (dow < 5) & ~hol & (((hr >= 7) & (hr < 10)) | ((hr >= 17) & (hr < 20)))


def profile(cls):  # per node x class x tod mean over TRAIN observed values; fallback per node x tod, then node mean
    K = cls.max() + 1; key = cls * SPD + tod; out = np.zeros((K * SPD, N), np.float32)
    s = np.zeros((K * SPD, N)); n = np.zeros((K * SPD, N))
    np.add.at(s, key[:TR], np.where(OBS[:TR], V[:TR], 0)); np.add.at(n, key[:TR], OBS[:TR])
    st = np.zeros((SPD, N)); nt = np.zeros((SPD, N)); np.add.at(st, tod[:TR], np.where(OBS[:TR], V[:TR], 0)); np.add.at(nt, tod[:TR], OBS[:TR])
    ft = np.where(nt > 0, st / np.maximum(nt, 1), (V[:TR] * OBS[:TR]).sum(0) / np.maximum(OBS[:TR].sum(0), 1))
    out = np.where(n > 0, s / np.maximum(n, 1), ft[np.arange(K * SPD) % SPD]); return out[key].astype(np.float32)


PROF = {'tod': profile(np.zeros(T, int)), 'tow': profile(dow), 'cal': profile(cal)}
idx = np.arange(L - 1, T - HZ); itr = idx[idx + HZ < TR]; iva = idx[(idx - L + 1 >= TR) & (idx + HZ < VA)]; ite = idx[idx - L + 1 >= VA]
Yraw = np.stack([V[idx + h] for h in range(1, HZ + 1)], -1)  # (W, N, H) indexed by position in idx
Ymask = Yraw > 0
pos = {name: np.searchsorted(idx, ii) for name, ii in [('tr', itr), ('va', iva), ('te', ite)]}


def mae_parts(pred, part):  # pred: (W_part, N, H) raw
    p = pos[part]; y, m = Yraw[p], Ymask[p]; e = np.abs(pred - y) * m
    return e, m


def summarize(pred_te, r0z):
    e, m = mae_parts(pred_te, 'te'); out = {}
    out['MAE_all'] = float(e.sum() / m.sum())
    for h, nm in [(0, '@1'), (3, '@4'), (11, '@12')]: out['MAE' + nm] = float(e[..., h].sum() / m[..., h].sum())
    abn = (np.abs(r0z) > 2)[..., None] & m; nor = (np.abs(r0z) <= 2)[..., None] & m
    pk = peak[ite][:, None, None] & m; op = ~peak[ite][:, None, None] & m
    for nm, mm in [('normal', nor), ('abnormal', abn), ('peak', pk), ('offpeak', op)]:
        out['MAE_' + nm] = float((e * mm).sum() / max(mm.sum(), 1)); out['frac_' + nm] = float(mm.sum() / m.sum())
    return out


res = {}
for pn in ['tod', 'tow', 'cal']:
    Pf = np.stack([PROF[pn][idx + h] for h in range(1, HZ + 1)], -1)
    R = np.where(OBS, V - PROF[pn], 0.0).astype(np.float32); sd = R[:TR][OBS[:TR]].std() if False else np.array([R[:TR, n][OBS[:TR, n]].std() + 1e-6 for n in range(N)])
    r0z = (R[ite] / sd)
    res[f'HA_{pn}'] = summarize(Pf[pos['te']], r0z); print(DS, DT, f'HA_{pn}', {k_: round(v, 2) for k_, v in res[f'HA_{pn}'].items() if k_.startswith('MAE')}, flush=True)
# residual models on the finest profile
Pf = np.stack([PROF['cal'][idx + h] for h in range(1, HZ + 1)], -1)
R = np.where(OBS, V - PROF['cal'], 0.0).astype(np.float32); sd = np.array([R[:TR, n][OBS[:TR, n]].std() + 1e-6 for n in range(N)])
r0z = R[ite] / sd; Rn = R / sd  # work in per-node standardised residual units
Ytgt = np.stack([Rn[idx + h] for h in range(1, HZ + 1)], -1)


def lags(M, nl):  # M (T, N) -> (W, N, nl) values at t, t-1, ..., t-nl+1 for t in idx
    return np.stack([M[idx - j] for j in range(nl)], -1)


def nbr_mean(Wb):  # row-normalised neighbour mean of standardised residuals, observed neighbours only
    Wf = Wb.astype(np.float32); num = Rn @ Wf.T; den = OBS.astype(np.float32) @ Wf.T
    return np.where(den > 0, num / np.maximum(den, 1), 0.0).astype(np.float32)


feats = {'own': lags(Rn, L), 'up': lags(nbr_mean(A.T), LN), 'down': lags(nbr_mean(A), LN)}
deg = max(int(round(A.sum() / N)), 2)
if xy is not None:
    Eu = np.linalg.norm(xy[:, None] - xy[None], axis=-1); np.fill_diagonal(Eu, np.inf); Kn = np.zeros((N, N), bool)
    Kn[np.repeat(np.arange(N), deg), np.argsort(Eu, 1)[:, :deg].ravel()] = True; feats['knn'] = lags(nbr_mean(Kn), LN)
Ct = np.corrcoef(np.where(OBS[:TR], Rn[:TR], 0).T); Ct = np.nan_to_num(Ct); np.fill_diagonal(Ct, -np.inf); Kc = np.zeros((N, N), bool)
Kc[np.repeat(np.arange(N), deg), np.argsort(-Ct, 1)[:, :deg].ravel()] = True; feats['corr'] = lags(nbr_mean(Kc), LN)
MODELS = {'AR_own': ['own'], 'AR_graph': ['own', 'up', 'down'], 'AR_corr': ['own', 'corr'], 'AR_all': ['own', 'up', 'down', 'corr']}
if 'knn' in feats: MODELS['AR_knn'] = ['own', 'knn']; MODELS['AR_all'] = ['own', 'up', 'down', 'knn', 'corr']


def design(names):
    X = np.concatenate([feats[n] for n in names], -1); return np.concatenate([X, np.ones(X.shape[:2] + (1,), np.float32)], -1)


def fit_pred(X, pooled=False):
    preds = {}
    Xtr, Ytr, Mtr = X[pos['tr']], Ytgt[pos['tr']], Ymask[pos['tr']]
    F = X.shape[-1]; best = None
    for lam in [1.0, 30.0, 1000.0]:
        P_ = np.zeros((len(idx), N, HZ), np.float32)
        for h in range(HZ):
            w = Mtr[..., h].astype(np.float32)
            if pooled:
                Xa = Xtr.reshape(-1, F); wa = w.reshape(-1); G = (Xa * wa[:, None]).T @ Xa + lam * np.eye(F); b = (Xa * wa[:, None]).T @ Ytr[..., h].reshape(-1)
                beta = np.linalg.solve(G, b); P_[..., h] = X @ beta
            else:
                Xt = Xtr.transpose(1, 0, 2); G = np.matmul(Xt.transpose(0, 2, 1), Xt * w.T[..., None]) + lam * np.eye(F)[None]
                b = np.einsum('ntf,nt->nf', Xt, w.T * Ytr[..., h].T); beta = np.linalg.solve(G, b[..., None])[..., 0]  # (N, F)
                P_[..., h] = np.einsum('wnf,nf->wn', X, beta)
        raw = Pf + P_ * sd[None, :, None]; e, m = mae_parts(raw[pos['va']], 'va'); v = e.sum() / m.sum()
        if best is None or v < best[0]: best = (v, lam, raw)
    return best


for name, fs in MODELS.items():
    X = design(fs)
    for pooled in ([False, True] if name == 'AR_own' else [False]):
        v, lam, raw = fit_pred(X, pooled); key = name + ('_pooled' if pooled else '')
        res[key] = summarize(raw[pos['te']], r0z) | {'lambda': lam, 'val_MAE': float(v)}
        print(DS, DT, key, {k_: round(v_, 2) for k_, v_ in res[key].items() if k_.startswith('MAE')}, flush=True)
json.dump(res, open(f'{P}/results/97_residual_decomp_{DS}_dt{DT}.json', 'w'), indent=1)
