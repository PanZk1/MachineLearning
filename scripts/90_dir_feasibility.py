"""Feasibility: can directed road edges be inferred from sensor time series alone (no geometry)?

Tests on slice h1_c500_dense (15-min flow/occupancy, 500 sensors, true directed graph from OSM):
  E1 existence : AUC of data-only pair scores, true edges vs (a) all non-edges, (b) Euclid-distance-matched non-edges
  E2 direction : on one-way true edges A->B (B->A not an edge), how often score(A->B) > score(B->A)
  E3 hop scan  : direction accuracy for pairs k directed hops apart (longer travel time -> maybe resolvable lag)
Scores are computed on de-seasonalised residuals (time-of-week profile from the first 70% of time).
"""
import json, sys, numpy as np
from collections import deque
from sklearn.metrics import roc_auc_score

P = '/home/pzhou27/project/ML_task'; TAG = sys.argv[1] if len(sys.argv) > 1 else 'h1_c500_dense'
S = f'{P}/data/gomo/slice_{TAG}'
g = np.load(f'{S}/graph.npz'); A = g['A']; xy = g['xy']; D = g['D']; N = len(A)
rng = np.random.default_rng(0)
T = np.load(f'{S}/flow.npy').shape[0]; tow = np.arange(T) % (96 * 7); ntr = int(0.7 * T)


def resid(X):
    X = X.astype(np.float64).copy(); X[X == 0] = np.nan  # zeros = missing
    prof = np.stack([np.nanmean(X[:ntr][tow[:ntr] == k], 0) for k in range(96 * 7)])
    R = X - prof[tow]; R = (R - np.nanmean(R, 0)) / (np.nanstd(R, 0) + 1e-9)
    return np.nan_to_num(R)


def lagcorr(R, k):  # C[i, j] = corr(R_i(t), R_j(t + k)) : i leads j by k steps
    return (R[:-k].T @ R[k:]) / (T - k) if k else (R.T @ R) / T


def granger(R, pairs, p=2):  # Delta R^2 of predicting j from j's own p lags when adding i's p lags
    out = np.empty(len(pairs)); Y = R[p:]
    lag = lambda x: np.stack([x[p - l:T - l] for l in range(1, p + 1)], 1)
    for n, (i, j) in enumerate(pairs):
        Xo = np.c_[np.ones(T - p), lag(R[:, j])]; Xf = np.c_[Xo, lag(R[:, i])]; y = Y[:, j]
        r0 = y - Xo @ np.linalg.lstsq(Xo, y, rcond=None)[0]; r1 = y - Xf @ np.linalg.lstsq(Xf, y, rcond=None)[0]
        out[n] = 1 - (r1 @ r1) / (r0 @ r0)
    return out


def hops(A):  # directed shortest hop count
    H = np.full((N, N), 99, int); nb = [np.nonzero(A[i])[0] for i in range(N)]
    for s in range(N):
        H[s, s] = 0; q = deque([s])
        while q:
            u = q.popleft()
            for v in nb[u]:
                if H[s, v] == 99: H[s, v] = H[s, u] + 1; q.append(v)
    return H


H = hops(A); E = np.argwhere(A); off = ~np.eye(N, dtype=bool)
eu = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
# distance-matched hard negatives: for each edge, a non-adjacent (both directions, >=3 hops) pair with similar Euclid distance
cand = np.argwhere(off & ~A & ~A.T & (H >= 3) & (H.T >= 3)); ce = eu[cand[:, 0], cand[:, 1]]; o = np.argsort(ce)
hard = cand[o[np.clip(np.searchsorted(ce[o], eu[E[:, 0], E[:, 1]]), 0, len(o) - 1)]]
oneway = E[~A[E[:, 1], E[:, 0]]]
res = {'tag': TAG, 'n_edges': int(len(E)), 'n_oneway': int(len(oneway)),
       'edge_len_m_q10_50_90': np.nanquantile(D[A], [.1, .5, .9]).round(0).tolist(),
       'travel_time_s_at_30kmh_q10_50_90': (np.nanquantile(D[A], [.1, .5, .9]) / (30 / 3.6)).round(0).tolist(),
       'sampling_s': 900}
for var in ['flow', 'occ']:
    R = resid(np.load(f'{S}/{var}.npy')); r = {}
    C0, C1, C2 = lagcorr(R, 0), lagcorr(R, 1), lagcorr(R, 2)
    scores = {'corr0': np.abs(C0), 'lag1_max': np.maximum(np.abs(C1), np.abs(C1.T)), 'lag1_dir': C1}
    neg_all = np.argwhere(off & ~A & ~A.T); neg_all = neg_all[rng.choice(len(neg_all), 20000, replace=False)]
    for nm, M in scores.items():
        if nm == 'lag1_dir': continue
        pos = M[E[:, 0], E[:, 1]]
        r[f'E1_auc_{nm}_vs_all'] = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg_all))], np.r_[pos, M[neg_all[:, 0], neg_all[:, 1]]])
        r[f'E1_auc_{nm}_vs_distmatched'] = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(hard))], np.r_[pos, M[hard[:, 0], hard[:, 1]]])
    # E2 direction on one-way edges
    a, b = oneway[:, 0], oneway[:, 1]
    for nm, M in [('lagcorr1', C1), ('lagcorr2', C2)]:
        d = M[a, b] - M[b, a]; r[f'E2_dir_acc_{nm}'] = float((d > 0).mean())
    sub = oneway[rng.choice(len(oneway), min(600, len(oneway)), replace=False)]
    gf = granger(R, sub); gb = granger(R, sub[:, ::-1]); r['E2_dir_acc_granger_p2'] = float((gf > gb).mean())
    # direction by edge length (longer edge -> longer travel time)
    L = D[a, b]; qs = np.nanquantile(L, [0, .5, .9, 1])
    for lo, hi, nm in [(qs[0], qs[1], 'short_half'), (qs[1], qs[2], 'mid'), (qs[2], qs[3] + 1, 'longest10pct')]:
        m = (L >= lo) & (L < hi); r[f'E2_dir_acc_lagcorr1_{nm}'] = float(((C1[a, b] - C1[b, a])[m] > 0).mean())
    # E3 k-hop directed pairs (i reaches j in k hops, j does not reach i within 8)
    for k in [1, 2, 3, 5, 8]:
        pr = np.argwhere((H == k) & (H.T > 8))
        if len(pr) < 30: continue
        pr = pr[rng.choice(len(pr), min(3000, len(pr)), replace=False)]
        r[f'E3_hop{k}_n'] = int(len(pr))
        for lag, M in [(1, C1), (2, C2)]:
            r[f'E3_hop{k}_dir_acc_lag{lag}'] = float(((M[pr[:, 0], pr[:, 1]] - M[pr[:, 1], pr[:, 0]]) > 0).mean())
        r[f'E3_hop{k}_mean_corr0'] = float(np.abs(C0[pr[:, 0], pr[:, 1]]).mean())
    res[var] = {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
    print(var, json.dumps(res[var], indent=1), flush=True)
json.dump(res, open(f'{P}/results/90_dir_feasibility_{TAG}.json', 'w'), indent=1)
print({k: v for k, v in res.items() if k not in ('flow', 'occ')})
