"""Replication of claim C3 (current state of NEVER-observed sensors is best estimated from road-graph neighbours) on
other GO-MO slices (different sensor sets / graph constructions) and on PEMS04 / PEMS08 (freeway, other country).
Non-learned estimators only (the 78 learned models need Sundial caches; on GO-MO none of them beat nbr_graph anyway).
For each dataset: 10 random 20 % hold-out splits; test period = last 20 % (same chronological split as 82);
target = the held-out sensors' value at each test step (current-state estimation / virtual sensing).
  nbr_graph   mean of the currently observed road-graph neighbours (undirected, 1 hop; if none: 2 hops; else global)
  knn_euclid  mean of the 4 straight-line-nearest observed sensors                  (GO-MO only: PEMS has no coordinates)
  knn_match   mean of k straight-line-nearest observed sensors, k = that sensor's number of graph neighbours
              (controls for neighbour COUNT: graph vs geometry with the same k)       (GO-MO only)
  rand_seen   mean of k RANDOM observed sensors, k = number of graph neighbours (no spatial information)
  global_tow  network-wide train-period time-of-week mean profile
Metrics per held-out sensor, pooled: raw MAE, shape MAE (per-sensor least-squares affine calibration a*p+b), Pearson r.
Paired differences vs nbr_graph across splits -> mean and 95 % CI (t, 9 dof).
Usage: 79_newsensor_replicate.py -> results/79_newsensor_replicate.json"""
import json, numpy as np, pandas as pd
from collections import defaultdict
from scipy import stats
P = '/home/pzhou27/project/ML_task'; NSPLIT, FRAC = 10, 0.2
GOMO = ['h1_c500_dense', 'h1_c500_learned', 'h1_hwy', 'h1_urb', 'sw_h1_500_nearest_g0.6', 'sw_h1_200_nearest_g0.95', 'c200_learned']


def load(name, dt):
    if name.startswith('PEMS'):
        V = np.load(f'{P}/data/pems_raw/astgcn/data/{name}/pems{name[-2:]}.npz')['data'][..., 0].astype(np.float64)
        N = V.shape[1]; E = pd.read_csv(f'{P}/data/pems_raw/astgcn/data/{name}/distance.csv')
        A = np.zeros((N, N), bool); A[E['from'].values, E['to'].values] = True; xy = None; base, split, dow0 = 5, .8, {'PEMS04': 0, 'PEMS08': 4}[name]
    else:
        S = f'{P}/data/gomo/slice_{name}'; V = np.load(f'{S}/flow.npy').astype(np.float64); g = np.load(f'{S}/graph.npz')
        A = g['A'].astype(bool); xy = g['xy']; base, split, dow0 = 15, .8, 0
    k = dt // base; N = V.shape[1]; T0 = (len(V) // k) * k; B = V[:T0].reshape(-1, k, N); c = (B > 0).sum(1)
    V = np.where(c > 0, B.sum(1) / np.maximum(c, 1), 0.0); T = len(V); SPD = 1440 // dt
    TR = int(T * (0.6 if name.startswith('PEMS') else 0.7)); TE = int(T * split)
    tow = (np.arange(T) + dow0 * SPD) % (7 * SPD); obs = V > 0
    G = np.array([(V[:TR][tow[:TR] == s] * obs[:TR][tow[:TR] == s]).sum() / max(obs[:TR][tow[:TR] == s].sum(), 1) for s in range(7 * SPD)])
    return V[TE:], A | A.T, xy, G[tow[TE:]]


def mets(Pd, Y):  # Pd, Y: (T, n)
    ae = []; ec = nc = 0; r = []
    for j in range(Y.shape[1]):
        m = Y[:, j] > 0; p, y = Pd[m, j], Y[m, j]
        if len(y) < 10: continue
        Xa = np.stack([p, np.ones_like(p)], 1); cf = np.linalg.lstsq(Xa, y, rcond=None)[0]; ec += np.abs(Xa @ cf - y).sum(); nc += len(y)
        r.append(np.corrcoef(p, y)[0, 1] if p.std() > 1e-9 else np.nan)
    m = Y > 0
    return dict(raw=float(np.abs(Pd - Y)[m].mean()), shape=float(ec / nc), corr=float(np.nanmean(r)))


def avg(Vte, nb):  # mean of currently observed members of nb, per time step
    X = Vte[:, nb]; M = X > 0; return (X * M).sum(1) / np.maximum(M.sum(1), 1), M.any(1)


out = {}
for name, dt in [(g, 15) for g in GOMO] + [('PEMS04', 5), ('PEMS08', 5), ('PEMS04', 15), ('PEMS08', 15)]:
    Vte, U, xy, Gte = load(name, dt); N = Vte.shape[1]; R = defaultdict(lambda: defaultdict(list)); fb = []
    Eu = None if xy is None else np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    for h in range(NSPLIT):
        rng = np.random.default_rng(777 + h); hm = np.zeros(N, bool); hm[rng.permutation(N)[:int(round(FRAC * N))]] = True
        new, seen = np.nonzero(hm)[0], np.nonzero(~hm)[0]; U2 = (U.astype(int) @ U.astype(int) > 0) | U
        est = defaultdict(list); Y = Vte[:, new]
        for j in new:
            nb = seen[U[j, seen]]; how = 1
            if len(nb) == 0: nb = seen[U2[j, seen]]; how = 2
            kk = max(len(nb), 1); fb.append(how if len(nb) else 0)
            p, ok = avg(Vte, nb) if len(nb) else (Gte.copy(), np.ones(len(Vte), bool))
            est['nbr_graph'].append(np.where(ok, p, Gte))
            if Eu is not None:
                order = seen[np.argsort(Eu[j, seen])]
                for nm, kn in [('knn_euclid', 4), ('knn_match', kk)]:
                    p2, ok2 = avg(Vte, order[:kn]); est[nm].append(np.where(ok2, p2, Gte))
            p3, ok3 = avg(Vte, rng.choice(seen, kk, replace=False)); est['rand_seen'].append(np.where(ok3, p3, Gte))
            est['global_tow'].append(Gte)
        for nm, cols in est.items():
            for k_, v in mets(np.stack(cols, 1), Y).items(): R[nm][k_].append(v)
    res = {nm: {k_: (float(np.mean(v)), float(np.std(v, ddof=1))) for k_, v in d.items()} for nm, d in R.items()}
    diff = {}
    for nm in R:
        if nm == 'nbr_graph': continue
        for k_ in ['raw', 'shape']:
            d = np.array(R[nm][k_]) - np.array(R['nbr_graph'][k_]); se = d.std(ddof=1) / np.sqrt(len(d)); t = stats.t.ppf(.975, len(d) - 1)
            diff[f'{nm}-nbr_graph|{k_}'] = (float(d.mean()), float(d.mean() - t * se), float(d.mean() + t * se))
    fbc = np.bincount(fb, minlength=3) / len(fb)
    key = f'{name}|{dt}'; out[key] = dict(N=N, edges_undirected=int(U.sum() // 2), mean_deg=float(U.sum(1).mean()), res=res, diff_vs_nbr=diff,
                                         nbr_source_frac={'1hop': float(fbc[1]), '2hop': float(fbc[2]), 'global': float(fbc[0])})
    print(f'\n[{key}] N={N} deg={U.sum(1).mean():.1f}  nbr source 1hop/2hop/global {fbc[1]:.2f}/{fbc[2]:.2f}/{fbc[0]:.2f}')
    for nm, d in res.items(): print(f'  {nm:11s} raw {d["raw"][0]:8.2f}+-{d["raw"][1]:5.2f}  shape {d["shape"][0]:8.2f}+-{d["shape"][1]:5.2f}  r {d["corr"][0]:.3f}')
    for k_, v in diff.items(): print(f'  {k_:28s} {v[0]:+8.2f}  CI [{v[1]:+.2f}, {v[2]:+.2f}]')
ids = {g: set(np.load(f'{P}/data/gomo/slice_{g}/graph.npz')['ids'].tolist()) for g in GOMO}
out['_sensor_overlap_with_main'] = {g: len(ids[g] & ids['h1_c500_dense']) / len(ids[g]) for g in GOMO}
print('\nshare of sensors also in h1_c500_dense:', {g: round(v, 2) for g, v in out['_sensor_overlap_with_main'].items()})
json.dump(out, open(f'{P}/results/79_newsensor_replicate.json', 'w'), indent=1)
