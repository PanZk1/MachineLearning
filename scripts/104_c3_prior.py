"""C3 upgrade: road-graph neighbour mean as a PRIOR + a learned correction (virtual sensing of never-observed sensors).
Same protocol as 79 (10 random 20 % hold-out splits, rng 777+h; test = last 20 %; train = first 70 % GO-MO / 60 % PEMS).
For a new sensor j at time t the prior is nbr_graph (mean of currently observed 1-hop road-graph neighbours; 2 hops; else
network time-of-week mean).  A gradient-boosted model (absolute-error loss) learns y from:
  prior p(t), p(t-1..t-4), knn_euclid mean (GO-MO), global time-of-week mean G(t), neighbours' train-period mean level,
  neighbour count + source (1/2 hop/global), time of day (sin/cos), day of week, and static metadata (GO-MO: lanes,
  max speed, road class from the matcher).  No feature uses the target sensor's own data.
Training rows come ONLY from SEEN sensors in the TRAIN period, each with its prior rebuilt from the other seen sensors
(leave-one-out) -> exactly what a new sensor gets at test time.  Variants:
  prior            = nbr_graph (79)
  gbdt_prior       = full feature set
  gbdt_noprior     = same model without any road-graph feature (knn/global/meta/time only) -> is the graph prior needed?
  prior_rescaled   = prior * exp(g(static)): a sensor-level GBDT predicts log(own train level / train mean of its prior) from
                     static features only (metadata, neighbour count/source/level, knn level).  Shape MAE is invariant to
                     a per-sensor affine map, so this keeps the prior's shape exactly and only fixes the LEVEL.
Metrics on held-out sensors, test period: raw MAE, shape MAE (per-sensor affine fit, as 79), corr.  Paired split-level
differences vs prior with 95 % t-CI (9 dof) + node-level bootstrap CI pooled over splits.
Usage: 104_c3_prior.py [DATASET|dt ...] (default h1_c500_dense|15 PEMS04|15 PEMS08|15) -> results/104_c3_prior.json"""
import sys, json, time, numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
P = '/home/pzhou27/project/ML_task'; NSPLIT, FRAC, NROW = 10, 0.2, 400_000


def load(name, dt):
    meta = None
    if name.startswith('PEMS'):
        V = np.load(f'{P}/data/pems_raw/astgcn/data/{name}/pems{name[-2:]}.npz')['data'][..., 0].astype(np.float64)
        N = V.shape[1]; E = pd.read_csv(f'{P}/data/pems_raw/astgcn/data/{name}/distance.csv')
        A = np.zeros((N, N), bool); A[E['from'].values, E['to'].values] = True; xy = None; base, dow0, trf = 5, {'PEMS04': 0, 'PEMS08': 4}[name], .6
    else:
        S = f'{P}/data/gomo/slice_{name}'; V = np.load(f'{S}/flow.npy').astype(np.float64); g = np.load(f'{S}/graph.npz')
        A = g['A'].astype(bool); xy = g['xy']; base, dow0, trf = 15, 0, .7
        m = pd.read_csv(f'{P}/data/gomo/raw/traffic_sensors.csv').set_index('id').reindex(g['ids'])
        hw = pd.read_csv(f'{P}/data/gomo/sensor_to_rng.csv').set_index('sensor_id').reindex(g['ids'])['highway'].astype(str)
        rank = {'motorway': 0, 'motorway_link': 1, 'trunk': 2, 'trunk_link': 3, 'primary': 4, 'primary_link': 5, 'secondary': 6, 'secondary_link': 7, 'tertiary': 8}
        meta = np.stack([m.lanes.fillna(-1).values, m.max_speed.fillna(-1).values, hw.map(rank).fillna(9).values], 1)
    k = dt // base; N = V.shape[1]; T0 = (len(V) // k) * k; B = V[:T0].reshape(-1, k, N); c = (B > 0).sum(1)
    V = np.where(c > 0, B.sum(1) / np.maximum(c, 1), 0.0); T = len(V); SPD = 1440 // dt
    TR, TE = int(T * trf), int(T * .8); tow = (np.arange(T) + dow0 * SPD) % (7 * SPD); obs = V > 0
    G = np.array([(V[:TR][tow[:TR] == s] * obs[:TR][tow[:TR] == s]).sum() / max(obs[:TR][tow[:TR] == s].sum(), 1) for s in range(7 * SPD)])
    U = A | A.T; np.fill_diagonal(U, False)
    return dict(V=V, U=U, xy=xy, G=G[tow], tow=tow, SPD=SPD, TR=TR, TE=TE, meta=meta, N=N)


def avg(V, nb):
    X = V[:, nb]; M = X > 0; return (X * M).sum(1) / np.maximum(M.sum(1), 1), M.any(1)


def feats(d, j, seen, lvl, graph=True):
    """feature matrix (T, F) for sensor j using only sensors in `seen` (j itself never used)."""
    V, U, G = d['V'], d['U'], d['G']; seen = seen[seen != j]; U2 = (U[j].astype(int) @ U.astype(int) > 0) | U[j]
    nb = seen[U[j, seen]]; how = 1
    if len(nb) == 0: nb = seen[U2[seen]]; how = 2
    if len(nb): p, ok = avg(V, nb); p = np.where(ok, p, G)
    else: p, how = G.copy(), 0
    cols = []
    if graph:
        lag = [np.r_[p[:1].repeat(i), p[:-i]] for i in range(1, 5)]
        cols += [p, *lag, np.full(len(p), len(nb)), np.full(len(p), how), np.full(len(p), lvl[nb].mean() if len(nb) else lvl[seen].mean())]
    if d['xy'] is not None:
        o = seen[np.argsort(np.linalg.norm(d['xy'][seen] - d['xy'][j], axis=1))[:4]]; q, okq = avg(V, o)
        cols += [np.where(okq, q, G), np.full(len(p), lvl[o].mean())]
    tod = d['tow'] % d['SPD'] / d['SPD']; cols += [G, np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod), d['tow'] // d['SPD']]
    if d['meta'] is not None: cols += [np.full(len(p), x) for x in d['meta'][j]]
    return np.stack(cols, 1), p


def mets(Pd, Y):
    raw, shp, cor = [], [], []
    for j in range(Y.shape[1]):
        m = Y[:, j] > 0; p, y = Pd[m, j], Y[m, j]
        if len(y) < 10: raw.append(np.nan); shp.append(np.nan); cor.append(np.nan); continue
        Xa = np.stack([p, np.ones_like(p)], 1); cf = np.linalg.lstsq(Xa, y, rcond=None)[0]
        raw.append(np.abs(p - y).mean()); shp.append(np.abs(Xa @ cf - y).mean()); cor.append(np.corrcoef(p, y)[0, 1] if p.std() > 1e-9 else np.nan)
    return np.array(raw), np.array(shp), np.array(cor), np.array([(Y[:, j] > 0).sum() for j in range(Y.shape[1])])


out = {}
args = sys.argv[1:] or ['h1_c500_dense|15', 'PEMS04|15', 'PEMS08|15']
for a in args:
    name, dt = a.split('|'); dt = int(dt); d = load(name, dt); V, N, TR, TE = d['V'], d['N'], d['TR'], d['TE']; t0 = time.time()
    lvl = np.array([V[:TR, i][V[:TR, i] > 0].mean() if (V[:TR, i] > 0).any() else 0 for i in range(N)])
    S = {m: {'raw': [], 'shape': [], 'corr': []} for m in ['prior', 'gbdt_prior', 'gbdt_noprior', 'prior_rescaled']}; node = {m: [] for m in S}
    for h in range(NSPLIT):
        rng = np.random.default_rng(777 + h); hm = np.zeros(N, bool); hm[rng.permutation(N)[:int(round(FRAC * N))]] = True
        new, seen = np.nonzero(hm)[0], np.nonzero(~hm)[0]; Y = V[TE:, new]; preds = {}
        for var, graph in [('gbdt_prior', True), ('gbdt_noprior', False)]:
            Xs, ys = [], []
            for i in seen:
                X, _ = feats(d, i, seen, lvl, graph); y = V[:TR, i]; m = y > 0; Xs.append(X[:TR][m]); ys.append(y[m])
            X = np.concatenate(Xs); y = np.concatenate(ys); sel = rng.permutation(len(y))[:NROW]
            mdl = HGB(loss='absolute_error', max_iter=300, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=200, random_state=h).fit(X[sel], y[sel])
            preds[var] = np.stack([np.maximum(mdl.predict(feats(d, j, seen, lvl, graph)[0][TE:]), 0) for j in new], 1)
        preds['prior'] = np.stack([feats(d, j, seen, lvl, True)[1][TE:] for j in new], 1)
        st = lambda X: np.r_[X[0, 5:8], X[0, 9:10] if d['xy'] is not None else [], X[0, -3:] if d['meta'] is not None else []]
        Zs, zs = [], []
        for i in seen:
            X, p = feats(d, i, seen, lvl, True); pm = p[:TR][V[:TR, i] > 0].mean() if (V[:TR, i] > 0).any() else 0
            if lvl[i] > 0 and pm > 0: Zs.append(st(X)); zs.append(np.log(lvl[i] / pm))
        g = HGB(loss='absolute_error', max_iter=200, learning_rate=0.05, min_samples_leaf=10, random_state=h).fit(np.array(Zs), np.array(zs))
        cols = []
        for j in new:
            X, p = feats(d, j, seen, lvl, True); cols.append(p[TE:] * np.exp(g.predict(st(X)[None])[0]))
        preds['prior_rescaled'] = np.stack(cols, 1)
        for m, Pd in preds.items():
            r, s, c, w = mets(Pd, Y); ok = ~np.isnan(r)
            S[m]['raw'].append(float(np.average(r[ok], weights=w[ok]))); S[m]['shape'].append(float(np.average(s[ok], weights=w[ok])))
            S[m]['corr'].append(float(np.nanmean(c))); node[m].append(np.stack([r, s], 1))
        print(f'  [{name}|{dt}] split {h}: ' + '  '.join(f'{m} {S[m]["raw"][-1]:.1f}/{S[m]["shape"][-1]:.1f}' for m in S) + f'  ({time.time() - t0:.0f}s)', flush=True)
    res = {m: {k: (float(np.mean(v)), float(np.std(v, ddof=1))) for k, v in d_.items()} for m, d_ in S.items()}; diff = {}
    bs = np.random.default_rng(0)
    for m in ['gbdt_prior', 'gbdt_noprior', 'prior_rescaled']:
        for k in ['raw', 'shape']:
            dd = np.array(S[m][k]) - np.array(S['prior'][k]); se = dd.std(ddof=1) / np.sqrt(len(dd)); t = stats.t.ppf(.975, len(dd) - 1)
            ki = 0 if k == 'raw' else 1; nd = np.concatenate([a[:, ki] - b[:, ki] for a, b in zip(node[m], node['prior'])]); nd = nd[~np.isnan(nd)]
            boot = [nd[bs.integers(0, len(nd), len(nd))].mean() for _ in range(2000)]
            diff[f'{m}-prior|{k}'] = dict(split_mean=float(dd.mean()), split_ci=[float(dd.mean() - t * se), float(dd.mean() + t * se)],
                                          p_t=float(stats.ttest_1samp(dd, 0).pvalue), node_mean=float(nd.mean()),
                                          node_boot_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                          frac_nodes_better=float((nd < 0).mean()))
    out[f'{name}|{dt}'] = dict(res=res, diff=diff)
    print(f'[{name}|{dt}]'); [print(f'  {m:13s} raw {v["raw"][0]:8.2f}+-{v["raw"][1]:5.2f}  shape {v["shape"][0]:8.2f}+-{v["shape"][1]:5.2f}  r {v["corr"][0]:.3f}') for m, v in res.items()]
    [print(f'  {k:24s} {v["split_mean"]:+7.2f} CI [{v["split_ci"][0]:+.2f},{v["split_ci"][1]:+.2f}] p={v["p_t"]:.3g}  nodes better {v["frac_nodes_better"]:.2f}') for k, v in diff.items()]
    json.dump(out, open(f'{P}/results/104_c3_prior.json', 'w'), indent=1)
