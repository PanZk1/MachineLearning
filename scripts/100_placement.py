"""Decision pilot: which sensors can a road authority DECOMMISSION (or leave unrepaired), and what does it cost?
Removed sensors keep their history, so each one is estimated from (own train-period time-of-week profile) + the
residual of its nearest KEPT neighbours.  Selection uses the validation period, error is reported on the test period.

Splits (same as 79/82): train = first 70 % (GO-MO) / 60 % (PEMS), val = up to 80 %, test = last 20 %.
Estimators for a removed sensor j with neighbour set nb (kept sensors at minimal hop distance <= MAXHOP, else none):
  tow    own train-period time-of-week profile (no neighbours: "history only")
  resid  tow_j + beta_j * (mean_obs(V[nb]) - mean_obs(tow[nb]))      beta_j fitted on train (least squares)
  cal    a_j * mean_obs(V[nb]) + b_j                                   fitted on train
Neighbour rules: graph (hop distance on the undirected road graph) | euclid (same COUNT, straight-line nearest kept; GO-MO only).
Removal policies (fractions FR): random (10 seeds) | lowflow (smallest mean flow first) | oneshot (lowest val error with all
others kept) | greedy (each step removes the sensor whose removal adds the least total val error, incl. effects on
already-removed sensors that used it as neighbour).
Metrics (test, removed sensors only, observed steps): MAE, rel = MAE / mean flow of the removed sensors, and
net = summed MAE / N (network-average error with kept sensors exact).
Usage: 100_placement.py [DATASET ...] -> results/100_placement.json"""
import json, sys, time, numpy as np, pandas as pd
from scipy.sparse.csgraph import shortest_path

P = '/home/pzhou27/project/ML_task'; MAXHOP = 4; FR = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]; NRAND = 10


def load(name):
    if name.startswith('PEMS'):
        V = np.load(f'{P}/data/pems_raw/astgcn/data/{name}/pems{name[-2:]}.npz')['data'][..., 0].astype(np.float64)
        N = V.shape[1]; E = pd.read_csv(f'{P}/data/pems_raw/astgcn/data/{name}/distance.csv')
        A = np.zeros((N, N), bool); A[E['from'].values, E['to'].values] = True; xy = None; dt, dow0, trf = 5, {'PEMS04': 0, 'PEMS08': 4}[name], .6
    else:
        S = f'{P}/data/gomo/slice_{name}'; V = np.load(f'{S}/flow.npy').astype(np.float64); g = np.load(f'{S}/graph.npz')
        A = g['A'].astype(bool); xy = g['xy']; dt, dow0, trf = 15, 0, .7
    T, N = V.shape; SPD = 1440 // dt; TR, TE = int(T * trf), int(T * .8)
    tow = (np.arange(T) + dow0 * SPD) % (7 * SPD); obs = V > 0
    prof = np.zeros((7 * SPD, N))
    for s in range(7 * SPD):
        m = tow[:TR] == s; prof[s] = (V[:TR][m] * obs[:TR][m]).sum(0) / np.maximum(obs[:TR][m].sum(0), 1)
    U = A | A.T; np.fill_diagonal(U, False)
    D = shortest_path(U.astype(float), unweighted=True)
    Eu = None if xy is None else np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    return dict(V=V, Pf=prof[tow], TR=TR, TE=TE, D=D, Eu=Eu, N=N)


class Est:
    def __init__(s, d): s.d = d; s.cache = {}

    def preds(s, j, nb):
        """returns dict estimator -> full-length prediction for sensor j (fit on train)."""
        d = s.d; V, Pf, TR = d['V'], d['Pf'], d['TR']; tw = Pf[:, j]; out = {'tow': tw}
        if len(nb) == 0: out['resid'] = out['cal'] = tw; return out
        X = V[:, nb]; M = X > 0; c = M.sum(1); ok = c > 0
        m = (X * M).sum(1) / np.maximum(c, 1); mt = (Pf[:, nb] * M).sum(1) / np.maximum(c, 1); r = np.where(ok, m - mt, 0.0)
        y = V[:TR, j]; f = (y > 0) & ok[:TR]
        if f.sum() < 20: out['resid'] = out['cal'] = tw; return out
        yr = y[f] - tw[:TR][f]; rr = r[:TR][f]; beta = (rr @ yr) / max(rr @ rr, 1e-9)
        out['resid'] = tw + beta * r
        Xa = np.stack([m[:TR][f], np.ones(f.sum())], 1); a, b = np.linalg.lstsq(Xa, y[f], rcond=None)[0]
        out['cal'] = np.where(ok, a * m + b, tw)
        return out

    def err(s, j, nb, lo, hi, est='resid'):
        key = (j, tuple(nb), lo, est)
        if key not in s.cache:
            y = s.d['V'][lo:hi, j]; m = y > 0; p = s.preds(j, nb)[est][lo:hi]
            s.cache[key] = (float(np.abs(p - y)[m].sum()), int(m.sum()))
        return s.cache[key]


def nbrs(d, j, kept, rule):
    K = np.asarray(kept); K = K[K != j]
    if len(K) == 0: return []
    dh = d['D'][j, K]; mn = dh.min()
    g = sorted(K[dh == mn].tolist()) if mn <= MAXHOP else []
    if rule == 'graph': return g
    k = max(len(g), 1); return sorted(K[np.argsort(d['Eu'][j, K])[:k]].tolist())


def evaluate(d, E, removed, rule, lo, hi):
    kept = np.setdiff1d(np.arange(d['N']), removed); res = {}
    fl = d['V'][lo:hi]; mf = (fl * (fl > 0)).sum(0) / np.maximum((fl > 0).sum(0), 1)
    for est in ['tow', 'resid', 'cal']:
        S = 0.0; n = 0; per = []
        for j in removed:
            e, c = E.err(j, nbrs(d, j, kept, rule), lo, hi, est); S += e; n += c; per.append(e / max(c, 1))
        res[est] = dict(mae=S / max(n, 1), rel=(S / max(n, 1)) / max(mf[removed].mean(), 1e-9), net=float(np.sum(per) / d['N']))
    return res


def greedy(d, E, rule, nmax):
    # removing a kept sensor c can only change nb(i) of removed sensors i that currently USE c (no new sensor becomes closer)
    lo, hi = d['TR'], d['TE']; N = d['N']; kept = list(range(N)); removed = []; cur = {}; order = []
    for step in range(nmax):
        users = {}
        for i in removed:
            for c in cur[i][0]: users.setdefault(c, []).append(i)
        best, bc = None, np.inf
        for c in kept:
            k2 = [x for x in kept if x != c]; e, n = E.err(c, nbrs(d, c, k2, rule), lo, hi); cost = e / max(n, 1)
            for i in users.get(c, []):
                e2, n2 = E.err(i, nbrs(d, i, k2, rule), lo, hi); cost += e2 / max(n2, 1) - cur[i][1]
            if cost < bc: bc, best = cost, c
        kept.remove(best); removed.append(best); order.append(best)
        for i in removed:
            nb = nbrs(d, i, kept, rule); e, n = E.err(i, nb, lo, hi); cur[i] = (nb, e / max(n, 1))
    return order


def run(name):
    t0 = time.time(); d = load(name); N = d['N']; E = Est(d); T = len(d['V']); out = dict(N=N, curves={})
    rules = ['graph'] + ([] if d['Eu'] is None else ['euclid'])
    ns = [int(round(f * N)) for f in FR]; tlo, thi = d['TE'], T
    for rule in rules:
        C = {}
        rs = []
        for h in range(NRAND):
            perm = np.random.default_rng(1000 + h).permutation(N); rs.append([evaluate(d, E, perm[:n], rule, tlo, thi) for n in ns])
        C['random'] = [{est: {m: float(np.mean([r[i][est][m] for r in rs])) for m in ['mae', 'rel', 'net']} for est in rs[0][0]} for i in range(len(ns))]
        fl = d['V'][:d['TR']]; mf = (fl * (fl > 0)).sum(0) / np.maximum((fl > 0).sum(0), 1)
        C['lowflow'] = [evaluate(d, E, np.argsort(mf)[:n], rule, tlo, thi) for n in ns]
        one = np.array([(lambda e: e[0] / max(e[1], 1))(E.err(j, nbrs(d, j, range(N), rule), d['TR'], d['TE'])) for j in range(N)])
        C['oneshot'] = [evaluate(d, E, np.argsort(one)[:n], rule, tlo, thi) for n in ns]
        order = greedy(d, E, rule, max(ns)); out[f'greedy_order_{rule}'] = [int(x) for x in order]
        C['greedy'] = [evaluate(d, E, np.array(order[:n]), rule, tlo, thi) for n in ns]
        out['curves'][rule] = C
        print(f'\n[{name}] rule={rule}  ({time.time() - t0:.0f}s)')
        for pol, cur in C.items():
            print(f'  {pol:8s} ' + '  '.join(f'{f:.1f}:{c["resid"]["mae"]:7.1f}/{c["resid"]["rel"]:.3f}/{c["tow"]["mae"]:7.1f}' for f, c in zip(FR, cur)))
    out['fractions'] = FR
    return out


if __name__ == '__main__':
    names = sys.argv[1:] or ['h1_c500_dense', 'PEMS04', 'PEMS08']; path = f'{P}/results/100_placement.json'
    try: R = json.load(open(path))
    except Exception: R = {}
    for nm in names: R[nm] = run(nm); json.dump(R, open(path, 'w'), indent=1)
