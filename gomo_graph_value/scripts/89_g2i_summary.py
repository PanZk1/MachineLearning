"""Summarise 88 G2I runs against the paired baselines on the SAME held-out splits (rng 777+h):
non-learned nbr_graph / knn_euclid / global_tow (recomputed here exactly as 79, per split) and kriging SOTA (86 results).
Per dataset x method: mean +- std over splits of raw MAE, shape MAE, Pearson r; paired difference vs G2I-full with 95 % CI.
Usage: 89_g2i_summary.py [DATASET ...] -> results/89_g2i_summary.json"""
import sys, os, json, glob, collections, numpy as np, pandas as pd
from scipy import stats
P = '/home/pzhou27/project/ML_task'; R = f'{P}/results'
DSS = sys.argv[1:] or ['gomo', 'PEMS04', 'PEMS08']


def mets(Pd, Y):  # == 79 / 86 / 88
    ec = nc = 0; r = []
    for j in range(Y.shape[1]):
        m = Y[:, j] > 0; p, y = Pd[m, j], Y[m, j]
        if len(y) < 10: continue
        Xa = np.stack([p, np.ones_like(p)], 1); cf = np.linalg.lstsq(Xa, y, rcond=None)[0]; ec += np.abs(Xa @ cf - y).sum(); nc += len(y)
        r.append(np.corrcoef(p, y)[0, 1] if p.std() > 1e-9 else np.nan)
    m = Y > 0
    return dict(raw=float(np.abs(Pd - Y)[m].mean()), shape=float(ec / nc), corr=float(np.nanmean(r)))


def load(DS):  # == 86 data
    if DS.startswith('PEMS'):
        V = np.load(f'{P}/data/pems_raw/astgcn/data/{DS}/pems{DS[-2:]}.npz')['data'][..., 0].astype(np.float32); N = V.shape[1]
        E = pd.read_csv(f'{P}/data/pems_raw/astgcn/data/{DS}/distance.csv'); A = np.zeros((N, N), bool); A[E['from'].values, E['to'].values] = True
        return V, A, None, 5, (.6, .8), {'PEMS04': 0, 'PEMS08': 4}[DS]
    S = f'{P}/data/gomo/slice_' + (DS[5:] if DS.startswith('gomo_') else 'h1_c500_dense'); g = np.load(f'{S}/graph.npz')
    return np.load(f'{S}/flow.npy').astype(np.float32), g['A'].astype(bool), g['xy'], 15, (.7, .8), 0


def baselines(DS, h):  # non-learned estimators of 79 on split h (current values of seen sensors at the same step)
    V, A, xy, DT, SPL, dow0 = load(DS); N = V.shape[1]; T = len(V); TR, VA = int(T * SPL[0]), int(T * SPL[1])
    hm = np.zeros(N, bool); hm[np.random.default_rng(777 + h).permutation(N)[:int(round(.2 * N))]] = True
    new, seen = np.nonzero(hm)[0], np.nonzero(~hm)[0]; U = A | A.T; U2 = ((U.astype(int) @ U.astype(int)) > 0) | U
    SPD = 1440 // DT; tow = (np.arange(T) + dow0 * SPD) % (7 * SPD); Vs = V[:, seen]; O = Vs > 0
    prof = np.array([(Vs[:TR][tow[:TR] == s] * O[:TR][tow[:TR] == s]).sum() / max(O[:TR][tow[:TR] == s].sum(), 1) for s in range(7 * SPD)])
    Vte, Gte, Y = V[VA:], prof[tow[VA:]], V[VA:][:, new]
    def avg(nb): X = Vte[:, nb]; M = X > 0; return np.where(M.any(1), (X * M).sum(1) / np.maximum(M.sum(1), 1), Gte)
    est = collections.defaultdict(list)
    for j in new:
        nb = seen[U[j, seen]]
        if len(nb) == 0: nb = seen[U2[j, seen]]
        est['nbr_graph'].append(avg(nb) if len(nb) else Gte); est['global_tow'].append(Gte)
        if xy is not None:
            est['knn_euclid'].append(avg(seen[np.argsort(np.linalg.norm(xy[seen] - xy[j], axis=1))[:4]]))
    return {k: mets(np.stack(v, 1), Y) for k, v in est.items()}


out = {}
for DS in DSS:
    M = collections.defaultdict(dict)  # method -> split -> metrics
    for f in glob.glob(f'{R}/g2i/{DS}__*__h*__s0.json'):
        d = json.load(open(f)); M[f'G2I-{d["var"]}'][d['split']] = d['test']
    kds = {'gomo': 'gomo'}.get(DS, DS)
    for f in sorted(glob.glob(f'{R}/kriging/{kds}__*.json'), key=os.path.getmtime):
        d = json.load(open(f)); M[f'{d["model"].upper()}-{d["rel"]}'][d['split']] = d['test']
    splits = sorted(M.get('G2I-full', {}))
    for h in splits:
        for k, v in baselines(DS, h).items(): M[k][h] = v
    ref = M.get('G2I-full', {}); res = {}
    print(f'\n[{DS}] splits with G2I-full: {splits}')
    print(f'{"method":18s} {"n":>3s} {"raw":>14s} {"shape":>14s} {"corr":>12s}   paired (method - G2I-full) raw / shape [95% CI]')
    for m in sorted(M, key=lambda k: (not k.startswith('G2I'), k)):
        hs = sorted(M[m]); row = {'n': len(hs)}
        for k in ('raw', 'shape', 'corr'): v = [M[m][h][k] for h in hs]; row[k] = (float(np.mean(v)), float(np.std(v)))
        pair = [h for h in hs if h in ref]; txt = ''
        if m != 'G2I-full' and len(pair) >= 3:
            for k in ('raw', 'shape'):
                dd = np.array([M[m][h][k] - ref[h][k] for h in pair]); ci = stats.t.ppf(.975, len(dd) - 1) * dd.std(ddof=1) / np.sqrt(len(dd))
                row[f'diff_{k}'] = (float(dd.mean()), float(dd.mean() - ci), float(dd.mean() + ci), len(dd)); txt += f'  {k} {dd.mean():+7.1f} [{dd.mean() - ci:+6.1f},{dd.mean() + ci:+6.1f}]'
        res[m] = row
        print(f'{m:18s} {len(hs):3d} {row["raw"][0]:8.1f}±{row["raw"][1]:5.1f} {row["shape"][0]:8.1f}±{row["shape"][1]:5.1f} {row["corr"][0]:6.3f}±{row["corr"][1]:.3f}{txt}')
    out[DS] = res
json.dump(out, open(f'{R}/89_g2i_summary.json', 'w'), indent=1)
