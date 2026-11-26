"""Innovation D: self-supervised graph auditing. The corrupted graph G_c is mostly right, so learn
P(edge | pair features) with G_c's own edges as noisy labels, using K-fold cross-fitting over ordered pairs
(a pair is never scored by a model trained on its own label). No reference graph, no injected-error labels.
Feature groups: geo (euclid), data (pearson, winpearson q0.9, resid corr, lagged), wave (W_ij), struct (graph of G_c)."""
import sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, 'scripts'); from common import *
A, V, D, E = load()
B = np.load('results/baseline_scores.npz'); ev = np.load('results/event_scores.npz'); W = np.load('results/wave_direction_W.npy')
pairs = np.argwhere(OFF); I, J = pairs[:, 0], pairs[:, 1]
base_feats = {'euclid': E, 'pearson': B['pearson_masked'], 'winp_q9': ev['winpearson_q0.9'], 'resid': B['resid_corr'],
              'lag_ij': B['lagged_diff_i_to_j'], 'W': W, 'comiss': B['comissing_jaccard']}
extra = {}
if len(sys.argv) > 1:  # optional extra pairwise score files (e.g. CPiRi attention / LOCO): name=path:key
    for a in sys.argv[1:]:
        n, pk = a.split('='); pth, key = pk.split(':'); extra[n] = np.load(pth)[key] if key else np.load(pth)
GROUPS = {'geo': ['euclid'], 'data': ['pearson', 'winp_q9', 'resid', 'lag_ij', 'comiss'], 'wave': ['W'], 'struct': ['rev', 'cn', 'deg'], 'struct_norev': []}
GROUPS['extra'] = list(extra)


def featurize(Ac, use):
    Gc = ((Ac > 0) & OFF).astype(float); F = []
    allf = {**base_feats, **extra}
    for g in use:
        for k in GROUPS[g]:
            if g == 'struct': continue
            M = allf[k]; F += [M[I, J], M[J, I]] if k in ('lag_ij', 'W') else [M[I, J]]
            if k == 'euclid': F.append(np.argsort(np.argsort(E, 1), 1)[I, J])  # kNN rank of j around i
    if 'struct_norev' in use:
        F += [(Gc @ Gc)[I, J], (Gc.T @ Gc)[I, J], (Gc @ Gc.T)[I, J], Gc.sum(1)[I], Gc.sum(0)[J]]
    if 'struct' in use:
        # reverse edge present; common neighbours (2-hop paths) excluding the pair itself; degrees
        F += [Gc[J, I], (Gc @ Gc)[I, J], (Gc.T @ Gc)[I, J], (Gc @ Gc.T)[I, J], Gc.sum(1)[I], Gc.sum(0)[J]]
    return np.stack(F, 1)


def audit(Ac, use, k=5, seed=0):
    X = featurize(Ac, use); y = ((Ac > 0) & OFF)[I, J].astype(int)
    rng = np.random.default_rng(seed); fold = rng.integers(0, k, len(y)); s = np.zeros(len(y))
    for f in range(k):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=seed)
        # structural features of the held-out pair leak its own label only through 'rev'/cn which don't include (i,j) itself
        clf.fit(X[fold != f], y[fold != f]); s[fold == f] = clf.predict_proba(X[fold == f])[:, 1]
    S = np.zeros((N, N)); S[I, J] = s; return S


configs = {'geo': ['geo'], 'data': ['data'], 'data+wave': ['data', 'wave'], 'geo+data': ['geo', 'data'],
           'geo+data+wave': ['geo', 'data', 'wave'], 'geo+data+wave+struct': ['geo', 'data', 'wave', 'struct'],
           'data+wave+struct': ['data', 'wave', 'struct']}
import os
if os.environ.get('ABL') == 'struct':
    configs = {'struct': ['struct'], 'struct_norev': ['struct_norev'], 'geo+data+wave+struct_norev': ['geo', 'data', 'wave', 'struct_norev'],
               'geo+data+wave+struct': ['geo', 'data', 'wave', 'struct']}
if extra:
    configs = {'geo+data+wave+struct': ['geo', 'data', 'wave', 'struct'], '+extra': ['geo', 'data', 'wave', 'struct', 'extra'],
               'extra only': ['extra'], 'data+extra': ['data', 'extra']}
rows = []
for mode, sampling in [('delete', 'random'), ('add', 'random'), ('add', 'dist_matched')]:
    for p in [0.05, 0.1, 0.2]:
        for seed in range(1000, 1003):
            Ac, lab, cand = corrupt(A, mode, p, seed, sampling, E)
            for cn, use in configs.items():
                rows.append(dict(mode=mode, sampling=sampling, p=p, seed=seed, method=cn, **detect_metrics(audit(Ac, use), lab, cand, mode)))
        print(mode, sampling, p, flush=True)
R = pd.DataFrame(rows); R.to_csv(f'results/16_ssl_audit{"_extra" if extra else ""}{os.environ.get("ABL", "")}.csv', index=False)
pd.set_option('display.width', 250)
for m in ['AUPRC', 'P@K']: print('\n==', m); print(R.groupby(['mode', 'sampling', 'method', 'p'])[m].mean().unstack('p').round(3))
