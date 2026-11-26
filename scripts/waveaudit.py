"""WaveAudit as an importable function (same features/model as 16_self_supervised_audit.py, full config)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from common import OFF, N, load

_A, _V, _D, E = load()
B = np.load('results/baseline_scores.npz'); ev = np.load('results/event_scores.npz'); W = np.load('results/wave_direction_W.npy')
pairs = np.argwhere(OFF); I, J = pairs[:, 0], pairs[:, 1]
FEATS = {'euclid': E, 'pearson': B['pearson_masked'], 'winp_q9': ev['winpearson_q0.9'], 'resid': B['resid_corr'],
         'lag_ij': B['lagged_diff_i_to_j'], 'W': W, 'comiss': B['comissing_jaccard']}
KNN = np.argsort(np.argsort(E, 1), 1)


def featurize(Ac):
    Gc = ((Ac > 0) & OFF).astype(float); F = []
    for k, M in FEATS.items():
        F += [M[I, J], M[J, I]] if k in ('lag_ij', 'W') else [M[I, J]]
        if k == 'euclid': F.append(KNN[I, J])
    F += [Gc[J, I], (Gc @ Gc)[I, J], (Gc.T @ Gc)[I, J], (Gc @ Gc.T)[I, J], Gc.sum(1)[I], Gc.sum(0)[J]]
    return np.stack(F, 1)


def audit(Ac, k=5, seed=0):
    X = featurize(Ac); y = ((Ac > 0) & OFF)[I, J].astype(int)
    fold = np.random.default_rng(seed).integers(0, k, len(y)); s = np.zeros(len(y))
    for f in range(k):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=seed)
        clf.fit(X[fold != f], y[fold != f]); s[fold == f] = clf.predict_proba(X[fold == f])[:, 1]
    S = np.zeros((N, N)); S[I, J] = s; return S
