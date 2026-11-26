"""Step 35b: raise WaveAudit precision on the hard errors. Variants:
  base      : current full WaveAudit (waveaudit.featurize)
  +bank     : + wave feature bank (onset/recovery co-event rates, both directions, 2 thresholds x 3 windows)
  +bank+clean: one round of confident-learning label cleaning: after a first cross-fitted pass, the 3% most
              label-inconsistent pairs (edges with lowest s / non-edges with highest s) are dropped from training
              and the model is refit (scores still cross-fitted)
  +bank+bag : average of 5 cross-fitting partitions (variance reduction)
Metrics: AUPRC, P@K, and precision of the top-50 flagged pairs (what the threshold repair actually edits).
Hard cases only: delete/random and add/dist_matched, p in {10,20}%, test seeds 1000-1002."""
import sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, 'scripts'); from common import *; import waveaudit as wa
import os; LIGHT = bool(os.environ.get('LIGHT'))  # light: no label-cleaning variants (memory)
A, V, D, E = load(); I, J = wa.I, wa.J
BK = np.load('results/wave_bank.npz'); bank = np.stack([np.r_[[BK[k][I, J], BK[k][J, I]]] for k in BK.files], 0).reshape(-1, len(I)).T


def fit_cf(X, y, k=5, seed=0, keep=None):
    fold = np.random.default_rng(seed).integers(0, k, len(y)); s = np.zeros(len(y)); keep = np.ones(len(y), bool) if keep is None else keep
    for f in range(k):
        tr = (fold != f) & keep
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=seed)
        clf.fit(X[tr], y[tr]); s[fold == f] = clf.predict_proba(X[fold == f])[:, 1]
    return s


def to_mat(s): S = np.zeros((N, N)); S[I, J] = s; return S


def top_prec(S, lab, cand, mode, n=50):
    s = S[cand]; y = lab[cand]; s = -s if mode == 'add' else s; return y[np.argsort(-s)[:n]].mean()


rows = []
for mode, sampling in [('delete', 'random'), ('add', 'dist_matched')]:
    for p in [0.1, 0.2]:
        for seed in range(1000, 1003):
            Ac, lab, cand = corrupt(A, mode, p, seed, sampling, E)
            X0 = wa.featurize(Ac); Xb = np.hstack([X0, bank]); y = ((Ac > 0) & OFF)[I, J].astype(int)
            V_ = {}
            V_['base'] = fit_cf(X0, y)
            V_['+bank'] = fit_cf(Xb, y)
            if not LIGHT:
                s1 = V_['+bank']; incons = np.where(y == 1, 1 - s1, s1)  # label inconsistency
                keep = incons < np.quantile(incons, 0.97); V_['+bank+clean'] = fit_cf(Xb, y, keep=keep)
            V_['+bank+bag'] = np.mean([V_['+bank']] + [fit_cf(Xb, y, seed=s) for s in range(1, 5)], 0)
            for n, s in V_.items():
                S = to_mat(s); rows.append(dict(mode=mode, sampling=sampling, p=p, seed=seed, method=n, P50=top_prec(S, lab, cand, mode), **detect_metrics(S, lab, cand, mode)))
            print(mode, sampling, p, seed, {r['method']: round(r['AUPRC'], 3) for r in rows[-len(V_):]}, flush=True)
R = pd.DataFrame(rows); R.to_csv('results/23_precision.csv', index=False)
print(R.groupby(['mode', 'sampling', 'p', 'method'])[['AUPRC', 'P@K', 'P50']].mean().round(3).to_string())
