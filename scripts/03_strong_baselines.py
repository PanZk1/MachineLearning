"""Step 4: stronger data-only baselines a reviewer would demand:
deseasonalized residual correlation, lagged residual corr, partial correlation (precision matrix)."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, 'scripts'); from common import *
from sklearn.metrics import roc_auc_score
A, V, D, E = load()
X = V.astype(np.float64).copy(); X[X == 0] = np.nan
tod = np.arange(T) % 288; dow = (np.arange(T) // 288 + 3) % 7  # 2012-03-01 = Thursday
wk = tod + 288 * (dow >= 5)  # weekday/weekend x time-of-day profile
prof = np.zeros((576, N))
for b in range(576):
    m = wk[:TR] == b; prof[b] = np.nanmedian(X[:TR][m], 0)
R = X - prof[wk]
Rtr = R[:TR]
S = dict(np.load('results/baseline_scores.npz'))
S['resid_corr'] = pd.DataFrame(Rtr).corr(min_periods=1000).fillna(0).values
Rf = np.nan_to_num((Rtr - np.nanmean(Rtr, 0)) / np.nanstd(Rtr, 0))
best = np.full((N, N), -1.0)
for lag in range(0, 7):
    C = Rf[:len(Rf) - lag].T @ Rf[lag:] / (len(Rf) - lag)
    best = np.maximum(best, np.maximum(C, C.T) if lag == 0 else C)
S['resid_lagged_sym'] = np.maximum(best, best.T)
C0 = np.corrcoef(Rf.T); P = np.linalg.inv(C0 + 0.05 * np.eye(N)); d = np.sqrt(np.diag(P))
S['resid_partial_corr'] = -P / d[:, None] / d[None]
np.savez('results/baseline_scores.npz', **S)
np.save('data/season_profile.npy', prof)
edge = (A > 0) & OFF; non = (A == 0) & OFF
print('ROC-AUC edge vs non-edge (global separability):')
for k, s in S.items():
    y = np.r_[np.ones(edge.sum()), np.zeros(non.sum())]; print(f'  {k:28s} {roc_auc_score(y, np.r_[s[edge], s[non]]):.3f}')
rows = []
for mode, sampling in [('delete', 'random'), ('add', 'random'), ('add', 'dist_matched')]:
    for p in [0.05, 0.1, 0.2]:
        for seed in range(5):
            Ac, lab, cand = corrupt(A, mode, p, 1000 + seed, sampling, E)
            for name, sc in S.items():
                rows.append(dict(mode=mode, sampling=sampling, p=p, seed=seed, method=name, **detect_metrics(sc, lab, cand, mode)))
Rr = pd.DataFrame(rows); Rr.to_csv('results/03_detection_all_baselines.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
for met in ['AUPRC', 'P@K']:
    print('\n==', met); print(Rr.groupby(['mode', 'sampling', 'method', 'p'])[met].mean().unstack('p').round(3))
