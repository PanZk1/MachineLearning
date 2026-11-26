"""Step 3: non-attention baselines for error detection on corrupted graphs."""
import numpy as np, pandas as pd, json, sys
sys.path.insert(0, 'scripts'); from common import *
A, V, D, E = load()
X = V[:TR].astype(np.float64); X[X == 0] = np.nan
df = pd.DataFrame(X)
S = {}
S['random'] = np.random.default_rng(123).random((N, N))
S['neg_euclid'] = -E
Dr = D.copy(); Dr[np.isinf(Dr)] = 1e6; S['neg_road_dist(oracle)'] = -Dr
S['pearson_masked'] = df.corr(min_periods=1000).fillna(0).values
S['pearson_raw_zeros'] = np.corrcoef(V[:TR].T)
# co-missingness Jaccard (nuisance signal)
Z = (V[:TR] == 0).astype(np.float64); inter = Z.T @ Z; uni = Z.sum(0)[:, None] + Z.sum(0)[None] - inter
S['comissing_jaccard'] = inter / np.maximum(uni, 1)
# first-differenced Pearson (removes shared daily cycle)
dX = np.diff(X, axis=0); S['pearson_diff'] = pd.DataFrame(dX).corr(min_periods=1000).fillna(0).values
# directional lagged corr: max_{lag in 1..6} corr(x_i(t), x_j(t+lag)) on differenced series
Xf = pd.DataFrame(dX).fillna(0).values; Xf = (Xf - Xf.mean(0)) / (Xf.std(0) + 1e-9)
best = np.full((N, N), -1.0)
for lag in range(0, 7):
    C = Xf[:len(Xf) - lag].T @ Xf[lag:] / (len(Xf) - lag)
    best = np.maximum(best, np.maximum(C, C.T) if lag == 0 else C)
S['lagged_diff_i->j'] = best; S['lagged_diff_sym'] = np.maximum(best, best.T)
np.savez('results/baseline_scores.npz', **{k.replace('->', '_to_').replace('(', '_').replace(')', ''): v for k, v in S.items()})

rows = []
for mode in ['delete', 'add']:
    for sampling in ['random', 'dist_matched']:
        if mode == 'delete' and sampling == 'dist_matched': continue
        for p in [0.05, 0.1, 0.2]:
            for seed in range(5):
                Ac, lab, cand = corrupt(A, mode, p, 1000 + seed, sampling, E)
                for name, sc in S.items():
                    m = detect_metrics(sc, lab, cand, mode)
                    rows.append(dict(mode=mode, sampling=sampling, p=p, seed=seed, method=name, **m))
R = pd.DataFrame(rows); R.to_csv('results/02_baselines_detection.csv', index=False)
g = R.groupby(['mode', 'sampling', 'p', 'method'])[['AUPRC', 'P@K', 'base_rate']].mean().round(3)
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 500)
print(g.unstack('p'))
