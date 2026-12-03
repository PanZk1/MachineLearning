"""Hypothesis: true road links couple mainly during congestion; free-flow periods (~65 mph everywhere)
carry no relational info. Test (a) upper-quantile aggregation over windows instead of mean - lam*std,
(b) correlation restricted to congested timestamps, (c) congestion-onset event synchronization (directional, lagged)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts'); from common import *
A, V, D, E = load(); S = {}
C = dict(np.load('results/control_scores.npz'))
# (a) quantile aggregation of windowed Pearson
st = np.load('data/hid_stride12_starts.npy'); use = np.where(st + 336 <= TR)[0]
pw = []
for w in use:
    x = V[st[w]:st[w] + 336].astype(np.float64); x[x == 0] = np.nan
    pw.append(pd.DataFrame(x).corr(min_periods=100).values)
pw = np.stack(pw)
for q in [0.5, 0.75, 0.9]: s = np.nanquantile(pw, q, 0); S[f'winpearson_q{q}'] = np.nan_to_num((s + s.T) / 2)
# window informativeness weighting: weight window by its speed variance (congested windows)
X = V[:TR].astype(np.float64); X[X == 0] = np.nan
wv = np.array([np.nanstd(V[st[w]:st[w] + 336][V[st[w]:st[w] + 336] > 0]) for w in use])
s = np.nansum(pw * wv[:, None, None], 0) / np.nansum(np.isfinite(pw) * wv[:, None, None], 0); S['winpearson_varweighted'] = np.nan_to_num((s + s.T) / 2)
# (b) congestion-only correlation: timestamps where either sensor < 50 mph
Xc = X.copy(); cong = np.nanmean(X < 50, 1) > 0.05  # network-level congested timestamps
S['pearson_congested_times'] = pd.DataFrame(X[cong]).corr(min_periods=500).fillna(0).values
S['pearson_freeflow_times'] = pd.DataFrame(X[~cong]).corr(min_periods=500).fillna(0).values
# (c) onset event synchronization: onset = speed crosses below 45 mph after >= 30 min above
thr = 45; Xf = np.nan_to_num(X, nan=65.0); below = Xf < thr
above_run = pd.DataFrame(~below).rolling(6, min_periods=6).sum().shift(1).fillna(0).values == 6
onset = below & above_run  # (T,N)
on_t = [np.where(onset[:, j])[0] for j in range(N)]
print('onsets per sensor median', np.median([len(o) for o in on_t]))
K = 6  # up to 30 min lag
cnt = np.zeros((N, N))
O = onset.astype(np.float32)
for lag in range(-K, K + 1):
    if lag >= 0: c = O[:len(O) - lag].T @ O[lag:]
    else: c = (O[-lag:].T @ O[:len(O) + lag])
    cnt += c
n = O.sum(0); es = cnt / np.sqrt(np.maximum(n[:, None] * n[None], 1))
S['onset_eventsync_sym'] = (es + es.T) / 2
for k in ['pearson_masked', 'resid_corr']: S[k] = np.load('results/baseline_scores.npz')[k]
S['winpearson_mean'] = C['winpearson_mean']; S['winpearson_rank_lam1'] = C['winpearson_rank_lam1']
np.savez('results/event_scores.npz', **S)
rows = []
for mode, sampling in [('delete', 'random'), ('add', 'random'), ('add', 'dist_matched')]:
    for p in [0.05, 0.1, 0.2]:
        for seed in range(1000, 1005):
            Ac, lab, cand = corrupt(A, mode, p, seed, sampling, E)
            for name, sc in S.items(): rows.append(dict(mode=mode, sampling=sampling, p=p, seed=seed, method=name, **detect_metrics(sc, lab, cand, mode)))
R = pd.DataFrame(rows); R.to_csv('results/13_event_detection.csv', index=False)
pd.set_option('display.width', 250)
print(R.groupby(['mode', 'sampling', 'method', 'p']).AUPRC.mean().unstack('p').round(3))
