"""Direction inference on one-way edges (i->j in A, j->i not): can a directional score tell i->j from j->i?
Physics: free-flow perturbations travel downstream (i leads j), congestion shockwaves travel upstream (j leads i)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts'); from common import *
A, V, D, E = load(); edge = (A > 0) & OFF; ow = np.argwhere(edge & ~edge.T)
X = V[:TR].astype(np.float64); X[X == 0] = np.nan
dX = np.diff(X, axis=0); Z = np.nan_to_num((dX - np.nanmean(dX, 0)) / np.nanstd(dX, 0))
prof = np.load('data/season_profile.npy'); tod = np.arange(T) % 288; dow = (np.arange(T) // 288 + 3) % 7
R = X - prof[(tod + 288 * (dow >= 5))[:TR]]; Rz = np.nan_to_num((R - np.nanmean(R, 0)) / np.nanstd(R, 0))
out = {}
def lagC(Y, lag): return Y[:len(Y) - lag].T @ Y[lag:] / (len(Y) - lag)  # C[a,b] = corr(a(t), b(t+lag)): a leads b
for nm, Y in [('diff', Z), ('resid', Rz)]:
    for lags in [(1, 3), (1, 6), (1, 12), (3, 12)]:
        C = sum(lagC(Y, l) for l in range(lags[0], lags[1] + 1))
        asym = C - C.T  # >0: a leads b
        acc = (asym[ow[:, 0], ow[:, 1]] > 0).mean()  # fraction where upstream i leads downstream j
        out[f'{nm}_lag{lags}'] = acc
# congestion onset: who enters congestion first?
Xf = np.nan_to_num(X, nan=65.0); below = Xf < 45
above6 = pd.DataFrame(~below).rolling(6, min_periods=6).sum().shift(1).fillna(0).values == 6
O = (below & above6).astype(np.float32)
for K in [3, 6, 12]:
    lead = sum(lagC(O, l) for l in range(1, K + 1)); asym = lead - lead.T
    v = asym[ow[:, 0], ow[:, 1]]; out[f'onset_lead_K{K}'] = ((v > 0).sum() / max((v != 0).sum(), 1))
# recovery (exit congestion) lead
above = Xf >= 55; below6 = pd.DataFrame(Xf < 45).rolling(6, min_periods=6).sum().shift(1).fillna(0).values == 6
Rc = (above & below6).astype(np.float32)
lead = sum(lagC(Rc, l) for l in range(1, 7)); asym = lead - lead.T; v = asym[ow[:, 0], ow[:, 1]]
out['recovery_lead_K6'] = (v > 0).sum() / max((v != 0).sum(), 1)
for k, v in out.items(): print(f'{k:22s} P(upstream i leads downstream j) = {v:.3f}')
print('n one-way edges', len(ow))
