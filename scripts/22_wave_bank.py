"""Step 35a: wave feature bank. Instead of one combined antisymmetric W, keep onset-lead and recovery-lead
co-event counts separately (both directions), for several speed thresholds and lag windows. Training period only.
Saves results/wave_bank.npz with keys on_{thr}_{K}, rc_{thr}_{K} (N x N, [i,j] = events at i followed by j within K steps)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts'); from common import *
A, V, D, E = load()
X = V[:TR].astype(np.float64); Xf = np.where(X == 0, 65.0, X)
def lagC(Y, lag): return Y[:len(Y) - lag].T @ Y[lag:] / (len(Y) - lag)
def events(cond_now, cond_prev):
    prev = pd.DataFrame(cond_prev).rolling(6, min_periods=6).sum().shift(1).fillna(0).values == 6
    return (cond_now & prev).astype(np.float32)
out = {}
for thr_on, thr_off in [(40, 55), (50, 60)]:
    O = events(Xf < thr_on, Xf >= thr_on); Rc = events(Xf >= thr_off, Xf < thr_on)
    n_on, n_rc = O.sum(0), Rc.sum(0)
    for K in [3, 6, 12]:
        on = sum(lagC(O, l) for l in range(1, K + 1)) * (len(O)); rc = sum(lagC(Rc, l) for l in range(1, K + 1)) * len(Rc)
        # normalise by geometric mean of event counts -> co-event rate
        on /= np.sqrt(np.outer(n_on, n_on)) + 1; rc /= np.sqrt(np.outer(n_rc, n_rc)) + 1
        out[f'on_{thr_on}_{K}'] = on.astype(np.float32); out[f'rc_{thr_on}_{K}'] = rc.astype(np.float32)
    # simultaneous (lag 0) co-onsets
    out[f'on0_{thr_on}'] = (lagC(O, 0) * len(O) / (np.sqrt(np.outer(n_on, n_on)) + 1)).astype(np.float32)
np.savez_compressed('results/wave_bank.npz', **out); print(list(out))
# direction accuracy of each feature on one-way edges: on: downstream j leads? onset propagates upstream so on[j,i] > on[i,j] for edge i->j
edge = (A > 0) & OFF; ow = np.argwhere(edge & ~edge.T)
for k, M in out.items():
    if k.startswith('on0'): continue
    d = M[ow[:, 1], ow[:, 0]] - M[ow[:, 0], ow[:, 1]]
    if k.startswith('rc'): d = -d
    print(k, 'dir acc', round((d > 0).sum() / max((d != 0).sum(), 1), 3), 'coverage', round((d != 0).mean(), 2))
