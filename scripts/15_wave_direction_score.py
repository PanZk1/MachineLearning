"""Innovation C: kinematic-wave directional score. W_ij = recovery_lead_ij - onset_lead_ij (antisymmetric),
z-normalised; combined score = strength_sym + beta * W. beta chosen on validation seeds."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts'); from common import *
A, V, D, E = load(); edge = (A > 0) & OFF; ow = np.argwhere(edge & ~edge.T)
X = V[:TR].astype(np.float64); Xf = np.where(X == 0, 65.0, X)
def lagC(Y, lag): return Y[:len(Y) - lag].T @ Y[lag:] / (len(Y) - lag)
def events(cond_now, cond_prev):
    prev = pd.DataFrame(cond_prev).rolling(6, min_periods=6).sum().shift(1).fillna(0).values == 6
    return (cond_now & prev).astype(np.float32)
res = {}
for thr_on, thr_off in [(45, 55), (40, 55), (50, 60), (35, 50)]:
    O = events(Xf < thr_on, Xf >= thr_on); Rc = events(Xf >= thr_off, Xf < thr_on)
    for K in [6, 12]:
        on = sum(lagC(O, l) for l in range(1, K + 1)); rc = sum(lagC(Rc, l) for l in range(1, K + 1))
        W = (rc - rc.T) / (np.abs(rc - rc.T).std() + 1e-9) - (on - on.T) / (np.abs(on - on.T).std() + 1e-9)
        v = W[ow[:, 0], ow[:, 1]]; res[(thr_on, thr_off, K)] = ((v > 0).sum() / max((v != 0).sum(), 1), (v != 0).mean(), W)
for k, (acc, cov, _) in res.items(): print('thr/K', k, f'direction acc {acc:.3f}  coverage {cov:.2f}')
best = max(res, key=lambda k: res[k][0] * res[k][1] + 0.5 * res[k][1]); W = res[best][2]; print('chosen', best)
np.save('results/wave_direction_W.npy', W)
ev = np.load('results/event_scores.npz'); base = {'pearson': ev['pearson_masked'], 'winpearson_q0.9': ev['winpearson_q0.9']}
def z(s): s = s.copy(); return (s - s[OFF].mean()) / s[OFF].std()
rows = []
for bn, b in base.items():
    for beta in [0, 0.1, 0.25, 0.5, 1.0]:
        sc = z(b) + beta * z(W)
        for mode, sampling in [('add', 'dist_matched'), ('add', 'random'), ('delete', 'random')]:
            for p in [0.05, 0.1, 0.2]:
                for split, seeds in [('val', range(2000, 2005)), ('test', range(1000, 1005))]:
                    for seed in seeds:
                        Ac, lab, cand = corrupt(A, mode, p, seed, sampling, E)
                        rows.append(dict(base=bn, beta=beta, mode=mode, sampling=sampling, p=p, split=split, **detect_metrics(sc, lab, cand, mode)))
R = pd.DataFrame(rows); R.to_csv('results/15_wave_detection.csv', index=False)
pd.set_option('display.width', 250)
print(R.groupby(['split', 'mode', 'sampling', 'base', 'beta']).AUPRC.mean().unstack('beta').round(3))
