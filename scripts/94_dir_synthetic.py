"""Claim C2, controlled check of the attenuation bound (thesis_package/claims/C2_theory.md).
Fine-grained (H=5 s) ground truth with a KNOWN direction i -> j:
    z(t)   = slow AR(1) (correlation time 30 min, var 1) + fast AR(1) (correlation time FAST s, var VF)   # traffic state
    x_i(t) = z(t)            + e_i(t)                                                                    # upstream
    x_j(t) = z(t - tau)      + e_j(t)                                                                    # downstream, delayed
Optional per-sensor clock/aggregation offset delta ~ U(-DMAX, DMAX) (each sensor's blocks start at a different phase),
optional common confounder c(t) reaching i and j with independent random lags in [0, CLAG] s.
Both series are block-averaged to the sampling interval DT, white measurement noise (variance NOISE x var of the block
mean) is added, and the 92 direction score  s = corr(X_i[k], X_j[k+1]) - corr(X_j[k], X_i[k+1])  is computed.
Reported per (DT, tau, DMAX, CLAG): accuracy P(s > 0) over R independent edges, mean s, and the bound
    |E s| <= 2*sqrt(2) * (tau/DT) * (sigma_x / sigma_Y) * sqrt(1 - rho_x(DT))      (Proposition 1)
evaluated with the empirical sigma_x (fine), sigma_Y (block mean) and rho_x(DT).
Usage: 94_dir_synthetic.py -> results/94_dir_synthetic.json   (CPU, ~10 min; do not run on node7)"""
import json, itertools, numpy as np
from scipy.signal import lfilter
P = '/home/pzhou27/project/ML_task'
H, DAYS, R = 5, 28, 200
SLOW, FAST, VF, NOISE = 1800., 60., 0.5, 0.5
T = DAYS * 86400 // H
rng = np.random.default_rng(0)


def ar1(n_rep, theta, var):
    a = np.exp(-H / theta); w = rng.standard_normal((n_rep, T + 4000)).astype(np.float32) * np.sqrt(var * (1 - a * a))
    return lfilter([1.0], [1.0, -a], w, axis=1).astype(np.float32)[:, 4000:]  # burn-in removes the start transient


def block(x, k, phase):  # block mean over k fine steps, each row starting at its own phase offset (in fine steps)
    n = (x.shape[1] - k) // k; out = np.empty((x.shape[0], n), np.float32)
    for r in range(x.shape[0]): out[r] = x[r, phase[r]:phase[r] + n * k].reshape(n, k).mean(1)
    return out


def rowcorr(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


out = {}
for DT in [60, 300, 900]:
    k = DT // H
    for DMAX, CLAG in [(0, 0), (60, 0), (0, 300)]:
        z = ar1(R, SLOW, 1.0) + ar1(R, FAST, VF)
        c = ar1(R, SLOW / 2, 0.5) if CLAG else None
        # bound ingredients from the fine signal z (sigma_x, rho_x(DT)) and its block mean (sigma_Y)
        sx = float(z[:, :200000].std()); rho = float(rowcorr(z[:, :200000 - k], z[:, k:200000]).mean())
        sY = float(block(z[:, :200000], k, np.zeros(R, int)).std())
        for tau in [5, 15, 30, 65, 120, 300]:
            m = tau // H; pad = 400  # all shifts index z[pad + ...] so every config sees the same window length
            Tn = T - 2 * pad - m
            xi = z[:, pad:pad + Tn].copy(); xj = z[:, pad - m:pad - m + Tn].copy()
            if CLAG:
                li, lj = rng.integers(0, CLAG // H + 1, R), rng.integers(0, CLAG // H + 1, R)
                xi += np.stack([c[r, pad - li[r]:pad - li[r] + Tn] for r in range(R)])
                xj += np.stack([c[r, pad - lj[r]:pad - lj[r] + Tn] for r in range(R)])
            ph_i = rng.integers(0, DMAX // H + 1, R) if DMAX else np.zeros(R, int)
            ph_j = rng.integers(0, DMAX // H + 1, R) if DMAX else np.zeros(R, int)
            Xi, Xj = block(xi, k, ph_i), block(xj, k, ph_j); n = min(Xi.shape[1], Xj.shape[1]); Xi, Xj = Xi[:, :n], Xj[:, :n]
            Xi += rng.standard_normal(Xi.shape).astype(np.float32) * np.sqrt(NOISE) * Xi.std(1, keepdims=True)
            Xj += rng.standard_normal(Xj.shape).astype(np.float32) * np.sqrt(NOISE) * Xj.std(1, keepdims=True)
            s = rowcorr(Xi[:, :-1], Xj[:, 1:]) - rowcorr(Xj[:, :-1], Xi[:, 1:])
            bound = 2 * np.sqrt(2) * (tau / DT) * (sx / sY) * np.sqrt(max(1 - rho, 0))
            key = f'dt{DT}|tau{tau}|dmax{DMAX}|clag{CLAG}'
            out[key] = dict(dt=DT, tau=tau, dmax=DMAX, clag=CLAG, tau_over_dt=tau / DT, n_blocks=int(n),
                            acc=float((s > 0).mean()), mean_s=float(s.mean()), sd_s=float(s.std()), bound=float(bound))
            print(f'{key:28s} tau/dt {tau / DT:.3f}  acc {out[key]["acc"]:.3f}  E s {s.mean():+.4f} (sd {s.std():.4f})  bound {bound:.4f}', flush=True)
json.dump(out, open(f'{P}/results/94_dir_synthetic.json', 'w'), indent=1)
