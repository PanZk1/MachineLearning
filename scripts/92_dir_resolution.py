"""Claim C2 across sampling intervals: does edge existence / direction become identifiable from data at finer sampling?
Datasets: PEMS04 / PEMS08 (5-min base; ASTGCN distance.csv edges, one row per directed pair) at 5/15/30/60 min, and
GO-MO h1_c500_dense (15-min base; OSM directed graph) at 15/30/60 min. Aggregation identical to 82 (mean of non-missing).
Signals: per-sensor residual after removing the train-period (first 60 % PEMS / 70 % GO-MO) time-of-week mean, z-scored.
  existence : AUC of |corr_0(i,j)| for true undirected edges vs (a) all non-edges, (b) HARD negatives = pairs exactly
              2 hops apart in the undirected graph (close on the network but not adjacent)
  direction : on directed edges i->j whose reverse is absent: score = corr(x_i(t), x_j(t+1)) - corr(x_j(t), x_i(t+1));
              accuracy = P(score > 0). PEMS: whether 'from' is upstream is not documented -> also report |acc - 0.5|.
  tau/dt    : per one-way edge travel time tau = length / speed (PEMS: ASTGCN 'cost' [m] / mean of the two detectors'
              median speed [mph->m/s]; GO-MO: OSM route length / 30 km/h, no speed channel) -> accuracy binned by tau/dt,
              the quantity the attenuation bound in thesis_package/claims/C2_theory.md says controls identifiability.
Run on a node other than node7 (node7 hangs on file I/O; the first run, job 220537, timed out there).
Usage: 92_dir_resolution.py [DATASETS...] -> results/92_dir_resolution[_DS].json"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
P = '/home/pzhou27/project/ML_task'; rng = np.random.default_rng(0)


def load(ds):
    if ds.startswith('PEMS'):
        V = np.load(f'{P}/data/pems_raw/astgcn/data/{ds}/pems{ds[-2:]}.npz')['data'][..., 0].astype(np.float64); N = V.shape[1]
        E = pd.read_csv(f'{P}/data/pems_raw/astgcn/data/{ds}/distance.csv'); A = np.zeros((N, N), bool); A[E['from'].values, E['to'].values] = True
        sp = np.load(f'{P}/data/pems_raw/astgcn/data/{ds}/pems{ds[-2:]}.npz')['data'][..., 2].astype(np.float64)
        v = np.array([np.median(c[c > 0]) if (c > 0).any() else np.nan for c in sp.T]) * 0.44704  # mph -> m/s
        L = np.full((N, N), np.nan); L[E['from'].values, E['to'].values] = E['cost'].values
        TAU = L / (0.5 * (v[:, None] + v[None]))
        return V, A, 5, 0.6, {'PEMS04': 0, 'PEMS08': 4}[ds], TAU
    S = f'{P}/data/gomo/slice_' + (ds[5:] if ds.startswith('gomo_') else 'h1_c500_dense'); g = np.load(f'{S}/graph.npz')
    return np.load(f'{S}/flow.npy').astype(np.float64), g['A'].astype(bool), 15, 0.7, 0, np.where(g['A'], g['D'], np.nan) / (30 / 3.6)


def resid(V, dt, tr, dow0):
    T = len(V); SPD = 1440 // dt; tow = (np.arange(T) + dow0 * SPD) % (7 * SPD); X = V.copy(); X[X == 0] = np.nan; ntr = int(tr * T)
    prof = np.stack([np.nanmean(X[:ntr][tow[:ntr] == s], 0) for s in range(7 * SPD)])
    R = X - prof[tow]; R = (R - np.nanmean(R, 0)) / (np.nanstd(R, 0) + 1e-9); return np.nan_to_num(R)


def corr(a, b):  # columnwise corr of pairs, a/b (T, m)
    a = a - a.mean(0); b = b - b.mean(0); return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-12)


out = {}
import sys
DSETS = sys.argv[1:] or ['PEMS04', 'PEMS08', 'gomo']
OUTF = f'{P}/results/92_dir_resolution' + ('' if not sys.argv[1:] else '_' + '_'.join(sys.argv[1:])) + '.json'
for ds, dts in [(d, [5, 15, 30, 60] if d.startswith('PEMS') else [15, 30, 60]) for d in DSETS]:
    V0, A, base, tr, dow0, TAU = load(ds); N = len(A); U = A | A.T; np.fill_diagonal(U, False)
    U2 = ((U.astype(int) @ U.astype(int)) > 0) & ~U; np.fill_diagonal(U2, False)
    iu = np.triu_indices(N, 1); pos = U[iu]; hard = U2[iu]
    ow = np.argwhere(A & ~A.T); ow = ow[ow[:, 0] != ow[:, 1]]
    for dt in dts:
        k = dt // base; T0 = (len(V0) // k) * k; B = V0[:T0].reshape(-1, k, N); c = (B > 0).sum(1)
        V = np.where(c > 0, B.sum(1) / np.maximum(c, 1), 0.0); R = resid(V, dt, tr, dow0)
        C = np.nan_to_num(np.corrcoef(R.T)); s = np.abs(C[iu])  # constant (dead) sensors -> corr 0
        neg = np.nonzero(~pos)[0]; neg = rng.choice(neg, min(len(neg), 200000), replace=False)
        auc_all = roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(len(neg))], np.r_[s[pos], s[neg]])
        auc_hard = roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(hard.sum())], np.r_[s[pos], s[hard]])
        i, j = ow[:, 0], ow[:, 1]
        sc = corr(R[:-1, i], R[1:, j]) - corr(R[:-1, j], R[1:, i]); acc = float((sc > 0).mean())
        # confounding diagnostic: the same score on undirected 2-hop pairs (no edge, arbitrary orientation) has mean ~0;
        # its spread beyond pure sampling noise (~sqrt(2/T)) is lead-lag asymmetry created by common drivers, not edges
        h2 = np.argwhere(np.triu(U2, 1)); h2 = h2[rng.choice(len(h2), min(len(h2), 5000), replace=False)]
        sn = corr(R[:-1, h2[:, 0]], R[1:, h2[:, 1]]) - corr(R[:-1, h2[:, 1]], R[1:, h2[:, 0]])
        r = dict(T=int(len(V)), n_edges_undirected=int(pos.sum()), n_hard=int(hard.sum()), n_oneway=int(len(ow)),
                 auc_all=float(auc_all), auc_hard=float(auc_hard), dir_acc=acc, dir_identifiability=abs(acc - .5),
                 mean_abs_corr_edges=float(s[pos].mean()), mean_abs_corr_hard=float(s[hard].mean()),
                 edge_score_mean=float(sc.mean()), edge_score_sd=float(sc.std()), null2hop_score_sd=float(sn.std()),
                 sampling_sd_approx=float(np.sqrt(2 / len(V))),
                 tau_s_median=float(np.nanmedian(TAU[i, j])), tau_over_dt_median=float(np.nanmedian(TAU[i, j]) / (60 * dt)))
        rr = TAU[i, j] / (60 * dt); r['by_tau_over_dt'] = {}
        for lo, hi in [(0, .02), (.02, .05), (.05, .1), (.1, .2), (.2, .5), (.5, 1e9)]:
            m = (rr >= lo) & (rr < hi)
            if m.sum() >= 10: r['by_tau_over_dt'][f'{lo}-{hi}'] = dict(n=int(m.sum()), acc=float((sc[m] > 0).mean()), mean_score=float(sc[m].mean()))
        out[f'{ds}|{dt}'] = r
        print(f'{ds:7s} dt={dt:3d}  AUC all {auc_all:.3f}  hard(2-hop) {auc_hard:.3f}  dir acc {acc:.3f} (n={len(ow)})  '
              f'tau/dt med {r["tau_over_dt_median"]:.3f}  ' + ' '.join(f'[{k}] {v["acc"]:.2f}/{v["n"]}' for k, v in r['by_tau_over_dt'].items()), flush=True)
json.dump(out, open(OUTF, 'w'), indent=1)
