"""Controls: (1) frozen-Sundial feature cosine similarity (no learned spatial module);
(2) proposal's stability formula applied to per-window Pearson (is 'stability' attention-specific?).
Both use exactly the same 336-step training windows as the attention method."""
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, 'scripts'); from common import *
torch.set_num_threads(4)
A, V, D, E = load()
H = np.load('data/hid_stride12.npy', mmap_mode='r'); st = np.load('data/hid_stride12_starts.npy')
use = np.where(st + 336 <= TR)[0]; print('windows', len(use))
eye = np.eye(N, dtype=bool)


def stab(mats, lams=(0, 0.5, 1, 2)):
    a = np.stack(mats).astype(np.float32); a[:, eye] = -np.inf
    r = np.argsort(np.argsort(a, -1), -1).astype(np.float32); r = (r - 1) / (N - 2)
    return {lam: r.mean(0) - lam * r.std(0) for lam in lams}, np.where(np.isinf(a), np.nan, a)


cos = []
for w in use:
    h = torch.tensor(np.asarray(H[w])).float(); h = h - h.mean(0, keepdim=True); h = h / h.norm(dim=1, keepdim=True)
    cos.append((h @ h.T).numpy())
rc, rawc = stab(cos)
pw = []
for w in use:
    x = V[st[w]:st[w] + 336].astype(np.float64); x[x == 0] = np.nan
    pw.append(pd.DataFrame(x).corr(min_periods=100).fillna(0).values)
rp, rawp = stab(pw)
S = {}
S['sundial_cos_mean'] = np.nanmean(rawc, 0)
for lam, s in rc.items(): S[f'sundial_cos_rank_lam{lam}'] = s
S['winpearson_mean'] = np.nanmean(rawp, 0)
for lam, s in rp.items(): S[f'winpearson_rank_lam{lam}'] = s
for k in list(S): S[k] = (S[k] + S[k].T) / 2
np.savez('results/control_scores.npz', **S)
rows = []
for mode, sampling in [('delete', 'random'), ('add', 'random'), ('add', 'dist_matched')]:
    for p in [0.05, 0.1, 0.2]:
        for seed in range(1000, 1005):
            Ac, lab, cand = corrupt(A, mode, p, seed, sampling, E)
            for name, sc in S.items():
                rows.append(dict(mode=mode, sampling=sampling, p=p, seed=seed, method=name, **detect_metrics(sc, lab, cand, mode)))
R = pd.DataFrame(rows); R.to_csv('results/12_controls_detection.csv', index=False)
pd.set_option('display.width', 250)
print(R.groupby(['mode', 'sampling', 'method', 'p']).AUPRC.mean().unstack('p').round(3))
