"""Step 33: oracle-free repair. Edit iff WaveAudit score crosses a threshold (delete: add non-edges with s>t, weight gm*s;
add: remove edges with s<t). t chosen per corruption mode on VALIDATION seeds (2000-2002) by mean gap@60, reported on
TEST seeds (1000-1002). p is unknown to the selector (one t per mode across p). Usage: 20_repair_threshold.py CKPT_TAG"""
import sys, json, numpy as np, torch, pandas as pd
sys.path.insert(0, 'scripts'); from dcrnn import *; from common import *; from waveaudit import audit
tag = sys.argv[1]; dev = 'mps'
A, V, D, E = load()
data, itr, iva, ite = make_dataset(V, len(V)); mean, std = data[itr][:, :, 0].mean(), data[itr][:, :, 0].std()
X = torch.tensor(data); Xn = X.clone(); Xn[..., 0] = (X[..., 0] - mean) / std; Xn, X = Xn.to(dev), X.to(dev)
model = DCRNN().to(dev); model.load_state_dict(torch.load(f'results/dcrnn_{tag}.pt')); model.eval()
off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev)


def ev(Adj, idx):
    idx_t = torch.as_tensor(idx, device=dev); sups = [s.to(dev) for s in supports_from_adj(Adj)]; P, Y = [], []
    with torch.no_grad():
        for b in range(0, len(idx_t), 512):
            ix = idx_t[b:b + 512]; P.append(model(Xn[ix[:, None] + off_x], sups) * std + mean); Y.append(X[ix[:, None] + off_y][..., :1])
    P, Y = torch.cat(P), torch.cat(Y); r = {}
    for h in [2, 11]:
        m = Y[:, h] != 0; r[f'MAE@{(h+1)*5}'] = (P[:, h] - Y[:, h])[m].abs().mean().item()
    return r


TH = {'delete': [0.2, 0.3, 0.4, 0.5, 0.6, 0.7], 'add': [0.02, 0.05, 0.1, 0.15, 0.2, 0.3]}
import os
MODES = [('delete', 'random'), ('add', 'dist_matched'), ('add', 'random')]
if os.environ.get('EXT'):  # extend delete grid upward (0.7 was the grid edge)
    TH['delete'] = [0.7, 0.8, 0.9, 0.95]; MODES = MODES[:1]


def repair(Ac, S, mode, t):
    Ar = Ac.copy(); offc = (Ac > 0) & OFF; gm = np.median(Ac[offc])
    if mode == 'delete':
        m = (Ac == 0) & OFF & (S > t); Ar[m] = gm * S[m]
    else:
        m = offc & (S < t); Ar[m] = 0
    return Ar


rows = []
for split, seeds, idx in [('val', range(2000, 2003), iva), ('test', range(1000, 1003), ite)]:
    clean = ev(A, idx)
    for mode, sampling in MODES:
        for p in [0.05, 0.1, 0.2]:
            for seed in seeds:
                Ac, lab, cand = corrupt(A, mode, p, seed, sampling, E); S = audit(Ac); cor = ev(Ac, idx)
                for t in TH[mode]:
                    Ar = repair(Ac, S, mode, t); ch = ((Ar > 0) != (Ac > 0)) & OFF; r = ev(Ar, idx)
                    rows.append(dict(split=split, mode=mode, sampling=sampling, p=p, seed=seed, t=t, n_edits=ch.sum(), k_true=lab.sum(),
                                     precision=(ch & lab).sum() / max(ch.sum(), 1), **r, **{f'gap_{h}': (cor[h] - r[h]) / (cor[h] - clean[h]) for h in r}))
                print(split, mode, sampling, p, seed, flush=True)
R = pd.DataFrame(rows); R.to_csv(f'results/20_repair_threshold_{tag}{"_ext" if os.environ.get("EXT") else ""}.csv', index=False)
val = R[R.split == 'val'].groupby(['mode', 'sampling', 't'])['gap_MAE@60'].mean()
best = {m: val.loc[m].groupby('t').mean().idxmax() for m in R['mode'].unique()}  # one t per mode (shared across samplings & p)
print('selected thresholds (val):', best)
T = R[(R.split == 'test') & (R.t == R['mode'].map(best))]
print(T.groupby(['mode', 'sampling', 'p'])[['n_edits', 'k_true', 'precision', 'gap_MAE@15', 'gap_MAE@60']].mean().round(3).to_string())
print('\nall thresholds, test:'); print(R[R.split == 'test'].groupby(['mode', 'sampling', 'p', 't'])[['n_edits', 'precision', 'gap_MAE@60']].mean().round(3).to_string())
