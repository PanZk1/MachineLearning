"""Step 9: frozen DCRNN (trained on ref graph) evaluated with clean / corrupted / repaired / extreme graphs.
Supports recomputed per graph. Usage: 08_dcrnn_graph_eval.py CKPT_TAG"""
import sys, json, numpy as np, torch, pandas as pd
sys.path.insert(0, 'scripts'); from dcrnn import *; from common import corrupt, load, OFF
tag = sys.argv[1]; dev = 'mps'
A, Vs, D, E = load(); V = Vs; T = len(V)
data, itr, iva, ite = make_dataset(V, T)
mean, std = data[itr][:, :, 0].mean(), data[itr][:, :, 0].std()
X = torch.tensor(data); Xn = X.clone(); Xn[..., 0] = (X[..., 0] - mean) / std; Xn, X = Xn.to(dev), X.to(dev)
model = DCRNN().to(dev); model.load_state_dict(torch.load(f'results/dcrnn_{tag}.pt')); model.eval()
off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev)
ite_t = torch.as_tensor(ite, device=dev)


def ev(Adj):
    sups = [s.to(dev) for s in supports_from_adj(Adj)]; P, Y = [], []
    with torch.no_grad():
        for b in range(0, len(ite_t), 512):
            ix = ite_t[b:b + 512]; P.append(model(Xn[ix[:, None] + off_x], sups) * std + mean); Y.append(X[ix[:, None] + off_y][..., :1])
    P, Y = torch.cat(P), torch.cat(Y); r = {}
    for h in [2, 5, 11]:
        m = Y[:, h] != 0; e = (P[:, h] - Y[:, h])[m]; r[f'MAE@{(h+1)*5}'] = e.abs().mean().item(); r[f'RMSE@{(h+1)*5}'] = e.pow(2).mean().sqrt().item()
    return r


rows = [dict(graph='clean', **ev(A))]
rng = np.random.default_rng(0)
I = np.eye(207, dtype=np.float32); rows.append(dict(graph='identity (no edges)', **ev(I)))
# degree-preserving-ish random graph: same #edges, random endpoints, same weights
Ar = I.copy(); w = A[(A > 0) & OFF]; cand = np.argwhere(OFF); s = cand[rng.choice(len(cand), len(w), replace=False)]
Ar[s[:, 0], s[:, 1]] = w; rows.append(dict(graph='random same-density', **ev(Ar)))
for mode, sampling in [('delete', 'random'), ('add', 'random'), ('add', 'dist_matched')]:
    for p in [0.05, 0.1, 0.2, 0.5]:
        for seed in range(3):
            Ac, _, _ = corrupt(A, mode, p, 1000 + seed, sampling, E)
            rows.append(dict(graph=f'{mode}/{sampling}', p=p, seed=seed, **ev(Ac)))
R = pd.DataFrame(rows); R.to_csv(f'results/08_dcrnn_graph_sensitivity_{tag}.csv', index=False)
pd.set_option('display.width', 250)
print(R.groupby(['graph', 'p'], dropna=False)[[c for c in R.columns if 'MAE' in c or 'RMSE' in c]].agg(['mean', 'std']).round(3))
