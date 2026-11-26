"""Step 31: why does 50%-precision repair recover little? (a) budget sweep b*k, b in {.1,.25,.5,1}; (b) oracle repair
(exactly the corrupted edges, new edges at global-median weight) separates weight error from wrong edits;
(c) delete-mode weight variants: score-scaled weight w = gm * s. Frozen DCRNN, MAE@15/60. Usage: 19_repair_budget.py CKPT_TAG"""
import sys, json, numpy as np, torch, pandas as pd
sys.path.insert(0, 'scripts'); from dcrnn import *; from common import *; from waveaudit import audit
tag = sys.argv[1]; dev = 'mps'
A, V, D, E = load()
data, itr, iva, ite = make_dataset(V, len(V)); mean, std = data[itr][:, :, 0].mean(), data[itr][:, :, 0].std()
X = torch.tensor(data); Xn = X.clone(); Xn[..., 0] = (X[..., 0] - mean) / std; Xn, X = Xn.to(dev), X.to(dev)
model = DCRNN().to(dev); model.load_state_dict(torch.load(f'results/dcrnn_{tag}.pt')); model.eval()
off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev); ite_t = torch.as_tensor(ite, device=dev)


def ev(Adj):
    sups = [s.to(dev) for s in supports_from_adj(Adj)]; P, Y = [], []
    with torch.no_grad():
        for b in range(0, len(ite_t), 512):
            ix = ite_t[b:b + 512]; P.append(model(Xn[ix[:, None] + off_x], sups) * std + mean); Y.append(X[ix[:, None] + off_y][..., :1])
    P, Y = torch.cat(P), torch.cat(Y); r = {}
    for h in [2, 11]:
        m = Y[:, h] != 0; r[f'MAE@{(h+1)*5}'] = (P[:, h] - Y[:, h])[m].abs().mean().item()
    return r


def repair(Ac, S, mode, k, wmode='gm'):
    Ar = Ac.copy(); offc = (Ac > 0) & OFF; gm = np.median(Ac[offc])
    if mode == 'delete':
        c = np.argwhere((Ac == 0) & OFF); s = S[c[:, 0], c[:, 1]]; t = c[np.argsort(-s)[:k]]
        Ar[t[:, 0], t[:, 1]] = gm if wmode == 'gm' else gm * S[t[:, 0], t[:, 1]]
    else:
        c = np.argwhere(offc); s = S[c[:, 0], c[:, 1]]; t = c[np.argsort(s)[:k]]; Ar[t[:, 0], t[:, 1]] = 0
    return Ar


clean = ev(A); rows = []
for mode, sampling in [('delete', 'random'), ('add', 'dist_matched')]:
    for p in [0.1, 0.2]:
        for seed in range(1000, 1003):
            Ac, lab, cand = corrupt(A, mode, p, seed, sampling, E); k = int(lab.sum()); S = audit(Ac)
            cor = ev(Ac); key = dict(mode=mode, sampling=sampling, p=p, seed=seed)
            def add(method, b, Ar):
                r = ev(Ar); fixed = (lab & ((Ar > 0) != (Ac > 0))).sum(); edits = (((Ar > 0) != (Ac > 0)) & OFF).sum()
                rows.append(dict(**key, method=method, budget=b, precision=fixed / max(edits, 1), **r,
                                 **{f'gap_{h}': (cor[h] - r[h]) / (cor[h] - clean[h]) for h in r}))
            if mode == 'delete':
                Ao = Ac.copy(); Ao[lab] = np.median(Ac[(Ac > 0) & OFF]); add('oracle (median weight)', 1.0, Ao)
            for b in [0.1, 0.25, 0.5, 1.0]:
                add('WaveAudit', b, repair(Ac, S, mode, max(1, int(b * k))))
                if mode == 'delete': add('WaveAudit, score-scaled w', b, repair(Ac, S, mode, max(1, int(b * k)), 'scaled'))
            print(mode, sampling, p, seed, flush=True)
R = pd.DataFrame(rows); R.to_csv(f'results/19_repair_budget_{tag}.csv', index=False)
print(R.groupby(['mode', 'sampling', 'p', 'method', 'budget'])[['precision', 'MAE@15', 'MAE@60', 'gap_MAE@15', 'gap_MAE@60']].mean().round(3).to_string())
