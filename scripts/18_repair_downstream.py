"""Step 30: close the loop. Corrupt -> score pairs (WaveAudit / Pearson / CPiRi-attention stability score / random)
-> repair with budget k = #corrupted edges (oracle count) -> frozen DCRNN (trained on reference graph) MAE.
gap recovered = (MAE_corrupt - MAE_repair) / (MAE_corrupt - MAE_clean). New edges get the global median weight.
Usage: 18_repair_downstream.py CKPT_TAG"""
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
    for h in [2, 5, 11]:
        m = Y[:, h] != 0; e = (P[:, h] - Y[:, h])[m]; r[f'MAE@{(h+1)*5}'] = e.abs().mean().item()
    return r


B = np.load('results/baseline_scores.npz'); AT = np.load('results/attn_scores_stride12_s0.npz')
sel = json.load(open('results/07_attn_info_stride12_s0.json'))['selected']


def repair(Ac, S, mode, k):
    Ar = Ac.copy(); offc = (Ac > 0) & OFF; gm = np.median(Ac[offc])
    if mode == 'delete':  # add top-k scoring non-edges
        c = np.argwhere((Ac == 0) & OFF); s = S[c[:, 0], c[:, 1]]; t = c[np.argsort(-s)[:k]]; Ar[t[:, 0], t[:, 1]] = gm
    else:  # remove bottom-k scoring edges
        c = np.argwhere(offc); s = S[c[:, 0], c[:, 1]]; t = c[np.argsort(s)[:k]]; Ar[t[:, 0], t[:, 1]] = 0
    return Ar


clean = ev(A); print('clean', clean, flush=True); rows = []
for mode, sampling in [('delete', 'random'), ('add', 'dist_matched'), ('add', 'random')]:
    for p in [0.1, 0.2]:
        for seed in range(1000, 1003):
            Ac, lab, cand = corrupt(A, mode, p, seed, sampling, E); k = int(lab.sum())
            scores = {'WaveAudit': audit(Ac), 'Pearson': B['pearson_masked'],
                      'CPiRi-attn (proposal)': AT[sel[f'{mode}/{sampling}'][0]],
                      'random': np.random.default_rng(seed).random((N, N))}
            base = ev(Ac); rows.append(dict(mode=mode, sampling=sampling, p=p, seed=seed, method='corrupted (no repair)', **base))
            for n, S in scores.items():
                Ar = repair(Ac, S, mode, k); fixed = (lab & ((Ar > 0) != (Ac > 0))).sum() / k
                rows.append(dict(mode=mode, sampling=sampling, p=p, seed=seed, method=n, frac_fixed=fixed, **ev(Ar)))
            print(mode, sampling, p, seed, {r['method']: round(r['MAE@60'], 3) for r in rows[-5:]}, flush=True)
R = pd.DataFrame(rows)
for h in ['MAE@15', 'MAE@30', 'MAE@60']:
    cor = R[R.method == 'corrupted (no repair)'].set_index(['mode', 'sampling', 'p', 'seed'])[h]
    R[f'gap_{h}'] = [(cor[tuple(r[['mode', 'sampling', 'p', 'seed']])] - r[h]) / (cor[tuple(r[['mode', 'sampling', 'p', 'seed']])] - clean[h]) for _, r in R.iterrows()]
R.to_csv(f'results/18_repair_downstream_{tag}.csv', index=False); json.dump(clean, open(f'results/18_clean_{tag}.json', 'w'))
pd.set_option('display.width', 250)
print(R.groupby(['mode', 'sampling', 'p', 'method'])[['frac_fixed', 'MAE@60', 'gap_MAE@15', 'gap_MAE@60']].mean().round(3))
