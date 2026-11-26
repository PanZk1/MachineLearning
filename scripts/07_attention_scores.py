"""Step 8: proposal's stability-aware score S = mean_w r - lambda * std_w r from CPiRi attention,
per layer & direction; select (layer, direction, lambda) on VALIDATION corruption seeds, report on TEST seeds.
Also: how much is attention explained by Pearson / co-missingness / distance?
Usage: 07_attention_scores.py ATTN_TAG"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
sys.path.insert(0, 'scripts'); from common import *
TAG = sys.argv[1]
A, V, D, E = load()
Att = np.load(f'data/attn_{TAG}.npy', mmap_mode='r'); st = np.load(f'data/hid_{TAG.rsplit("_s", 1)[0]}_starts.npy')
use = np.where(st + 336 <= TR)[0]  # only windows whose INPUT is in the training period
print('windows used', len(use))
eye = np.eye(N, dtype=bool)


def row_pct(a):  # a: (W,N,N) -> row-wise percentile ranks excluding self
    a = a.astype(np.float32).copy(); a[:, eye] = -np.inf
    r = np.argsort(np.argsort(a, -1), -1).astype(np.float32)  # 0..N-1, self at 0
    return (r - 1) / (N - 2)  # self -> negative, others in [0,1]


S = {}
layers = {f'L{l}': [l] for l in range(4)}; layers['Lmean'] = [0, 1, 2, 3]
for ln, ls in layers.items():
    a = np.mean([np.asarray(Att[use, l]) for l in ls], 0)  # (W,N,N)
    S[f'{ln}_meanattn'] = a.mean(0)
    r = row_pct(a); mu, sd = r.mean(0), r.std(0)
    for lam in [0, 0.5, 1, 2, 4]:
        S[f'{ln}_rank_lam{lam}'] = mu - lam * sd
# directions
S2 = {}
for k, s in S.items():
    S2[k + '_ij'] = s; S2[k + '_ji'] = s.T; S2[k + '_sym'] = (s + s.T) / 2
np.savez_compressed(f'results/attn_scores_{TAG}.npz', **S2)

# ---- what does attention encode?
B = dict(np.load('results/baseline_scores.npz'))
ref = {'pearson': B['pearson_masked'], 'resid_corr': B['resid_corr'], 'comissing': B['comissing_jaccard'],
       'neg_euclid': B['neg_euclid'], 'adj>0': (A > 0).astype(float)}
print('\nSpearman(attention score, X) over off-diagonal pairs')
info = {}
for k in ['L0_meanattn_sym', 'L3_meanattn_sym', 'Lmean_rank_lam0_sym', 'Lmean_rank_lam1_sym']:
    info[k] = {n: float(spearmanr(S2[k][OFF], v[OFF])[0]) for n, v in ref.items()}
    print(f'  {k:24s}', {n: round(x, 3) for n, x in info[k].items()})


def evaluate(scores, seeds):
    rows = []
    for mode, sampling in [('delete', 'random'), ('add', 'random'), ('add', 'dist_matched')]:
        for p in [0.05, 0.1, 0.2]:
            for seed in seeds:
                Ac, lab, cand = corrupt(A, mode, p, seed, sampling, E)
                for name, sc in scores.items():
                    rows.append(dict(mode=mode, sampling=sampling, p=p, seed=seed, method=name, **detect_metrics(sc, lab, cand, mode)))
    return pd.DataFrame(rows)


val = evaluate(S2, range(2000, 2005))
vm = val.groupby(['mode', 'sampling', 'method']).AUPRC.mean()
sel = {}
for (mode, sampling) in [('delete', 'random'), ('add', 'random'), ('add', 'dist_matched')]:
    v = vm.loc[(mode, sampling)]
    best_rank = v[[i for i in v.index if 'rank' in i]].idxmax()
    best_mean = v[[i for i in v.index if 'meanattn' in i]].idxmax()
    sel[(mode, sampling)] = (best_rank, best_mean)
    print(f'VAL select {mode}/{sampling}: stability-aware={best_rank} ({v[best_rank]:.3f})  mean-attn={best_mean} ({v[best_mean]:.3f})')
test_scores = {k: S2[k] for pair in sel.values() for k in pair}
te = evaluate(test_scores, range(1000, 1005))
rows = []
for (mode, sampling), (br, bm) in sel.items():
    for lab_, k in [('CPiRi stability-aware (proposal)', br), ('CPiRi mean attention', bm)]:
        d = te[(te['mode'] == mode) & (te.sampling == sampling) & (te.method == k)].groupby('p')[['AUPRC', 'P@K']].mean()
        for p, r in d.iterrows(): rows.append(dict(mode=mode, sampling=sampling, p=p, method=lab_, AUPRC=r.AUPRC, PK=r['P@K'], cfg=k))
R = pd.DataFrame(rows); R.to_csv(f'results/07_attn_detection_{TAG}.csv', index=False)
pd.set_option('display.width', 250)
print(R.pivot_table(index=['mode', 'sampling', 'method'], columns='p', values='AUPRC').round(3))
json.dump(dict(spearman=info, selected={f'{a}/{b}': v for (a, b), v in sel.items()}), open(f'results/07_attn_info_{TAG}.json', 'w'), indent=1)
