"""Extract CPiRi spatial attention on a GO-MO slice and test it against the TRUE directed road graph (negative result).
Attention: per layer, head-averaged softmax weights a[q=i, k=j] of the PE-free spatial Transformer, over all
training-period windows (stride ATTSTRIDE). Scores kept: mean attention per layer and the proposal's stability score
mean_w(rowpct) - lam*std_w(rowpct). Compared with Pearson / lagged correlation / wave features (50_wave_events.py) on:
  (1) existence over all pairs; (2) existence vs Euclidean-distance-matched non-edges (hard negatives);
  (3) direction on one-way edges (symmetric scores are 0.5 by construction); (4) corruption detection
      (del / adddist / rev at 20%, 5 seeds); (5) Spearman of attention with Pearson and with distance.
Usage: 61_cpiri_attention.py SLICE_TAG RUN   (RUN = results/cpiri/<RUN>.pt from 60_cpiri_train.py)"""
import os, sys, json, numpy as np, torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
P = '/home/pzhou27/project/ML_task'; C = f'{P}/ext/CPiRi'; sys.path.insert(0, C); sys.path.insert(0, f'{P}/scripts')
from baselines.Sundial.arch.modeling_sundial import SundialForPrediction
from baselines.Sundial.arch.configuration_sundial import SundialConfig
from safetensors.torch import load_model
import torch.nn as nn
from gomo_corrupt import load_slice, corrupt
TAG, RUN = sys.argv[1], sys.argv[2]; ATTSTRIDE = int(os.environ.get('ATTSTRIDE', 4)); dev = 'cuda'
meta = json.load(open(f'{P}/results/cpiri/{RUN}.json')); L, mean, std = meta['L'], meta['mean'], meta['std']
cfg = SundialConfig.from_pretrained(f'{C}/baselines/Sundial/arch'); sund = SundialForPrediction(cfg)
load_model(sund, f'{C}/baselines/Sundial/ckpt/model.safetensors'); enc = sund.model.to(dev).eval()
spatial = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=768, nhead=12, dim_feedforward=3072, batch_first=True,
          norm_first=True, activation='gelu', dropout=0.3), num_layers=4, enable_nested_tensor=False, norm=nn.LayerNorm(768)).to(dev).eval()
ck = torch.load(f'{P}/results/cpiri/{RUN}.pt'); spatial.load_state_dict(ck['spatial'])
if ck['enc'] is not None: enc.load_state_dict(ck['enc'])

V = np.load(f'{P}/data/gomo/slice_{TAG}/flow.npy').astype(np.float32); T, N = V.shape; TR = int(T * .7)
Vt = torch.tensor(V, device=dev); Zt = torch.where(Vt > 0, (Vt - mean) / std, 0.0)
ends = np.arange(L - 1, TR, ATTSTRIDE); off_x = torch.arange(-L + 1, 1, device=dev)
S1, S2, R1, R2 = (torch.zeros(4, N, N, device=dev, dtype=torch.float64) for _ in range(4)); eye = torch.eye(N, dtype=torch.bool, device=dev)
with torch.no_grad():
    for b in range(0, len(ends), 4):
        ix = torch.as_tensor(ends[b:b + 4], device=dev); B = len(ix)
        x = Zt[ix[:, None] + off_x].transpose(1, 2).reshape(B * N, L)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = enc(x).last_hidden_state[:, -1, :].float().reshape(B, N, -1)
        for l, lyr in enumerate(spatial.layers):
            xn = lyr.norm1(h); a, w = lyr.self_attn(xn, xn, xn, need_weights=True, average_attn_weights=True)
            h = h + a; h = h + lyr._ff_block(lyr.norm2(h))
            w = w.double(); S1[l] += w.sum(0); S2[l] += (w ** 2).sum(0)
            wr = w.masked_fill(eye, -1.0); r = wr.argsort(-1).argsort(-1).double(); r = (r - 1) / (N - 2)  # row percentile, self -> <0
            R1[l] += r.sum(0); R2[l] += (r ** 2).sum(0)
        if b % 400 == 0: print(f'attention windows {b}/{len(ends)}', flush=True)
n = len(ends); Am = (S1 / n).cpu().numpy(); Rm = (R1 / n).cpu().numpy(); Rs = np.sqrt(np.maximum((R2 / n).cpu().numpy() - Rm ** 2, 0))
np.savez_compressed(f'{P}/results/cpiri/attn_{RUN}.npz', mean_attn=Am.astype(np.float32), rowpct_mean=Rm.astype(np.float32), rowpct_std=Rs.astype(np.float32), n_windows=n)

g = load_slice(TAG); A = g['A'].astype(bool); off = ~np.eye(N, dtype=bool); xy = g['xy']; Eu = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
wb = dict(np.load(f'{P}/data/gomo/slice_{TAG}/wave_bank.npz'))
def zanti(M): D = M - M.T; return D / (np.abs(D[off]).std() + 1e-9)
sc = {}
for l in range(4):
    sc[f'attn_L{l}'] = Am[l]; sc[f'attn_L{l}_T'] = Am[l].T; sc[f'attn_L{l}_sym'] = (Am[l] + Am[l].T) / 2
    for lam in [0, 1]: sc[f'stab_L{l}_lam{lam}'] = Rm[l] - lam * Rs[l]
sc['attn_Lmean_sym'] = sum(sc[f'attn_L{l}_sym'] for l in range(4)) / 4
sc['pearson_flow'] = wb['pearson_flow']; sc['pearson_occ'] = wb['pearson_occ']; sc['lagcorr_occ_K2'] = wb['lagcorr_occ_K2']
sc['neg_euclid'] = -Eu
W = zanti(wb['rc_p90_K2']) - zanti(wb['on_p90_K2']); sc['wave_W_p90_K2'] = W; sc['pearson+wave'] = (wb['pearson_flow'] - wb['pearson_flow'][off].mean()) / wb['pearson_flow'][off].std() + 0.5 * W

# (1) existence, all pairs; (2) vs distance-matched non-edges
rng = np.random.default_rng(0); E1 = np.argwhere(A & off); NE = np.argwhere(~A & off)
de, dn = Eu[E1[:, 0], E1[:, 1]], Eu[NE[:, 0], NE[:, 1]]; bins = np.quantile(de, np.linspace(0, 1, 21)); bins[-1] += 1e-6; neg = []
for b in range(20):
    pool = np.where((dn >= bins[b]) & (dn < bins[b + 1]))[0]; neg += list(rng.choice(pool, min(((de >= bins[b]) & (de < bins[b + 1])).sum(), len(pool)), replace=False))
NEs = NE[np.array(neg)]; ow = np.argwhere(A & ~A.T)
res = {}
for k, s in sc.items():
    y = A[off]; v = s[off]
    hard = np.r_[s[E1[:, 0], E1[:, 1]], s[NEs[:, 0], NEs[:, 1]]]; yh = np.r_[np.ones(len(E1)), np.zeros(len(NEs))]
    d = s[ow[:, 0], ow[:, 1]] - s[ow[:, 1], ow[:, 0]]
    res[k] = dict(auc_all=float(roc_auc_score(y, v)), auprc_all=float(average_precision_score(y, v)), base_all=float(y.mean()),
                  auc_hard=float(roc_auc_score(yh, hard)), dir_acc=float(((d > 0).sum() + 0.5 * (d == 0).sum()) / len(d)))
# (4) corruption detection
def detect(s, spec):
    Wc, lab = corrupt(g, spec); Ac = Wc > 0; ch = lab['changed']; mode = spec.split(':')[0]
    if mode == 'del':
        cand = np.argwhere(~Ac & off); pos = set(map(tuple, ch)); score = s[cand[:, 0], cand[:, 1]]
    elif mode == 'adddist':
        cand = np.argwhere(Ac & off); pos = set(map(tuple, ch)); score = -s[cand[:, 0], cand[:, 1]]
    else:  # rev: changed = original (i,j); corrupted graph holds (j,i)
        cand = np.argwhere(Ac & off); pos = set((j, i) for i, j in ch); score = s[cand[:, 1], cand[:, 0]] - s[cand[:, 0], cand[:, 1]]
    y = np.array([tuple(c) in pos for c in cand]); return average_precision_score(y, score), y.mean()
for k in res:
    for spec in ['del:0.2', 'adddist:0.2', 'rev:0.2']:
        r = [detect(sc[k], f'{spec}:{s_}') for s_ in range(5)]
        res[k][f'AUPRC_{spec}'] = float(np.mean([a for a, _ in r])); res[k][f'base_{spec}'] = float(np.mean([b for _, b in r]))
# (5) what attention encodes
enc_info = {f'attn_L{l}_sym': dict(spearman_pearson=float(spearmanr(sc[f'attn_L{l}_sym'][off], sc['pearson_flow'][off])[0]),
                                    spearman_neg_euclid=float(spearmanr(sc[f'attn_L{l}_sym'][off], -Eu[off])[0]),
                                    spearman_adj=float(spearmanr(sc[f'attn_L{l}_sym'][off], A[off])[0]),
                                    asym_frac=float(np.abs(Am[l] - Am[l].T)[off].mean() / (Am[l][off].mean() + 1e-12))) for l in range(4)}
print(f'\n{TAG} / {RUN}: {n} windows | edges {A.sum()} one-way {len(ow)}')
cols = ['auc_all', 'auprc_all', 'auc_hard', 'dir_acc', 'AUPRC_del:0.2', 'AUPRC_adddist:0.2', 'AUPRC_rev:0.2']
print(f"{'score':18s} " + ' '.join(f'{c:>16s}' for c in cols))
for k, r in res.items(): print(f'{k:18s} ' + ' '.join(f'{r[c]:16.3f}' for c in cols))
print('base rates', {c: round(res['pearson_flow'][c.replace('AUPRC', 'base')], 4) for c in cols if c.startswith('AUPRC')}, 'all-pairs', round(res['pearson_flow']['base_all'], 4))
for k, v in enc_info.items(): print(k, {a: round(b, 3) for a, b in v.items()})
json.dump(dict(slice=TAG, run=RUN, n_windows=n, scores=res, attention_encodes=enc_info), open(f'{P}/results/61_attn_{RUN}.json', 'w'), indent=1)
