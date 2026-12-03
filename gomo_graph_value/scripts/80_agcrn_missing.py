"""AGCRN (official model code, ext/AGCRN) under the ACSC-GCRN evaluation protocol (Xu et al., Discover Computing 2026,
29:654, Sects. 4.5 / 5.1) -- the baseline + missing-data framework for reproducing that benchmark.

PROTO=paper (default):
  * chronological split first (METR-LA 7:1:2, PEMS04/08 6:2:2), 12 -> 12 steps;
  * z-score statistics from the TRAINING split only;
  * synthetic missingness only on each sample's 12-step HISTORICAL window, drawn deterministically per
    (dataset, sample, pattern, rate, MSEED) so every method sees the same realisation; future targets untouched;
  * target-validity mask V = 1[raw target != null_val (0.0)]; masked MAE on NORMALISED values for training,
    metrics on the original scale over V.
  * training budget (Sect. 5.9): 50 epochs, batch 64, Adam lr 1e-3, wd 0, grad-norm clip 5, checkpoint with the lowest
    validation MAE (no early stopping), seeds 2024/2025/2026; AGCRN hidden 64, 2 layers, cheb order 2, embed dim 10;
  * metrics over valid targets V; MAPE = 100 * mean(|e| / max(|y|, 1e-5)).
  Patterns -- paper gives rates 10..50% and 'maximum temporal block length six'; the exact samplers are not specified,
  so these are OUR definitions (rate = expected fraction of missing entries of the window):
    random : each (step, node) entry missing independently with prob RATE
    block  : per (sample, node), blocks of length U{1..BLOCK_LEN} at random starts until round(RATE*12) steps are missing
    node   : each node's whole 12-step window missing with prob RATE
  Missing inputs are FILLed (zero = raw 0 before normalisation); MASKCH=1 feeds the mask as a 2nd channel.
PROTO=official: AGCRN's own recipe (whole-series z-score, real-value L1, unmasked metrics) -- for checking that this
  script reproduces ext/AGCRN/model/Run.py (slurm/80_agcrn_official.sh) with MISS=none.
Env: DATASET=PEMSD4|PEMSD8|METRLA|GOMO:<slice> PROTO=paper MISS=none|random|block|node RATE=0.2 BLOCK_LEN=6
     FILL=zero|last|mean MASKCH=0 SEED=2024 MSEED=<SEED> EPOCHS=50 (official: conf) OUT=<name>
Usage: 80_agcrn_missing.py  -> results/agcrn/<OUT>.json"""
import os, sys, json, time, copy, configparser, types, numpy as np, torch, torch.nn as nn
P = '/home/pzhou27/project/ML_task'; A = f'{P}/ext/AGCRN'; sys.path.insert(0, A)
from model.AGCRN import AGCRN
from lib.TrainInits import init_seed
env = lambda k, d: type(d)(os.environ.get(k, d))
DS, PROTO, MISS, RATE, BLEN = env('DATASET', 'PEMSD4'), env('PROTO', 'paper'), env('MISS', 'none'), env('RATE', 0.2), env('BLOCK_LEN', 6)
FILL, MASKCH = env('FILL', 'zero'), env('MASKCH', 0)
dev = 'cuda'; LAG = HOR = 12

# ---------------- data ----------------
if DS.startswith('GOMO:'):
    raw = np.load(f'{P}/data/gomo/slice_{DS[5:]}/flow.npy').astype(np.float64); conf, split = 'PEMSD4', (0.7, 0.1)
elif DS == 'METRLA':
    raw = np.load(f'{P}/data/metrla/speed.npy').astype(np.float64); conf, split = 'PEMSD4', (0.7, 0.1)
else:
    raw = np.load(f'{A}/data/PeMSD{DS[-1]}/pems0{DS[-1]}.npz')['data'][:, :, 0].astype(np.float64); conf, split = DS, (0.6, 0.2)
cfg = configparser.ConfigParser(); cfg.read(f'{A}/model/{conf}_AGCRN.conf')
OFF = PROTO == 'official'
SEED = env('SEED', int(cfg['train']['seed']) if OFF else 2024); MSEED = env('MSEED', SEED); init_seed(SEED)
EPOCHS = env('EPOCHS', int(cfg['train']['epochs']) if OFF else 50)
LR, CLIP, EMB = (float(cfg['train']['lr_init']), 0.0, int(cfg['model']['embed_dim'])) if OFF else (1e-3, 5.0, 10)
T, N = raw.shape
if PROTO == 'official':  # split_data_by_ratio(val 0.2, test 0.2)
    tr_end, va_end = T - 2 * int(T * 0.2), T - int(T * 0.2); mean, std = raw.mean(), raw.std()
else:
    tr_end = int(round(T * split[0])); va_end = tr_end + int(round(T * split[1]))
    mean, std = raw[:tr_end].mean(), raw[:tr_end].std()


def split_windows(a, b):
    """official Add_Window_Horizon semantics: X = [s, s+12), Y = [s+12, s+24) inside each split."""
    s = np.arange(a, b - LAG - HOR + 1); return s


def window_mask(starts, salt):
    """(S, LAG, N) availability of each sample's historical window; deterministic per sample."""
    S = len(starts); rng = np.random.default_rng([MSEED, salt, {'none': 0, 'random': 1, 'block': 2, 'node': 3}[MISS], int(RATE * 1e4)])
    m = np.ones((S, LAG, N), bool)
    if MISS == 'random':
        m &= rng.random((S, LAG, N)) >= RATE
    elif MISS == 'block':
        # exact rate: k = floor(RATE*LAG) + Bernoulli(frac) missing steps per (sample, node) -> E[k]/LAG = RATE;
        # blocks of length min(U{1..BLEN}, remaining) at random starts until exactly k steps are missing (overlaps
        # only add the new steps, so k is never exceeded). Patterns come from a seeded library per k (speed).
        lib = {}
        for k in range(LAG + 1):
            pats = np.zeros((2048, LAG), bool)
            for p in pats:
                while p.sum() < k:
                    L = min(int(rng.integers(1, BLEN + 1)), k - int(p.sum())); st = int(rng.integers(0, LAG - L + 1)); p[st:st + L] = True
            lib[k] = pats
        kk = int(np.floor(RATE * LAG)) + (rng.random((S, N)) < RATE * LAG - np.floor(RATE * LAG))
        pick = rng.integers(0, 2048, (S, N)); miss = np.zeros((S, N, LAG), bool)
        for k in np.unique(kk): sel = kk == k; miss[sel] = lib[k][pick[sel]]
        m &= ~miss.transpose(0, 2, 1)
    elif MISS == 'node':
        m &= ~(rng.random((S, 1, N)) < RATE)
    elif MISS != 'none':
        raise ValueError(MISS)
    return m


def build(a, b, salt):
    s = split_windows(a, b); xi = s[:, None] + np.arange(LAG); yi = s[:, None] + LAG + np.arange(HOR)
    x = raw[xi]; m = window_mask(s, salt)
    if FILL == 'zero': xf = np.where(m, x, 0.0)
    elif FILL == 'mean': xf = np.where(m, x, mean)
    elif FILL == 'last':
        xf = np.where(m, x, np.nan)
        for t in range(LAG): xf[:, t] = np.where(np.isnan(xf[:, t]), xf[:, t - 1] if t else mean, xf[:, t])
    else: raise ValueError(FILL)
    xn = (xf - mean) / std; feat = np.stack([xn, m.astype(np.float64)], -1) if MASKCH else xn[..., None]
    y = raw[yi]; return feat, y, m


(xtr, ytr, mtr), (xva, yva, _), (xte, yte, mte) = build(0, tr_end, 1), build(tr_end, va_end, 2), build(va_end, T, 3)
to = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
xtr, ytr, xva, yva, xte, yte = map(to, (xtr, ytr, xva, yva, xte, yte))
print(f'{DS} proto={PROTO} miss={MISS} rate={RATE} input-missing(test)={1 - mte.mean():.3f} '
      f'train/val/test {len(xtr)}/{len(xva)}/{len(xte)} mean/std={mean:.2f}/{std:.2f}', flush=True)

# ---------------- model (official) ----------------
args = types.SimpleNamespace(num_nodes=N, input_dim=xtr.shape[-1], output_dim=1, horizon=HOR,
                             rnn_units=int(cfg['model']['rnn_units']), num_layers=int(cfg['model']['num_layers']),
                             embed_dim=EMB, cheb_k=int(cfg['model']['cheb_order']), default_graph=True)
model = AGCRN(args).to(dev)
for p in model.parameters():
    nn.init.xavier_uniform_(p) if p.dim() > 1 else nn.init.uniform_(p)
opt = torch.optim.Adam(model.parameters(), lr=LR, eps=1e-8, weight_decay=0)
BS, PAT = int(cfg['train']['batch_size']), int(cfg['train']['early_stop_patience'])


def loss_fn(out, y):
    if PROTO == 'official': return (out - y).abs().mean()  # real_value=True: model emits real values, L1
    v = y != 0; return ((out - (y - mean) / std).abs() * v).sum() / v.sum().clamp(min=1)  # masked MAE, normalised


def to_real(out): return out if PROTO == 'official' else out * std + mean


def predict(x):
    model.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(x), BS): out.append(model(x[b:b + BS], None, teacher_forcing_ratio=0.)[..., 0])
    return torch.cat(out)


best, bad, t0 = (np.inf, None), 0, time.time()
for ep in range(1, EPOCHS + 1):
    model.train(); perm = torch.randperm(len(xtr), device=dev); ls = []
    for b in range(0, len(xtr) - BS + 1, BS):  # drop_last=True as official
        ix = perm[b:b + BS]; loss = loss_fn(model(xtr[ix], None, teacher_forcing_ratio=0.5)[..., 0], ytr[ix])
        opt.zero_grad(); loss.backward()
        if CLIP: nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step(); ls.append(loss.item())
    if OFF:
        nv = len(xva) // BS * BS; vl = loss_fn(predict(xva[:nv]), yva[:nv]).item()  # official val loader: drop_last
    else:  # paper: lowest validation MAE on the original scale over valid targets
        pv = to_real(predict(xva)); v = yva != 0; vl = (pv - yva)[v].abs().mean().item()
    if vl < best[0]: best, bad = (vl, copy.deepcopy(model.state_dict())), 0
    else: bad += 1
    print(f'ep {ep} train {np.mean(ls):.4f} val {vl:.4f} ({time.time() - t0:.0f}s)', flush=True)
    if OFF and bad >= PAT: print('early stop', flush=True); break
model.load_state_dict(best[1]); pt = to_real(predict(xte))


def metrics(pred, y):
    m = torch.ones_like(y, dtype=torch.bool) if PROTO == 'official' else y != 0
    e, yt = (pred - y)[m], y[m]
    mape = ((e.abs() / yt.abs().clamp(min=1e-5)).mean() if not OFF else (e[yt > 0].abs() / yt[yt > 0]).mean()).item() * 100
    return dict(MAE=e.abs().mean().item(), RMSE=e.pow(2).mean().sqrt().item(), MAPE=mape)


res = {'avg': metrics(pt, yte), **{f'h{h}': metrics(pt[:, h - 1], yte[:, h - 1]) for h in (3, 6, 12)}}
print('test', {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in res.items()}, flush=True)
OUT = env('OUT', f'{DS.replace(":", "_")}__{PROTO}__{MISS}{"_" + str(RATE) if MISS != "none" else ""}__{FILL}{"_mch" if MASKCH else ""}__s{SEED}_m{MSEED}')
os.makedirs(f'{P}/results/agcrn', exist_ok=True)
json.dump(dict(dataset=DS, proto=PROTO, miss=MISS, rate=RATE, block_len=BLEN, fill=FILL, maskch=MASKCH, seed=SEED, mseed=MSEED,
               input_missing_test=float(1 - mte.mean()), best_val=best[0], epochs_run=ep, test=res),
          open(f'{P}/results/agcrn/{OUT}.json', 'w'), indent=1)
