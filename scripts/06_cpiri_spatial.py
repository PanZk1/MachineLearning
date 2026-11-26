"""Step 7: train CPiRi spatial module (4-layer PE-free Transformer) on cached frozen-Sundial
hidden states with CPiRi's original objective (MAE of a flow-head sample, Sundial frozen);
then extract per-window, per-layer head-averaged spatial attention.
Usage: 06_cpiri_spatial.py TAG EPOCHS SEED"""
import os, sys, time, json, numpy as np, torch, torch.nn as nn
P = '/Users/pz/projects/MachineLearning/Project'
sys.path.insert(0, P + '/ext/CPiRi'); os.chdir(P + '/ext/CPiRi')
from baselines.Sundial.arch.modeling_sundial import SundialForPrediction
from baselines.Sundial.arch.configuration_sundial import SundialConfig
from safetensors.torch import load_model
TAG, EPOCHS, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
BS = int(os.environ.get('BS', 8)); SUBSET = os.environ.get('SUBSET', '1') == '1'
torch.manual_seed(SEED); np.random.seed(SEED); dev = 'mps'
cfg = SundialConfig.from_pretrained('baselines/Sundial/arch'); sund = SundialForPrediction(cfg)
load_model(sund, 'baselines/Sundial/ckpt/model.safetensors'); head = sund.flow_loss.to(dev).eval().requires_grad_(False)
del sund
spatial = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=768, nhead=12, dim_feedforward=3072, batch_first=True,
          norm_first=True, activation='gelu', dropout=0.3), num_layers=4, enable_nested_tensor=False, norm=nn.LayerNorm(768)).to(dev)
H = np.load(f'{P}/data/hid_{TAG}.npy', mmap_mode='r'); starts = np.load(f'{P}/data/hid_{TAG}_starts.npy')
V = np.load(P + '/data/speed.npy'); T = len(V); TR, VA = int(T * .7), int(T * .8); L = 336
mean, std = float(V[:TR].mean()), float(V[:TR].std())
Vt = torch.tensor(V)
# split by target window end so no leakage: train if s+2L <= TR, val if within [TR,VA), test if start >= VA-? (input may overlap val)
tr = np.where(starts + 2 * L <= TR)[0]; va = np.where((starts + L >= TR) & (starts + 2 * L <= VA))[0]; te = np.where(starts + L >= VA)[0]
tr = tr[::int(os.environ.get('TRSTRIDE', 1))]
print('windows train/val/test', len(tr), len(va), len(te), flush=True)


def tgt(ix): return torch.stack([Vt[starts[i] + L:starts[i] + 2 * L] for i in ix]).to(dev)  # (B,336,N)


from torch.utils.checkpoint import checkpoint
def sample_ckpt(z):  # same Euler sampler as FlowLoss.sample(num_samples=1), but checkpointed per step (memory)
    noise = torch.randn(z.shape[0], head.in_channels, device=z.device); x = noise; n = head.num_sampling_steps
    for i in range(n):
        t = torch.full((x.shape[0],), i / n, device=z.device)
        pred = checkpoint(head.net, x, t * 1000, z, use_reentrant=False); x = x + (pred - noise) / n
    return x


def predict(h, train, ns=1, kpm=None):
    B, N, _ = h.shape; z = spatial(h, src_key_padding_mask=kpm).reshape(B * N, -1)
    if train: out = sample_ckpt(z)[:, :L]
    else: out = head.sample(z, ns).mean(1)[:, :L]
    return out.reshape(B, N, L).transpose(1, 2) * std + mean


def mmae(p, y, keep=None):
    m = (y != 0).float()
    if keep is not None: m = m * keep[:, None, :].float()
    return (torch.abs(p - y) * m).sum() / m.sum()


opt = torch.optim.Adam(spatial.parameters(), lr=1e-3, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [1, 10, 25, 40], 0.5)
log = []; t0 = time.time(); best = 1e9
for ep in range(EPOCHS):
    spatial.train(); perm = np.random.permutation(tr); ls = []
    for b in range(0, len(perm) - BS + 1, BS):
        ix = perm[b:b + BS]; h = torch.tensor(np.stack([H[i] for i in ix])).float().to(dev); y = tgt(ix)
        kpm = keep = None
        if SUBSET:  # CPiRi runner rand_index=True: random channel subset of size [N/2, N). Implemented with a
            # key-padding mask + loss mask (fixed tensor shape; avoids MPS graph recompilation per subset size)
            k = np.random.randint(207 // 2, 207); keep = torch.zeros(len(ix), 207, dtype=torch.bool, device=dev)
            keep[:, torch.randperm(207, device=dev)[:k]] = True; kpm = ~keep
        loss = mmae(predict(h, True, kpm=kpm), y, keep); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(spatial.parameters(), 3.0); opt.step(); ls.append(loss.item())
        if (b // BS) % int(os.environ.get('PE', 25)) == 0: print(f'  ep{ep} step {b // BS} loss {np.mean(ls[-25:]):.3f} {time.time() - t0:.0f}s', flush=True)
    sched.step(); spatial.eval()
    with torch.no_grad():
        vm = np.mean([mmae(predict(torch.tensor(np.stack([H[i] for i in va[b:b + 8]])).float().to(dev), False, 4), tgt(va[b:b + 8])).item()
                      for b in range(0, len(va), 8)])
    log.append(dict(ep=ep, train=float(np.mean(ls)), val=float(vm), t=time.time() - t0)); print(log[-1], flush=True)
    if vm < best: best = vm; torch.save(spatial.state_dict(), f'{P}/results/cpiri_spatial_{TAG}_s{SEED}.pt')
spatial.load_state_dict(torch.load(f'{P}/results/cpiri_spatial_{TAG}_s{SEED}.pt')); spatial.eval()
with torch.no_grad():
    tm = np.mean([mmae(predict(torch.tensor(np.stack([H[i] for i in te[b:b + 8]])).float().to(dev), False, 4), tgt(te[b:b + 8])).item()
                  for b in range(0, len(te), 8)])
    # frozen Sundial alone (identity spatial) for reference
    def pred_id(h):
        B, N, _ = h.shape; out = head.sample(h.reshape(B * N, -1), 4).mean(1)[:, :L]; return out.reshape(B, N, L).transpose(1, 2) * std + mean
    sm = np.mean([mmae(pred_id(torch.tensor(np.stack([H[i] for i in te[b:b + 8]])).float().to(dev)), tgt(te[b:b + 8])).item()
                  for b in range(0, len(te), 8)])
print('TEST MAE (336-step avg) CPiRi', tm, ' frozen-Sundial-only', sm, flush=True)
json.dump(dict(log=log, test_mae=float(tm), sundial_only_test_mae=float(sm)), open(f'{P}/results/cpiri_{TAG}_s{SEED}.json', 'w'))

# ---- attention extraction over ALL windows: (W, layers, N, N) head-averaged, fp16
A_out = np.lib.format.open_memmap(f'{P}/data/attn_{TAG}_s{SEED}.npy', 'w+', np.float16, (len(starts), 4, 207, 207))
with torch.no_grad():
    for b in range(0, len(starts), 16):
        x = torch.tensor(np.asarray(H[b:b + 16])).float().to(dev); atts = []
        for lyr in spatial.layers:
            xn = lyr.norm1(x); a, w = lyr.self_attn(xn, xn, xn, need_weights=True, average_attn_weights=True)
            atts.append(w); x = x + a; x = x + lyr._ff_block(lyr.norm2(x))
        A_out[b:b + 16] = torch.stack(atts, 1).half().cpu().numpy()
A_out.flush(); print('attention saved', A_out.shape, f'{time.time()-t0:.0f}s')
