"""Sundial last-token cache under REAL outage masks (no leakage): each slice sensor j is assigned one donor sensor
(from the 107 mask bank, POOL=tr|te) and inherits the donor's time-aligned missing pattern; masked steps are zero-filled
(exactly how real gaps already appear in flow.npy) BEFORE the frozen Sundial encoder runs. Same L / STRIDE /
normalisation as 70_sundial_cache.py.
Usage: 109_masked_cache.py SLICE_TAG POOL SEED -> data/gomo/slice_TAG/sundial_L336_s4_m{POOL}{SEED}.npy (+ _assign.npy (N,) donor columns)"""
import os, sys, time, numpy as np, torch
P = '/home/pzhou27/project/ML_task'; C = f'{P}/ext/CPiRi'; sys.path.insert(0, C)
from baselines.Sundial.arch.modeling_sundial import SundialForPrediction
from baselines.Sundial.arch.configuration_sundial import SundialConfig
from safetensors.torch import load_model
TAG, POOL, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]); L, STRIDE, WB = 336, 4, 4; dev = 'cuda'
S = f'{P}/data/gomo/slice_{TAG}'; SUF = f'L{L}_s{STRIDE}_m{POOL}{SEED}'
cfg = SundialConfig.from_pretrained(f'{C}/baselines/Sundial/arch'); sund = SundialForPrediction(cfg)
load_model(sund, f'{C}/baselines/Sundial/ckpt/model.safetensors'); sund.to(dev).eval(); enc = sund.model

V = np.load(f'{S}/flow.npy').astype(np.float32); T, N = V.shape
TR = int(T * .7); mean, std = float(V[:TR][V[:TR] > 0].mean()), float(V[:TR][V[:TR] > 0].std())  # = 70 / 60_cpiri
bank = np.load(f'{S}/realmask_bank.npz'); bad = bank[f'bad_{POOL}']
asg = np.random.default_rng([109, SEED, 0 if POOL == 'tr' else 1]).integers(0, bad.shape[1], N); Bm = bad[:, asg]
np.save(f'{S}/sundial_{SUF}_assign.npy', asg)
print(f'pool {POOL} seed {SEED}: donors {bad.shape[1]}, masked frac {Bm.mean():.4f}', flush=True)
Zt = torch.tensor(np.where((V > 0) & ~Bm, (V - mean) / std, 0.0), device=dev)
tt = np.arange(L - 1, T, STRIDE); off = torch.arange(-L + 1, 1, device=dev)
assert (tt == np.load(f'{S}/sundial_L{L}_s{STRIDE}_t.npy')).all()
out = np.lib.format.open_memmap(f'{S}/sundial_{SUF}.npy', mode='w+', dtype=np.float16, shape=(len(tt), N, cfg.hidden_size))
t0 = time.time()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):  # same precision as the default cache (bf16)
    for b in range(0, len(tt), WB):
        ix = torch.as_tensor(tt[b:b + WB], device=dev); x = Zt[ix[:, None] + off]
        B = x.shape[0]; x = x.transpose(1, 2).reshape(B * N, L)
        out[b:b + B] = enc(x).last_hidden_state[:, -1, :].reshape(B, N, -1).float().cpu().numpy().astype(np.float16)
        if b % (WB * 200) == 0: print(f'{b}/{len(tt)} {time.time() - t0:.0f}s', flush=True)
out.flush(); print(f'done {out.shape} {time.time() - t0:.0f}s', flush=True)
