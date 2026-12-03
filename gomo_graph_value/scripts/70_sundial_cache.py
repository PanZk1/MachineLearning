"""Cache frozen Sundial last-token hidden states per channel, so the graph-repair model (step 4) trains in minutes
instead of hours. Same encoder call, normalisation and input length as 60_cpiri_train.py (pretrained Sundial,
NOT the CPiRi-finetuned backbone -- keeps the repair model independent of CPiRi's forecasting run).
  window ending at t uses x[t-L+1..t]; cached for t = L-1, L-1+STRIDE, ...  (STRIDE=4 -> hourly at 15 min)
Env: L=336 STRIDE=4 WB=4 (windows per batch) PREC=bf16|fp32 (CPiRi's authors cache in fp32: 'AMP causes
     numerical problems'; fp32 output gets suffix _fp32)
Usage: 70_sundial_cache.py SLICE_TAG -> data/gomo/slice_TAG/sundial_L{L}_s{STRIDE}.npy (n_win, N, 768) fp16
                                       + sundial_L{L}_s{STRIDE}_t.npy (window end indices)"""
import os, sys, time, numpy as np, torch
P = '/home/pzhou27/project/ML_task'; C = f'{P}/ext/CPiRi'; sys.path.insert(0, C)
from baselines.Sundial.arch.modeling_sundial import SundialForPrediction
from baselines.Sundial.arch.configuration_sundial import SundialConfig
from safetensors.torch import load_model
TAG = sys.argv[1]; env = lambda k, d: type(d)(os.environ.get(k, d))
L, STRIDE, WB, PREC = env('L', 336), env('STRIDE', 4), env('WB', 4), env('PREC', 'bf16'); dev = 'cuda'
SUF = f'L{L}_s{STRIDE}' + ('_fp32' if PREC == 'fp32' else '')
S = f'{P}/data/gomo/slice_{TAG}'

cfg = SundialConfig.from_pretrained(f'{C}/baselines/Sundial/arch'); sund = SundialForPrediction(cfg)
load_model(sund, f'{C}/baselines/Sundial/ckpt/model.safetensors'); sund.to(dev).eval(); enc = sund.model

V = np.load(f'{S}/flow.npy').astype(np.float32); T, N = V.shape
TR = int(T * .7); mean, std = float(V[:TR][V[:TR] > 0].mean()), float(V[:TR][V[:TR] > 0].std())  # = 60_cpiri
Zt = torch.tensor(np.where(V > 0, (V - mean) / std, 0.0), device=dev)
tt = np.arange(L - 1, T, STRIDE); off = torch.arange(-L + 1, 1, device=dev)
out = np.lib.format.open_memmap(f'{S}/sundial_{SUF}.npy', mode='w+', dtype=np.float16,
                                shape=(len(tt), N, cfg.hidden_size))
np.save(f'{S}/sundial_{SUF}_t.npy', tt)
t0 = time.time()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=PREC == 'bf16'):
    for b in range(0, len(tt), WB):
        ix = torch.as_tensor(tt[b:b + WB], device=dev); x = Zt[ix[:, None] + off]  # (B, L, N)
        B = x.shape[0]; x = x.transpose(1, 2).reshape(B * N, L)
        h = enc(x).last_hidden_state[:, -1, :].reshape(B, N, -1)
        out[b:b + B] = h.float().cpu().numpy().astype(np.float16)
        if b % (WB * 200) == 0: print(f'{b}/{len(tt)} {time.time() - t0:.0f}s', flush=True)
out.flush()
print(f'done {out.shape} mean/std={mean:.2f}/{std:.2f} finite={np.isfinite(out[::50]).mean():.4f} {time.time() - t0:.0f}s')
