"""Sundial last-token caches for PEMS04/08 so 108 can run SELF=tf (Sundial + Transformer) on PEMS.
Mirrors 70 (clean) + 109 (real-outage masked) exactly, adapted to PEMS:
  series = stdata.load(TAG, DT).V (DT-min aggregate, 0 = missing); normalisation = train-split (60 %) mean/std of
  observed values (= 108's mean/std); windows end at tt = arange(L-1, T, 60//DT) (= 108 PEMS hourly origins);
  masks = GO-MO donor bank transplanted by minute (= 108: row floor(k*DT/15) mod rows), donor assignment
  rng([109, k, 0 tr | 1 te]) (= 108 PEMS branch); masked steps zero-filled before the frozen encoder.
Usage: 114_pems_sundial_cache.py PEMS04|PEMS08 DT -> data/pems_cache/<TAG>_dt<DT>/sundial_L336_s4{,_mtr0..2,_mte0..2}.npy + _t.npy"""
import os, sys, time, numpy as np, torch
P = '/home/pzhou27/project/ML_task'; C = f'{P}/ext/CPiRi'; sys.path.insert(0, C); sys.path.insert(0, f'{P}/scripts')
import stdata
from baselines.Sundial.arch.modeling_sundial import SundialForPrediction
from baselines.Sundial.arch.configuration_sundial import SundialConfig
from safetensors.torch import load_model
TAG, DT = sys.argv[1], int(sys.argv[2]); L, WB, K = 336, 4, 3; dev = 'cuda'
OUT = f'{P}/data/pems_cache/{TAG}_dt{DT}'; os.makedirs(OUT, exist_ok=True)
cfg = SundialConfig.from_pretrained(f'{C}/baselines/Sundial/arch'); sund = SundialForPrediction(cfg)
load_model(sund, f'{C}/baselines/Sundial/ckpt/model.safetensors'); sund.to(dev).eval(); enc = sund.model
d = stdata.load(TAG, DT); V, TR = d.V, d.TR; T, N = V.shape
mean, std = float(V[:TR][V[:TR] > 0].mean()), float(V[:TR][V[:TR] > 0].std())
tt = np.arange(L - 1, T, 60 // DT); np.save(f'{OUT}/sundial_L{L}_s4_t.npy', tt)
bank = dict(np.load(f'{P}/data/gomo/slice_h1_c500_dense/realmask_bank.npz'))
_m = (np.arange(T) * DT // 15) % bank['bad_tr'].shape[0]; bank = {k: bank[k][_m] for k in ('bad_tr', 'bad_te')}
off = torch.arange(-L + 1, 1, device=dev)


def run(suf, Bm):
    Zt = torch.tensor(np.where((V > 0) & ~Bm, (V - mean) / std, 0.0), device=dev)
    out = np.lib.format.open_memmap(f'{OUT}/sundial_{suf}.npy', mode='w+', dtype=np.float16, shape=(len(tt), N, cfg.hidden_size))
    t0 = time.time()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for b in range(0, len(tt), WB):
            ix = torch.as_tensor(tt[b:b + WB], device=dev); x = Zt[ix[:, None] + off]
            B = x.shape[0]; x = x.transpose(1, 2).reshape(B * N, L)
            out[b:b + B] = enc(x).last_hidden_state[:, -1, :].reshape(B, N, -1).float().cpu().numpy().astype(np.float16)
    out.flush(); print(f'{TAG} dt{DT} {suf}: {out.shape} masked {Bm.mean():.4f}  {time.time() - t0:.0f}s', flush=True)


run(f'L{L}_s4', np.zeros((T, N), bool))
for pool in ('tr', 'te'):
    for k in range(K):
        asg = np.random.default_rng([109, k, 0 if pool == 'tr' else 1]).integers(0, bank[f'bad_{pool}'].shape[1], N)
        np.save(f'{OUT}/sundial_L{L}_s4_m{pool}{k}_assign.npy', asg); run(f'L{L}_s4_m{pool}{k}', bank[f'bad_{pool}'][:, asg])
