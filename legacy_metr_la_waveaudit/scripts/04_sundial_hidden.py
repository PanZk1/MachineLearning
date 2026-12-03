"""Step 5: cache frozen-Sundial last-token hidden states for strided 336-step windows
(= CPiRi's frozen temporal encoder; equivalent to official training before fintune_EPOCHS).
Usage: python 04_sundial_hidden.py STRIDE [mask]   ('mask' -> pass zero readings as mask=0)"""
import os, sys, time, numpy as np, torch
P = '/Users/pz/projects/MachineLearning/Project'
os.chdir(P + '/ext/CPiRi'); sys.path.insert(0, P + '/ext/CPiRi')
from baselines.Sundial.arch.modeling_sundial import SundialForPrediction
from baselines.Sundial.arch.configuration_sundial import SundialConfig
import torch.nn.functional as F
from safetensors.torch import load_model
STRIDE = int(sys.argv[1]); USE_MASK = len(sys.argv) > 2 and sys.argv[2] == 'mask'
LIMIT = int(os.environ.get('LIMIT', 0))
L = 336; dev = 'mps'
cfg = SundialConfig.from_pretrained('baselines/Sundial/arch'); m = SundialForPrediction(cfg)
load_model(m, 'baselines/Sundial/ckpt/model.safetensors'); m.eval().to(dev)
V = np.load(P + '/data/speed.npy'); T = len(V); TR = int(T * .7)
mean, std = V[:TR].mean(), V[:TR].std(); Z = (V - mean) / std
if USE_MASK:  # monkeypatch patch embedding: mask=0 where reading is missing (0 mph)
    emb = m.model.embed_layer; null = (0 - mean) / std
    def fwd(x):
        mask = (x != null).float(); x = x * mask
        x = x.unfold(-1, 16, 16); mask = mask.unfold(-1, 16, 16)
        x = torch.cat([x, mask], -1)
        return emb.dropout(emb.output_layer(emb.act(emb.hidden_layer(x)))) + emb.residual_layer(x)
    emb.forward = fwd
starts = np.arange(0, T - 2 * L + 1, STRIDE)  # window [s, s+L) input, [s+L, s+2L) target
if LIMIT: starts = starts[:LIMIT]
tag = f'stride{STRIDE}' + ('_mask' if USE_MASK else '')
H = np.lib.format.open_memmap(f'{P}/data/hid_{tag}.npy', 'w+', np.float16, (len(starts), 207, 768))
np.save(f'{P}/data/hid_{tag}_starts.npy', starts)
Zt = torch.from_numpy(Z).float()
bw = 8  # windows per batch -> 8*207 sequences
t0 = time.time()
with torch.inference_mode():
    for b in range(0, len(starts), bw):
        idx = starts[b:b + bw]
        x = torch.stack([Zt[s:s + L].T for s in idx]).reshape(-1, L).to(dev)  # (bw*207, 336)
        h = m.model(x).last_hidden_state[:, -1, :]
        H[b:b + len(idx)] = h.reshape(len(idx), 207, 768).half().cpu().numpy()
        if b % (bw * 25) == 0: print(b, len(starts), f'{time.time() - t0:.1f}s', flush=True)
H.flush(); print('done', H.shape, f'{time.time() - t0:.1f}s')
