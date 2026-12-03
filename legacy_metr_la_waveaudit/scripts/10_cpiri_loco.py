"""Innovation A: leave-one-channel-out (LOCO) counterfactual influence from CPiRi.
CPiRi accepts arbitrary channel sets, so we can *remove* sensor j (key_padding_mask) and measure
how much sensor i's spatial representation changes: I_ij = ||z_i - z_i^{(-j)}|| / ||z_i - h_i||.
This is interventional (answers 'attention is not explanation'), not a correlation of weights.
Usage: 10_cpiri_loco.py HID_TAG SEED NWIN"""
import sys, numpy as np, torch, torch.nn as nn
P = '/Users/pz/projects/MachineLearning/Project'
TAG, SEED, NWIN = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); dev = 'mps'
spatial = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=768, nhead=12, dim_feedforward=3072, batch_first=True,
          norm_first=True, activation='gelu', dropout=0.3), num_layers=4, enable_nested_tensor=False, norm=nn.LayerNorm(768)).to(dev)
spatial.load_state_dict(torch.load(f'{P}/results/cpiri_spatial_{TAG}_s{SEED}.pt')); spatial.eval()
H = np.load(f'{P}/data/hid_{TAG}.npy', mmap_mode='r'); st = np.load(f'{P}/data/hid_{TAG}_starts.npy')
T = 34272; TR = int(T * .7); use = np.where(st + 336 <= TR)[0]
use = use[np.linspace(0, len(use) - 1, NWIN).astype(int)]
N = 207; mask = torch.eye(N, dtype=torch.bool, device=dev)  # row j: remove channel j
out = np.zeros((NWIN, N, N), np.float16)
with torch.no_grad():
    for k, w in enumerate(use):
        h = torch.tensor(np.asarray(H[w])).float().to(dev)[None]  # (1,N,768)
        z = spatial(h)[0]
        zs = []
        for b in range(0, N, 69):
            hb = h.expand(len(range(b, min(b + 69, N))), -1, -1)
            zs.append(spatial(hb, src_key_padding_mask=mask[b:b + 69]))
        zm = torch.cat(zs)  # (j, i, d): representation of i when j removed
        delta = (zm - z[None]).norm(dim=-1)  # (j,i)
        scale = (z - h[0]).norm(dim=-1).clamp_min(1e-6)  # how much spatial module moved i at all
        out[k] = (delta / scale[None]).T.cpu().numpy()  # (i,j): influence of j on i
        if k % 20 == 0: print(k, NWIN, flush=True)
np.save(f'{P}/data/loco_{TAG}_s{SEED}.npy', out); print('saved', out.shape)
