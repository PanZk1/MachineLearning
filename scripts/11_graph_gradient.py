"""Innovation B: forecasting-loss gradient w.r.t. the (corrupted) adjacency, using a frozen DCRNN.
g_ij = dL_train/dA_ij on the training period. Missing-edge candidates: non-edges with most negative g
(adding them lowers loss). Spurious candidates: edges with most positive g. Supports built differentiably.
Usage: 11_graph_gradient.py CKPT_TAG MODE P SEED [NBATCH]"""
import sys, numpy as np, torch, pandas as pd
sys.path.insert(0, 'scripts'); from dcrnn import *; from common import *
tag, mode, p, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); NB = int(sys.argv[5]) if len(sys.argv) > 5 else 40
sampling = sys.argv[6] if len(sys.argv) > 6 else 'random'
dev = 'mps'; A, V, D, E = load()
data, itr, iva, ite = make_dataset(V, len(V)); mean, std = data[itr][:, :, 0].mean(), data[itr][:, :, 0].std()
X = torch.tensor(data); Xn = X.clone(); Xn[..., 0] = (X[..., 0] - mean) / std; Xn, X = Xn.to(dev), X.to(dev)
model = DCRNN().to(dev); model.load_state_dict(torch.load(f'results/dcrnn_{tag}.pt')); model.eval().requires_grad_(False)
Ac, lab, cand = corrupt(A, mode, p, seed, sampling, E)
Ap = torch.tensor(Ac, dtype=torch.float32, device=dev).requires_grad_(True)
def rw(M):
    d = M.sum(1); return M / d.clamp_min(1e-6)[:, None]
off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev)
rng = np.random.default_rng(0); G = torch.zeros(N, N, device=dev)
for b in range(NB):
    ix = torch.as_tensor(rng.choice(itr, 64, replace=False), device=dev)
    sups = [rw(Ap), rw(Ap.T)]
    pr = model(Xn[ix[:, None] + off_x], sups) * std + mean
    loss = masked_mae(pr, X[ix[:, None] + off_y][..., :1]); g, = torch.autograd.grad(loss, Ap); G += g
G = (G / NB).cpu().numpy()
score = -G  # higher = adding/strengthening helps = more likely a TRUE edge
np.save(f'results/graphgrad_{tag}_{mode}_{sampling}_{p}_{seed}.npy', score)
print(mode, sampling, p, seed, detect_metrics(score, lab, cand, mode))
