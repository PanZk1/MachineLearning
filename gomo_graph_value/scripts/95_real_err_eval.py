"""Deployment with a realistic error graph: DCRNN checkpoints trained by 82 on the TRUE graph (gomo, DT=15; GRAPH true and
true_nid, seeds 0-2) are frozen and evaluated on the test period with every 93 error graph (W_err_*.npy) and the
clean/identity references. Data pipeline = 82 (shared stdata.load; same normalisation).
Question: are matcher-style errors more or less harmful than size-matched random edits (randmatch_*)?
Usage: 95_real_err_eval.py -> results/95_real_err_eval.json   (GPU)"""
import sys, os, glob, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dcrnn import DCRNN, supports_from_adj
from stdata import P, load
dev = 'cuda'; D = load('gomo', 15); S, V, T, N, data, TR, ite = D.S, D.V, D.T, D.N, D.data, D.TR, D.ite  # same protocol as 82
x_tr = V[:TR][V[:TR] > 0]; mean, std = float(x_tr.mean()), float(x_tr.std())
X = torch.tensor(data, device=dev); Xn = X.clone(); Xn[..., 0] = torch.where(X[..., 0] > 0, (X[..., 0] - mean) / std, 0.0)
off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev)
Wt = D.W
graphs = {'true': Wt, 'identity': np.zeros_like(Wt)}
for f in sorted(glob.glob(f'{S}/W_err_*.npy')): graphs[os.path.basename(f)[6:-4]] = (np.load(f) > 0).astype(np.float32)


def ev(model, W):
    sups = [s.to(dev) for s in supports_from_adj(W)]; Pr, Y = [], []
    with torch.no_grad():
        for b in range(0, len(ite), 256):
            ix = torch.as_tensor(ite[b:b + 256], device=dev)
            Pr.append(model(Xn[ix[:, None] + off_x], sups) * std + mean); Y.append(X[ix[:, None] + off_y][..., :1])
    Pr, Y = torch.cat(Pr), torch.cat(Y); return (Pr - Y)[Y != 0].abs().mean().item()


out = {}
for gtrain, emb in [('true', 0), ('true_nid', 16)]:
    for seed in range(3):
        run = f'gomo__dt15__{gtrain}__s{seed}'; ref = json.load(open(f'{P}/results/resolution_v2/{run}.json'))
        model = DCRNN(in_dim=2, n_nodes=N, emb_dim=emb).to(dev); model.load_state_dict(torch.load(f'{P}/results/resolution_v2/{run}.pt')); model.eval()
        res = {g: ev(model, W) for g, W in graphs.items()}
        assert abs(res['true'] - ref['test']['MAE_all']) < 0.05, (run, res['true'], ref['test']['MAE_all'])  # pipeline matches 82
        out[run] = res; print(run, {k: round(v, 2) for k, v in res.items()}, flush=True)
json.dump(out, open(os.environ.get('OUTFILE', f'{P}/results/95_real_err_eval.json'), 'w'), indent=1)
