"""Deployment-time graph drift: load a DCRNN trained on the CLEAN true graph, freeze it, and evaluate on the test
period with corrupted graphs (supports recomputed for every graph). Sweeps corruption type x rate x seed.
Usage: 41_frozen_eval.py SLICE_TAG MODEL_SEED [RUN_TAG]  ->  results/frozen_SLICE_sSEED.json"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dcrnn import DCRNN, supports_from_adj
from gomo_corrupt import load_slice, corrupt
from gomo_calendar import build_inputs, slice_meta
P = '/home/pzhou27/project/ML_task'; TAG, seed = sys.argv[1], int(sys.argv[2]); dev = 'cuda'
RUN = sys.argv[3] if len(sys.argv) > 3 else f'{TAG}__true__s{seed}'
ref = json.load(open(f'{P}/results/dcrnn/{RUN}.json')); mean, std = ref['mean'], ref['std']
V = np.load(f'{P}/data/gomo/slice_{TAG}/flow.npy'); T, N = V.shape; SPD = 96
data = build_inputs(V, slice_meta(f'{P}/data/gomo/slice_{TAG}'), ref.get('feat', 'tod'))
TR, VA = int(T * .7), int(T * .8); idx = np.arange(11, T - 12); ite = idx[idx - 11 >= VA]
X = torch.tensor(data, device=dev); Xn = X.clone(); Xn[..., 0] = torch.where(X[..., 0] > 0, (X[..., 0] - mean) / std, 0.0)
model = DCRNN(in_dim=data.shape[-1]).to(dev); model.load_state_dict(torch.load(f'{P}/results/dcrnn/{RUN}.pt')); model.eval()
off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev); g = load_slice(TAG)


def ev(W):
    sups = [s.to(dev) for s in supports_from_adj(W)]; Pr, Y = [], []
    with torch.no_grad():
        for b in range(0, len(ite), 256):
            ix = torch.as_tensor(ite[b:b + 256], device=dev)
            Pr.append(model(Xn[ix[:, None] + off_x], sups) * std + mean); Y.append(X[ix[:, None] + off_y][..., :1])
    Pr, Y = torch.cat(Pr), torch.cat(Y); res = {}
    for h, nm in [(0, '15'), (1, '30'), (3, '60'), (11, '180')]:
        m = Y[:, h] != 0; res[f'MAE@{nm}'] = (Pr[:, h] - Y[:, h])[m].abs().mean().item()
    res['MAE_all'] = (Pr - Y)[Y != 0].abs().mean().item(); return res


out = {'true': ev(corrupt(g, 'true')[0]), 'identity': ev(corrupt(g, 'identity')[0]), 'routes': ev(corrupt(g, 'routes')[0])}
print('true', out['true']); print('identity', out['identity']); print('routes', out['routes'])
for mode in ['del', 'adddist', 'addrand', 'rev']:
    for p in [0.05, 0.1, 0.2, 0.3, 0.5]:
        rs = [ev(corrupt(g, f'{mode}:{p}:{s}')[0]) for s in range(3)]
        out[f'{mode}:{p}'] = {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))] for k in rs[0]}
        print(f'{mode}:{p}', {k: f'{v[0]:.3f}±{v[1]:.3f}' for k, v in out[f"{mode}:{p}"].items()}, flush=True)
json.dump(out, open(f'{P}/results/frozen_{RUN}.json' if len(sys.argv) > 3 else f'{P}/results/frozen_{TAG}_s{seed}.json', 'w'), indent=1)
