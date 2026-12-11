"""Train DCRNN on a GO-MO slice with a given graph spec (see gomo_corrupt.py), test on the chronological last 20%.
Usage: 40_train_dcrnn.py SLICE_TAG GRAPH_SPEC SEED [RUN_TAG]
Env: FEAT=tod|cal (see gomo_calendar.py) EPOCHS=100 PATIENCE=10 BS=64 LR=0.01 MAXB=0 (MAXB>0: time MAXB batches and exit) VAR=flow
Data: 15-min steps, input 12 steps (3 h), predict 12 steps (3 h); features [value, time-of-day]; 70/10/20 split
by time, windows never straddle split boundaries. Zeros = missing (masked in loss and metrics)."""
import sys, os, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dcrnn import DCRNN, supports_from_adj, masked_mae
from gomo_corrupt import load_slice, corrupt
from gomo_calendar import build_inputs, slice_meta
P = '/home/pzhou27/project/ML_task'
TAG, SPEC, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
RUN = sys.argv[4] if len(sys.argv) > 4 else f'{TAG}__{SPEC.replace(":", "_")}__s{seed}'
EPOCHS, PATIENCE = int(os.environ.get('EPOCHS', 100)), int(os.environ.get('PATIENCE', 10))
BS, LR, MAXB, VAR = int(os.environ.get('BS', 64)), float(os.environ.get('LR', 0.01)), int(os.environ.get('MAXB', 0)), os.environ.get('VAR', 'flow')
FEAT = os.environ.get('FEAT', 'tod')
torch.manual_seed(seed); np.random.seed(seed); dev = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
os.makedirs(f'{P}/results/dcrnn', exist_ok=True)

V = np.load(f'{P}/data/gomo/slice_{TAG}/{VAR}.npy'); T, N = V.shape; SPD = 96
data = build_inputs(V, slice_meta(f'{P}/data/gomo/slice_{TAG}'), FEAT)
TR, VA = int(T * .7), int(T * .8)
idx = np.arange(11, T - 12)  # window = [t-11 .. t] -> [t+1 .. t+12]
itr = idx[idx + 12 < TR]; iva = idx[(idx - 11 >= TR) & (idx + 12 < VA)]; ite = idx[idx - 11 >= VA]
x_tr = V[:TR][V[:TR] > 0]; mean, std = float(x_tr.mean()), float(x_tr.std())
X = torch.tensor(data, device=dev); Xn = X.clone(); Xn[..., 0] = torch.where(X[..., 0] > 0, (X[..., 0] - mean) / std, 0.0)

g = load_slice(TAG); W, _ = corrupt(g, SPEC)
sups = [s.to(dev) for s in supports_from_adj(W)]
model = DCRNN(in_dim=data.shape[-1]).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=LR, eps=1e-3)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [20, 30, 40, 50], 0.1)  # official DCRNN schedule
off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev)


def batch(ix):
    ix = torch.as_tensor(ix, device=dev)
    return Xn[ix[:, None] + off_x], X[ix[:, None] + off_y][..., :1]


def evaluate(ix, sups_):
    model.eval(); Pr, Y = [], []
    with torch.no_grad():
        for b in range(0, len(ix), 256):
            x, y = batch(ix[b:b + 256]); Pr.append(model(x, sups_) * std + mean); Y.append(y)
    Pr, Y = torch.cat(Pr), torch.cat(Y); res = {}
    for h, name in [(0, '15'), (1, '30'), (3, '60'), (11, '180')]:
        m = Y[:, h] != 0; e = (Pr[:, h] - Y[:, h])[m]
        res[f'MAE@{name}'] = e.abs().mean().item(); res[f'RMSE@{name}'] = e.pow(2).mean().sqrt().item()
    m = Y != 0; res['MAE_all'] = (Pr - Y)[m].abs().mean().item()
    return res


print(f'{RUN}: feat={FEAT} in_dim={data.shape[-1]} N={N} T={T} train/val/test windows {len(itr)}/{len(iva)}/{len(ite)} edges={(W > 0).sum()} '
      f'mean={mean:.1f} std={std:.1f} gpu={torch.cuda.get_device_name()}', flush=True)
seen, best, bad, t0, hist = 0, 1e9, 0, time.time(), []
for ep in range(EPOCHS):
    model.train(); perm = np.random.permutation(itr); losses = []; te0 = time.time()
    for b in range(0, len(perm) - BS + 1, BS):
        x, y = batch(perm[b:b + BS]); yn = torch.where(y > 0, (y - mean) / std, 0.0)
        p = model(x, sups, yn, seen) * std + mean; loss = masked_mae(p, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step(); seen += 1
        losses.append(loss.item())
        if MAXB and len(losses) == MAXB:
            torch.cuda.synchronize(); dt = (time.time() - te0) / MAXB
            print(f'TIMING N={N} BS={BS} {dt:.3f}s/batch -> {dt * len(itr) / BS / 60:.2f} min/epoch (train only), '
                  f'peak mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB', flush=True); sys.exit()
    sched.step(); va = evaluate(iva, sups); hist.append({'ep': ep, 'train': float(np.mean(losses)), **va})
    print(f'ep {ep} train {np.mean(losses):.3f} val {va["MAE_all"]:.3f} ({time.time() - te0:.0f}s/ep, {time.time() - t0:.0f}s)', flush=True)
    if va['MAE_all'] < best: best, bad = va['MAE_all'], 0; torch.save(model.state_dict(), f'{P}/results/dcrnn/{RUN}.pt')
    else:
        bad += 1
        if bad >= PATIENCE: print(f'early stop at ep {ep}', flush=True); break
model.load_state_dict(torch.load(f'{P}/results/dcrnn/{RUN}.pt')); te = evaluate(ite, sups)
out = {'run': RUN, 'slice': TAG, 'graph': SPEC, 'feat': FEAT, 'seed': seed, 'N': N, 'best_val': best, 'epochs': ep + 1,
       'train_sec': time.time() - t0, 'mean': mean, 'std': std, 'test': te, 'hist': hist}
json.dump(out, open(f'{P}/results/dcrnn/{RUN}.json', 'w'), indent=1)
print('TEST', json.dumps(te), flush=True)
