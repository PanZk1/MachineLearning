"""Step 6: train DCRNN on a given graph (reference by default). Usage: 05_train_dcrnn.py SEED EPOCHS [adj.npy] [tag]"""
import sys, time, json, numpy as np, torch
sys.path.insert(0, 'scripts'); from dcrnn import *
seed = int(sys.argv[1]); EPOCHS = int(sys.argv[2])
adj = sys.argv[3] if len(sys.argv) > 3 else 'data/adj_ref.npy'; tag = sys.argv[4] if len(sys.argv) > 4 else f'ref_s{seed}'
torch.manual_seed(seed); np.random.seed(seed); dev = 'mps'
V = np.load('data/speed.npy'); T = len(V)
data, itr, iva, ite = make_dataset(V, T)
mean, std = data[itr][:, :, 0].mean(), data[itr][:, :, 0].std()   # DCRNN StandardScaler on x_train speed
X = torch.tensor(data); Xn = X.clone(); Xn[..., 0] = (X[..., 0] - mean) / std
Xn, X = Xn.to(dev), X.to(dev)
sups = [s.to(dev) for s in supports_from_adj(np.load(adj))]
model = DCRNN().to(dev)
opt = torch.optim.Adam(model.parameters(), lr=0.01, eps=1e-3)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(EPOCHS * .5), int(EPOCHS * .75), int(EPOCHS * .9)], 0.1)  # official [20,30,40,50] of 100, compressed
BS = 64; off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev)


def batch(ix):
    ix = torch.as_tensor(ix, device=dev)
    return Xn[ix[:, None] + off_x], X[ix[:, None] + off_y][..., :1]


def evaluate(ix, sups_):
    model.eval(); P, Y = [], []
    with torch.no_grad():
        for b in range(0, len(ix), 256):
            x, y = batch(ix[b:b + 256]); P.append(model(x, sups_) * std + mean); Y.append(y)
    P, Y = torch.cat(P), torch.cat(Y); res = {}
    for h in [2, 5, 11]:
        m = Y[:, h] != 0; e = (P[:, h] - Y[:, h])[m]
        res[f'MAE@{(h+1)*5}'] = e.abs().mean().item(); res[f'RMSE@{(h+1)*5}'] = e.pow(2).mean().sqrt().item()
    m = Y != 0; res['MAE_all'] = (P - Y)[m].abs().mean().item()
    return res


seen = 0; best = 1e9; t0 = time.time()
for ep in range(EPOCHS):
    model.train(); perm = np.random.permutation(itr); losses = []
    for b in range(0, len(perm) - BS + 1, BS):
        x, y = batch(perm[b:b + BS]); yn = (y - mean) / std
        p = model(x, sups, yn, seen) * std + mean; loss = masked_mae(p, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step(); seen += 1
        losses.append(loss.item())
    sched.step(); va = evaluate(iva, sups)
    print(f'ep {ep} train {np.mean(losses):.3f} val {va["MAE_all"]:.3f} {time.time()-t0:.0f}s', flush=True)
    if va['MAE_all'] < best: best = va['MAE_all']; torch.save(model.state_dict(), f'results/dcrnn_{tag}.pt')
model.load_state_dict(torch.load(f'results/dcrnn_{tag}.pt')); te = evaluate(ite, sups)
print('TEST', json.dumps(te)); json.dump(te, open(f'results/dcrnn_{tag}_test.json', 'w'))
