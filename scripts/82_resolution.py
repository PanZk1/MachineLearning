"""Does the value of the road graph decay with the sampling interval? (step 3 of the 'graph value' study)
Train DCRNN with the dataset's road graph (true) vs no graph (identity: shared per-node GRU) on the SAME data aggregated
to coarser intervals DT. Hypothesis: spatial information propagates within ~travel time between adjacent sensors; once
DT >> travel time, the neighbours' last value carries little beyond the node's own -> graph gain -> 0.
Datasets: PEMS04 / PEMS08 (5-min, 307 / 170 freeway detectors, ASTGCN distance.csv adjacency, 60/20/20 split),
          gomo (GO-MO slice h1_c500_dense, 15-min, true OSM graph, 70/10/20 split).
Aggregation: mean over non-missing (non-zero) base steps in each block; empty block = 0 = missing (masked).
Model input [value, time-of-day], 12 steps in, 12 steps out, masked MAE. Metrics: MAE@1 step, MAE@60 min wall clock
(if DT <= 60), MAE over all 12 steps, and each relative to the test mean value.
GRAPH: true | identity (no graph, no node id) | nid (no graph + learnable node-id embedding, EMB dims)
       | true_nid (road graph + node-id embedding) | err-NAME / err-NAME-nid (93 realistic error graph, GO-MO). nid/true_nid separate 'graph' from 'knowing which sensor this is'.
Usage: 82_resolution.py DATASET DT GRAPH SEED -> results/resolution/DATASET__dtDT__GRAPH__sSEED.json
RESID=1: residual learning. The model sees and predicts r = y - profile, profile = train-period mean per node x calendar
class (day of week; public holiday -> Sunday; school break / bridge weekday -> Saturday) x time of day (same as 97);
the profile is added back before the loss, so loss and metrics stay on the raw scale. Run tag gets '_resid'.
Every run also reports regime strata at the forecast origin (MAE_normal / MAE_abnormal: |r(t0)| <= / > 2 train sd of the
node's residual; MAE_peak / MAE_offpeak: weekday 07-10 h and 17-20 h), computed with the same calendar profile.
Env: EPOCHS=100 PATIENCE=15 BS=64 LR=0.01 EMB=16 RESID=0"""
import sys, os, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dcrnn import DCRNN, supports_from_adj, masked_mae
from stdata import P, load, calendar_profile
DS, DT, GRAPH, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
EPOCHS, PATIENCE = int(os.environ.get('EPOCHS', 100)), int(os.environ.get('PATIENCE', 15))
BS, LR = int(os.environ.get('BS', 64)), float(os.environ.get('LR', 0.01))
RESID = int(os.environ.get('RESID', 0))
RUN = f'{DS}__dt{DT}__{GRAPH}{"_resid" if RESID else ""}__s{seed}'; OUT = os.environ.get('OUTDIR', f'{P}/results/resolution_v2'); os.makedirs(OUT, exist_ok=True)
torch.manual_seed(seed); np.random.seed(seed); dev = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

D = load(DS, DT)  # stdata: loading, aggregation to DT, split, windows (shared with 84/85/95)
V, W, N, T, SPD, S, data = D.V, D.W, D.N, D.T, D.SPD, D.S, D.data
TR, VA, itr, iva, ite = D.TR, D.VA, D.itr, D.iva, D.ite
# err-NAME[-nid]: train on a realistic error graph from 93_real_errors.py (W_err_NAME.npy in the slice dir), GO-MO only
if GRAPH.startswith('err-'):
    assert not DS.startswith('PEMS'), GRAPH
    W = (np.load(f'{S}/W_err_{GRAPH[4:].removesuffix("-nid")}.npy') > 0).astype(np.float32)
else:
    assert GRAPH in ('true', 'identity', 'nid', 'true_nid'), GRAPH
if GRAPH in ('identity', 'nid'): W = np.zeros_like(W)
EMB = int(os.environ.get('EMB', 16)) if GRAPH.endswith('nid') else 0
# ---- calendar profile (train period only; used for RESID and for regime strata)
PROF, Rres, rsd, PEAK, _ = calendar_profile(DS, V, DT, TR, S); OBS = V > 0
x_tr = (Rres if RESID else V)[:TR][OBS[:TR]]; mean, std = float(x_tr.mean()), float(x_tr.std()); tmean = float(V[VA:][V[VA:] > 0].mean())
X = torch.tensor(data, device=dev); Xn = X.clone(); PR = torch.tensor(PROF if RESID else np.zeros_like(PROF), device=dev)[..., None]
Xn[..., 0] = torch.where(X[..., 0] > 0, (X[..., 0] - PR[..., 0] - mean) / std, 0.0)
ZABN = torch.tensor(np.abs(Rres / rsd) > 2, device=dev); PK = torch.tensor(PEAK, device=dev)
sups = [s.to(dev) for s in supports_from_adj(W)]
model = DCRNN(in_dim=2, n_nodes=N, emb_dim=EMB).to(dev); opt = torch.optim.Adam(model.parameters(), lr=LR, eps=1e-3)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [20, 30, 40, 50], 0.1)
off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev)
H60 = 60 // DT - 1 if DT <= 60 else None  # horizon index at 60 min wall clock
# scheduled sampling decays per BATCH (cl_decay=2000); coarser DT -> far fewer batches/epoch -> the model would stay in
# teacher forcing. Rescale the batch counter to the official METR-LA setting (23974 windows / 64 = 375 batches/epoch)
# so the teacher-forcing schedule is identical in EPOCHS for every dataset and DT.
BPE = max(len(itr) // BS, 1); SS_SCALE = 375.0 / BPE


def batch(ix):  # x normalised inputs, y raw targets, py profile at target times (0 unless RESID)
    ix = torch.as_tensor(ix, device=dev); return Xn[ix[:, None] + off_x], X[ix[:, None] + off_y][..., :1], PR[ix[:, None] + off_y]


def evaluate(ix):
    model.eval(); Pr, Y = [], []
    with torch.no_grad():
        for b in range(0, len(ix), 256):
            x, y, py = batch(ix[b:b + 256]); Pr.append(model(x, sups) * std + mean + py); Y.append(y)
    Pr, Y = torch.cat(Pr), torch.cat(Y); mae = lambda h: (Pr[:, h] - Y[:, h])[Y[:, h] != 0].abs().mean().item()
    r = {'MAE@1': mae(0), 'MAE_all': (Pr - Y)[Y != 0].abs().mean().item(), 'MAE_h': [mae(h) for h in range(12)]}
    t0 = torch.as_tensor(ix, device=dev); E_ = (Pr - Y).abs()[..., 0]; M_ = Y[..., 0] != 0  # (W, H, N)
    ab = ZABN[t0][:, None, :].expand_as(M_); pk = PK[t0][:, None, None].expand_as(M_)
    for nm, mm in [('normal', M_ & ~ab), ('abnormal', M_ & ab), ('peak', M_ & pk), ('offpeak', M_ & ~pk)]:
        r['MAE_' + nm] = (E_[mm].mean().item() if mm.any() else float('nan')); r['frac_' + nm] = (mm.sum() / M_.sum()).item()
    if H60 is not None: r['MAE@60'] = mae(H60)
    return r


print(f'{RUN}: N={N} T={T} DT={DT} windows {len(itr)}/{len(iva)}/{len(ite)} edges={int((W > 0).sum())} mean={mean:.1f} '
      f'batches/epoch={BPE} ss_scale={SS_SCALE:.2f}', flush=True)
seen, best, bad, t0 = 0, 1e9, 0, time.time()
for ep in range(EPOCHS):
    model.train(); perm = np.random.permutation(itr); ls = []
    for b in range(0, len(perm) - BS + 1, BS):
        x, y, py = batch(perm[b:b + BS]); yn = torch.where(y > 0, (y - py - mean) / std, 0.0)
        loss = masked_mae(model(x, sups, yn, seen * SS_SCALE) * std + mean + py, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step(); seen += 1; ls.append(loss.item())
    sched.step(); va = evaluate(iva)['MAE_all']
    print(f'ep {ep} train {np.mean(ls):.3f} val {va:.3f} ({time.time() - t0:.0f}s)', flush=True)
    if va < best: best, bad = va, 0; torch.save(model.state_dict(), f'{OUT}/{RUN}.pt')
    else:
        bad += 1
        if bad >= PATIENCE: break
model.load_state_dict(torch.load(f'{OUT}/{RUN}.pt')); te = evaluate(ite)
te.update({k + '_rel': te[k] / tmean for k in ['MAE@1', 'MAE_all', 'MAE@60'] if k in te})
json.dump({'run': RUN, 'ds': DS, 'dt': DT, 'graph': GRAPH, 'resid': RESID, 'emb': EMB, 'seed': seed, 'N': N, 'T': T, 'best_val': best, 'epochs': ep + 1, 'ss_scale': SS_SCALE,
           'test_mean': tmean, 'test': te, 'sec': time.time() - t0}, open(f'{OUT}/{RUN}.json', 'w'), indent=1)
print('TEST', json.dumps({k: v for k, v in te.items() if k != 'MAE_h'}), flush=True)
