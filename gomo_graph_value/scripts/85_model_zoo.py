"""Model coverage for claim C1: is the road graph's gain substitutable by node identity in OTHER architectures?
Same data / aggregation / split / normalisation / windows / masked MAE as 82_resolution.py (DCRNN), different models:

  GWNet (Wu et al., IJCAI 2019; official architecture: 4 blocks x 2 layers, dilated gated TCN, residual 32, dilation 32,
         skip 256, end 512, dropout 0.3, diffusion order 2, Adam lr 1e-3 wd 1e-4, grad clip 5)
     none      no graph conv (official gcn_bool path off -> residual 1x1 conv), no node id
     nid       + learnable node-id embedding (EMB dims) concatenated to the input channels at every step
     true      road graph supports [P_f, P_b] (forward / backward random walk), no adaptive adjacency
     true_nid  road graph + node-id embedding
     adp       ONLY the learned adaptive adjacency softmax(relu(E1 E2))  (a node-embedding-derived 'learned graph')
     true_adp  road graph + adaptive adjacency  (= official GWNet default)
  STID (Shao et al., CIKM 2022; official modules from ext/CPiRi/baselines/STID: embed 32, 3 residual MLP layers, time-of-day
        and day-of-week embeddings, Adam lr 2e-3 wd 1e-4, MultiStepLR [1,50,80] x0.5)
     none      STID without spatial (node) embedding
     nid       official STID (node embedding = the identity in 'Spatial-Temporal IDentity')
     true      no node embedding; after every encoder MLP layer a residual road-graph message pass
               h <- h + W [S_f h ; S_b h]   (same supports as DCRNN / GWNet)
     true_nid  official STID + the same road-graph message passing
Input: 12 steps of [value (z-scored, 0 = missing), time-of-day]; output 12 steps; masked MAE on the original scale.
Early stopping on validation MAE, patience 15, max EPOCHS. Usage: 85_model_zoo.py DATASET DT MODEL GRAPH SEED
-> results/zoo/DATASET__dtDT__MODEL__GRAPH__sSEED.json
RESID=1: residual learning exactly as 82_resolution.py: the model sees and predicts r = y - calendar profile (stdata.py,
train period only); the profile is added back before the loss, so loss / metrics stay on the raw scale. Tag '_resid'.
Every run also reports the 82 regime strata (MAE_normal/abnormal/peak/offpeak) at the forecast origin."""
import sys, os, time, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dcrnn import supports_from_adj, masked_mae
from stdata import P, load, calendar_profile
sys.path.insert(0, f'{P}/ext/CPiRi')
from baselines.STID.arch.mlp import MultiLayerPerceptron
DS, DT, MODEL, GRAPH, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
VALID = {'gwnet': ('none', 'nid', 'true', 'true_nid', 'adp', 'true_adp'), 'stid': ('none', 'nid', 'true', 'true_nid')}
assert GRAPH in VALID[MODEL], (MODEL, GRAPH)
env = lambda k, d: type(d)(os.environ.get(k, d))
EPOCHS, PATIENCE, BS, EMB, RESID = env('EPOCHS', 100), env('PATIENCE', 15), env('BS', 64), env('EMB', 16), env('RESID', 0)
RUN = f'{DS}__dt{DT}__{MODEL}__{GRAPH}{"_resid" if RESID else ""}__s{seed}'; OUT = os.environ.get('OUTDIR', f'{P}/results/zoo'); os.makedirs(OUT, exist_ok=True)
torch.manual_seed(seed); np.random.seed(seed); dev = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

# ---------------- data: shared protocol (stdata.py), identical to 82_resolution.py ----------------
D = load(DS, DT); V, W, N, T, SPD, S, data = D.V, D.W, D.N, D.T, D.SPD, D.S, D.data
TR, VA, itr, iva, ite = D.TR, D.VA, D.itr, D.iva, D.ite
PROF, Rres, rsd, PEAK, dow = calendar_profile(DS, V, DT, TR, S); OBS = V > 0  # dow also feeds STID's day-of-week embedding
x_tr = (Rres if RESID else V)[:TR][OBS[:TR]]; mean, std = float(x_tr.mean()), float(x_tr.std()); tmean = float(V[VA:][V[VA:] > 0].mean())
X = torch.tensor(data, device=dev); Xn = X.clone(); PR = torch.tensor(PROF if RESID else np.zeros_like(PROF), device=dev)[..., None]
Xn[..., 0] = torch.where(X[..., 0] > 0, (X[..., 0] - PR[..., 0] - mean) / std, 0.0)
ZABN = torch.tensor(np.abs(Rres / rsd) > 2, device=dev); PK = torch.tensor(PEAK, device=dev)
TODI = torch.tensor(np.arange(T) % SPD, device=dev); DOWI = torch.tensor(dow.astype(np.int64), device=dev)
use_road = GRAPH.startswith('true'); use_nid = GRAPH.endswith('nid')
SUP = [s.to(dev) for s in supports_from_adj(W)] if use_road else []   # x' = S x  (node aggregates its neighbours)


# ---------------- models ----------------
class GCN(nn.Module):  # GWNet graph conv: [x, S x, S^2 x, ...] for every support, 1x1 conv
    def __init__(s, c_in, c_out, n_sup, order=2, dropout=.3):
        super().__init__(); s.order, s.dropout = order, dropout; s.mlp = nn.Conv2d((order * n_sup + 1) * c_in, c_out, 1)

    def forward(s, x, sups):  # x (B, C, N, L)
        out = [x]
        for A in sups:
            x1 = torch.einsum('wv,bcvl->bcwl', A, x); out.append(x1)
            for _ in range(2, s.order + 1): x1 = torch.einsum('wv,bcvl->bcwl', A, x1); out.append(x1)
        return F.dropout(s.mlp(torch.cat(out, 1)), s.dropout, s.training)


class GWNet(nn.Module):
    def __init__(s, n, in_dim, adp, n_road, out_dim=12, rc=32, dc=32, sc=256, ec=512, blocks=4, layers=2, ks=2, dropout=.3):
        super().__init__(); s.dropout, s.blocks, s.layers = dropout, blocks, layers
        s.adp = adp; n_sup = n_road + int(adp); s.gcn_bool = n_sup > 0
        if adp: s.nv1 = nn.Parameter(torch.randn(n, 10)); s.nv2 = nn.Parameter(torch.randn(10, n))
        s.start = nn.Conv2d(in_dim, rc, 1); s.filt, s.gate, s.res, s.skip, s.bn, s.gconv = [nn.ModuleList() for _ in range(6)]
        rf = 1
        for b in range(blocks):
            add, d = ks - 1, 1
            for l in range(layers):
                s.filt.append(nn.Conv2d(rc, dc, (1, ks), dilation=d)); s.gate.append(nn.Conv2d(rc, dc, (1, ks), dilation=d))
                s.res.append(nn.Conv2d(dc, rc, 1)); s.skip.append(nn.Conv2d(dc, sc, 1)); s.bn.append(nn.BatchNorm2d(rc))
                d *= 2; rf += add; add *= 2
                if s.gcn_bool: s.gconv.append(GCN(dc, rc, n_sup, dropout=dropout))
        s.rf = rf; s.end1 = nn.Conv2d(sc, ec, 1); s.end2 = nn.Conv2d(ec, out_dim, 1)

    def forward(s, x, road):  # x (B, C, N, L)
        if x.size(3) < s.rf: x = F.pad(x, (s.rf - x.size(3), 0, 0, 0))
        sups = list(road) + ([F.softmax(F.relu(s.nv1 @ s.nv2), 1)] if s.adp else [])
        x = s.start(x); skip = 0
        for i in range(s.blocks * s.layers):
            r = x; h = torch.tanh(s.filt[i](r)) * torch.sigmoid(s.gate[i](r))
            sk = s.skip[i](h); skip = sk + (skip[..., -sk.size(3):] if torch.is_tensor(skip) else 0)
            h = s.gconv[i](h, sups) if s.gcn_bool else s.res[i](h)
            x = s.bn[i](h + r[..., -h.size(3):])
        return s.end2(F.relu(s.end1(F.relu(skip))))  # (B, 12, N, 1)


class STIDG(nn.Module):  # official STID, optionally without node embedding and/or with road-graph message passing
    def __init__(s, n, node, n_road, L=12, H=12, emb=32, nd=32, td=32, dd=32, layers=3):
        super().__init__(); s.node, s.n_road = node, n_road
        if node: s.node_emb = nn.Parameter(torch.empty(n, nd)); nn.init.xavier_uniform_(s.node_emb)
        s.tid = nn.Parameter(torch.empty(SPD, td)); nn.init.xavier_uniform_(s.tid)
        s.diw = nn.Parameter(torch.empty(7, dd)); nn.init.xavier_uniform_(s.diw)
        s.ts = nn.Conv2d(2 * L, emb, 1); hd = emb + nd * int(node) + td + dd
        s.enc = nn.ModuleList([MultiLayerPerceptron(hd, hd) for _ in range(layers)])
        s.gmix = nn.ModuleList([nn.Conv2d(hd * n_road, hd, 1) for _ in range(layers)]) if n_road else None
        s.reg = nn.Conv2d(hd, H, 1)

    def forward(s, x, road, ti, di):  # x (B, L, N, 2); ti/di (B, N) indices of the last input step
        Bn, L, N, C = x.shape; h = [s.ts(x.transpose(1, 2).reshape(Bn, N, L * C).transpose(1, 2).unsqueeze(-1))]
        if s.node: h.append(s.node_emb.T[None, :, :, None].expand(Bn, -1, -1, -1))
        h += [s.tid[ti].transpose(1, 2).unsqueeze(-1), s.diw[di].transpose(1, 2).unsqueeze(-1)]
        h = torch.cat(h, 1)
        for l, mlp in enumerate(s.enc):
            h = mlp(h)
            if s.gmix is not None: h = h + s.gmix[l](torch.cat([torch.einsum('wv,bcvl->bcwl', A, h) for A in road], 1))
        return s.reg(h)  # (B, 12, N, 1)


if MODEL == 'gwnet':
    model = GWNet(N, 2 + (EMB if use_nid else 0), adp=GRAPH.endswith('adp'), n_road=len(SUP)).to(dev)
    nid = nn.Parameter(torch.randn(N, EMB, device=dev) * .1) if use_nid else None
    params = list(model.parameters()) + ([nid] if use_nid else [])
    opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4); sched = None
else:
    model = STIDG(N, node=use_nid, n_road=len(SUP)).to(dev); nid = None; params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=2e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.MultiStepLR(opt, [1, 50, 80], .5)
off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev)
H60 = 60 // DT - 1 if DT <= 60 else None


def fwd(ix):
    x = Xn[ix[:, None] + off_x]  # (B, 12, N, 2)
    if MODEL == 'gwnet':
        z = x.permute(0, 3, 2, 1)  # (B, 2, N, 12)
        if nid is not None: z = torch.cat([z, nid.T[None, :, :, None].expand(len(ix), -1, -1, 12)], 1)
        return model(z, SUP)
    return model(x, SUP, TODI[ix][:, None].expand(-1, N), DOWI[ix][:, None].expand(-1, N))


def batch(ix):  # ix, raw targets y, profile at target times py (0 unless RESID)
    ix = torch.as_tensor(ix, device=dev); return ix, X[ix[:, None] + off_y][..., :1], PR[ix[:, None] + off_y]


def evaluate(ix_all):
    model.eval(); Pr, Y = [], []
    with torch.no_grad():
        for b in range(0, len(ix_all), 256):
            ix, y, py = batch(ix_all[b:b + 256]); Pr.append(fwd(ix) * std + mean + py); Y.append(y)
    Pr, Y = torch.cat(Pr), torch.cat(Y); mae = lambda h: (Pr[:, h] - Y[:, h])[Y[:, h] != 0].abs().mean().item()
    r = {'MAE@1': mae(0), 'MAE_all': (Pr - Y)[Y != 0].abs().mean().item(), 'MAE_h': [mae(h) for h in range(12)]}
    t0 = torch.as_tensor(ix_all, device=dev); E_ = (Pr - Y).abs()[..., 0]; M_ = Y[..., 0] != 0  # (W, H, N)
    ab = ZABN[t0][:, None, :].expand_as(M_); pk = PK[t0][:, None, None].expand_as(M_)
    for nm, mm in [('normal', M_ & ~ab), ('abnormal', M_ & ab), ('peak', M_ & pk), ('offpeak', M_ & ~pk)]:
        r['MAE_' + nm] = (E_[mm].mean().item() if mm.any() else float('nan')); r['frac_' + nm] = (mm.sum() / M_.sum()).item()
    if H60 is not None: r['MAE@60'] = mae(H60)
    return r


print(f'{RUN}: N={N} T={T} windows {len(itr)}/{len(iva)}/{len(ite)} road_edges={int(W.sum()) if use_road else 0} '
      f'params={sum(p.numel() for p in params)}', flush=True)
best, bad, t0 = 1e9, 0, time.time()
for ep in range(EPOCHS):
    model.train(); perm = np.random.permutation(itr); ls = []
    for b in range(0, len(perm) - BS + 1, BS):
        ix, y, py = batch(perm[b:b + BS]); loss = masked_mae(fwd(ix) * std + mean + py, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5); opt.step(); ls.append(loss.item())
    if sched: sched.step()
    va = evaluate(iva)['MAE_all']; print(f'ep {ep} train {np.mean(ls):.3f} val {va:.3f} ({time.time() - t0:.0f}s)', flush=True)
    if va < best:
        best, bad = va, 0; torch.save({'model': model.state_dict(), 'nid': nid}, f'{OUT}/{RUN}.pt')
    else:
        bad += 1
        if bad >= PATIENCE: break
ck = torch.load(f'{OUT}/{RUN}.pt'); model.load_state_dict(ck['model'])
if nid is not None: nid.data.copy_(ck['nid'].data)
te = evaluate(ite); te.update({k + '_rel': te[k] / tmean for k in ['MAE@1', 'MAE_all', 'MAE@60'] if k in te})
json.dump({'run': RUN, 'ds': DS, 'dt': DT, 'model': MODEL, 'graph': GRAPH, 'resid': RESID, 'seed': seed, 'N': N, 'best_val': best, 'epochs': ep + 1,
           'test_mean': tmean, 'test': te, 'sec': time.time() - t0}, open(f'{OUT}/{RUN}.json', 'w'), indent=1)
print('TEST', json.dumps({k: v for k, v in te.items() if k != 'MAE_h'}), flush=True)
