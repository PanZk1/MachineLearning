"""C3 against dedicated inductive-kriging SOTA: IGNNK (Wu et al., AAAI 2021) and INCREASE (Zheng et al., WWW 2023).
Task = 79 / 78: current-state estimation of NEVER-observed sensors. Held-out split h uses the SAME rng as 79
(default_rng(777 + h), 20 % of sensors) so learned models and the non-learned baselines of 79 are paired.
Time split (as 82): GO-MO train [0, .7) val [.7, .8) test [.8, 1);  PEMS train [0, .6) val [.6, .8) test [.8, 1).
Held-out sensors are invisible in train AND val (fully inductive); validation = pseudo-unknown seen sensors in the val period.

REL (which spatial relation the model is given):
  road    road-network relation. IGNNK: directed random-walk supports of the binary road graph (both directions).
          INCREASE: Gaussian kernel of the shortest-path ROAD distance (Dijkstra over edge lengths), fw = A, bw = A^T,
          exactly the relation of the official METR-LA code (distance.csv = road distances).
  euclid  straight-line relation (GO-MO only; PEMS has no coordinates). IGNNK: Gaussian-kernel adjacency of Euclidean
          distance (the official IGNNK METR-LA construction, kernel width = std of distances, thresholded at 0.1).
          INCREASE: Gaussian kernel of Euclidean distance (symmetric -> fw = bw).
IGNNK (official basic_structure.py D_GCN / IGNNK, official METR-LA training): h=24, z=100, K=1, per step sample
  n_o+n_m nodes (150 or 3/4 of the seen nodes), mask n_m = 1/3 of them, reconstruct the whole sampled subgraph window,
  MSE on observed truth, Adam 1e-3, batch 4, scale by the train 99th percentile (official: fixed 80 mph).
  Test: whole graph, unknown sensors zeroed, non-overlapping 24-step windows (+ one end-aligned window).
INCREASE (official TF1 model.py ported 1:1 to PyTorch): h=6, K=15 neighbours per relation among SEEN sensors, d=64,
  time-of-day one-hot (T slots/day), GRU with the two exp-gates, masked MSE, Adam 1e-3, patience 10.
  Deviation from the official script: the official train.py early-stops on the TEST nodes/period (leak); here early
  stopping uses the validation period on seen targets only.
Metrics on held-out sensors over the test period: raw MAE, shape MAE (per-sensor affine fit), Pearson r (same as 79).
Usage: 86_kriging.py DATASET MODEL REL SPLIT SEED -> results/kriging/DATASET__MODEL__REL__hSPLIT__sSEED.json"""
import sys, os, json, time, math, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.sparse.csgraph import dijkstra
P = '/home/pzhou27/project/ML_task'; sys.path.insert(0, f'{P}/ext/IGNNK')
from basic_structure import IGNNK
DS, MODEL, REL, H, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
env = lambda k, d: type(d)(os.environ.get(k, d))
RUN = f'{DS}__{MODEL}__{REL}__h{H}__s{seed}'; OUT = f'{P}/results/kriging'; os.makedirs(OUT, exist_ok=True)
torch.manual_seed(seed); np.random.seed(seed); dev = 'cuda'; t0 = time.time()

# ---------------- data ----------------
if DS.startswith('PEMS'):
    V = np.load(f'{P}/data/pems_raw/astgcn/data/{DS}/pems{DS[-2:]}.npz')['data'][..., 0].astype(np.float32); N = V.shape[1]
    E = pd.read_csv(f'{P}/data/pems_raw/astgcn/data/{DS}/distance.csv'); A = np.zeros((N, N), bool); A[E['from'].values, E['to'].values] = True
    L = np.full((N, N), np.inf); L[E['from'].values, E['to'].values] = E['cost'].values; xy = None; DT, SPL = 5, (.6, .8)
else:
    S = f'{P}/data/gomo/slice_' + (DS[5:] if DS.startswith('gomo_') else 'h1_c500_dense'); V = np.load(f'{S}/flow.npy').astype(np.float32); g = np.load(f'{S}/graph.npz')
    A = g['A'].astype(bool); L = np.where(A, g['D'], np.inf); xy = g['xy']; N = V.shape[1]; DT, SPL = 15, (.7, .8)
assert not (REL == 'euclid' and xy is None), 'PEMS has no coordinates'
T = len(V); TR, VA = int(T * SPL[0]), int(T * SPL[1]); SPD = 1440 // DT; tod = np.arange(T) % SPD
hm = np.zeros(N, bool); hm[np.random.default_rng(777 + H).permutation(N)[:int(round(.2 * N))]] = True   # == 79
new, seen = np.nonzero(hm)[0], np.nonzero(~hm)[0]
Dr = dijkstra(np.where(np.isfinite(L), L, 0), directed=True)               # shortest-path road distance (inf = unreachable)
Eu = None if xy is None else np.linalg.norm(xy[:, None] - xy[None], axis=-1)


def gauss(Dm):  # official INCREASE / IGNNK kernel: exp(-d^2 / std^2), std over finite distances among SEEN sensors
    d = Dm[np.ix_(seen, seen)]; sd = np.std(d[np.isfinite(d) & (d > 0)]); return np.exp(-np.square(Dm / sd))


def mets(Pd, Y):  # == 79
    ec = nc = 0; r = []
    for j in range(Y.shape[1]):
        m = Y[:, j] > 0; p, y = Pd[m, j], Y[m, j]
        if len(y) < 10: continue
        Xa = np.stack([p, np.ones_like(p)], 1); cf = np.linalg.lstsq(Xa, y, rcond=None)[0]; ec += np.abs(Xa @ cf - y).sum(); nc += len(y)
        r.append(np.corrcoef(p, y)[0, 1] if p.std() > 1e-9 else np.nan)
    m = Y > 0
    return dict(raw=float(np.abs(Pd - Y)[m].mean()), shape=float(ec / nc), corr=float(np.nanmean(r)))


def rw(M):  # IGNNK utils.calculate_random_walk_matrix: D^-1 M
    d = M.sum(1); return np.where(d[:, None] > 0, M / np.maximum(d[:, None], 1e-12), 0.0)


# ---------------- IGNNK ----------------
if MODEL == 'ignnk':
    if REL == 'road': Adj = A.astype(np.float64)
    else: Adj = gauss(Eu); Adj[Adj < 0.1] = 0; np.fill_diagonal(Adj, 0)  # official METR-LA: kernel, threshold
    h, z, K, BS, LR, EP = 24, 100, 1, 4, 1e-3, env('EPOCHS', 200)
    E_max = float(np.quantile(V[:TR][:, seen][V[:TR][:, seen] > 0], .99))
    n_on = min(150, int(.75 * len(seen))); n_m = n_on // 3
    model = IGNNK(h, z, K).to(dev); opt = torch.optim.Adam(model.parameters(), lr=LR)
    sup = lambda M: (torch.tensor(rw(M).T, dtype=torch.float32, device=dev), torch.tensor(rw(M.T).T, dtype=torch.float32, device=dev))

    def krige(Vp, unknown):  # Vp (t, N) period; unknown nodes zeroed; returns (t, N) estimate
        Aq, Ah = sup(Adj); X = Vp.copy(); X[:, unknown] = 0; t = len(X); starts = list(range(0, t - h + 1, h))
        if starts[-1] + h < t: starts.append(t - h)
        out = np.zeros_like(X); model.eval()
        with torch.no_grad():
            for b in range(0, len(starts), 64):
                st = starts[b:b + 64]; xb = torch.tensor(np.stack([X[s:s + h] for s in st]) / E_max, device=dev)
                pr = model(xb, Aq, Ah).cpu().numpy() * E_max
                for s, p in zip(st, pr): out[s:s + h] = p
        return out
    rng = np.random.default_rng(seed); vrng = np.random.default_rng(999)
    vunk = vrng.choice(seen, max(1, len(seen) // 5), replace=False)  # pseudo-unknown seen sensors for validation
    best, bad, PAT = 1e18, 0, env('PATIENCE', 20)
    for ep in range(EP):
        model.train(); ls = []
        for it in range(TR // (h * BS)):
            tr = rng.integers(0, TR - h, BS); know = rng.choice(seen, n_on, replace=False); Ad = Adj[np.ix_(know, know)]
            Aq, Ah = sup(Ad); xs, ys = [], []
            for j in range(BS):
                x = V[tr[j]:tr[j] + h][:, know]; mk = np.ones(n_on, np.float32); mk[rng.choice(n_on, n_m, replace=False)] = 0
                xs.append(x * mk[None] / E_max); ys.append(x / E_max)
            xb = torch.tensor(np.stack(xs), device=dev); yb = torch.tensor(np.stack(ys), device=dev)
            out = model(xb, Aq, Ah); m = (yb > 0).float(); loss = ((out - yb) ** 2 * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step(); ls.append(loss.item())
        pv = krige(V[TR:VA], np.r_[new, vunk]); yv = V[TR:VA][:, vunk]; va = float(np.abs(pv[:, vunk] - yv)[yv > 0].mean())
        print(f'ep {ep} train {np.mean(ls):.5f} val MAE(pseudo-unknown) {va:.3f} ({time.time() - t0:.0f}s)', flush=True)
        if va < best: best, bad = va, 0; torch.save(model.state_dict(), f'{OUT}/{RUN}.pt')
        else:
            bad += 1
            if bad >= PAT: break
    model.load_state_dict(torch.load(f'{OUT}/{RUN}.pt'))
    Pd = krige(V[VA:], new)[:, new]

# ---------------- INCREASE ----------------
else:
    h, KN, d, LR, PAT = 6, 15, 64, 1e-3, env('PATIENCE', 10)
    Agp = gauss(Dr) if REL == 'road' else gauss(Eu)

    def relation(Am):  # official utils.heterogeneous_relations: top-K SEEN neighbours (no self), normalised weights
        R = np.full_like(Am, -1.0); R[:, seen] = Am[:, seen]; np.fill_diagonal(R, -1)
        nb = np.argsort(-R, 1)[:, :KN]; w = -np.sort(-R, 1)[:, :KN]; w[w < 0] = 0
        return w / (1e-10 + w.sum(1, keepdims=True)), nb
    gfw, nfw = relation(Agp); gbw, nbw = relation(Agp.T)
    trn = seen.copy(); mean, std = float(V[:TR][:, trn].mean()), float(V[:TR][:, trn].std())   # official: np.mean(train_y)

    def Fc(units, acts, din):
        layers, di = [], din
        for u, a in zip(units, acts): layers += [nn.Linear(di, u)] + ([{'relu': nn.ReLU(), 'tanh': nn.Tanh()}[a]] if a else []); di = u
        return nn.Sequential(*layers)

    class INCREASE(nn.Module):  # 1:1 port of METR-LA/INCREASE/model.py
        def __init__(s):
            super().__init__()
            s.in_fw, s.in_bw = Fc([d, d], ['relu', None], 1), Fc([d, d], ['relu', None], 1)
            s.y1_fw, s.y1_bw = Fc([d, d], ['relu', None], d), Fc([d, d], ['relu', None], d)
            s.x1_fw, s.x1_bw = Fc([d, d], ['relu', None], d), Fc([d, d], ['relu', None], d)
            s.x2_fw, s.x2_bw = Fc([d, d], ['relu', 'tanh'], d), Fc([d, d], ['relu', 'tanh'], d)
            s.y2_fw, s.y2_bw = Fc([d], [None], d), Fc([d], [None], d)
            s.y3_fw, s.y3_bw = Fc([d, d], ['relu', None], d), Fc([d, d], ['relu', None], d)
            s.te = Fc([d, d], ['relu', None], SPD); s.yc = Fc([d, d], ['relu', None], 2 * d); s.xc = Fc([d, d], ['relu', None], 2 * d)
            s.g1 = Fc([d, d], ['relu', 'relu'], d); s.g2 = nn.Linear(d, d); s.cell = nn.GRUCell(d + d, d)
            s.out = Fc([d, d, 1], ['relu', 'relu', None], d)

        def branch(s, x, w, fin, fy1, fx1, fx2, fy2, fy3):  # x (n, h, K, 1), w (n, 1, 1, K)
            x = fin((x - mean) / std); y = w @ x                     # (n, h, 1, d)
            y = fy1(y); x = fx1(x); x = (y - x).abs(); x = w @ x; x = fx2(x); y = fy2(y); return fy3(x + y), x

        def forward(s, xf, xb, wf, wb, te):  # te (n, h) slot index
            yf, xf = s.branch(xf, wf, s.in_fw, s.y1_fw, s.x1_fw, s.x2_fw, s.y2_fw, s.y3_fw)
            yb, xb = s.branch(xb, wb, s.in_bw, s.y1_bw, s.x1_bw, s.x2_bw, s.y2_bw, s.y3_bw)
            TE = s.te(F.one_hot(te, SPD).float())
            y = s.yc(torch.cat([yf, yb], -1).squeeze(2)); x = s.xc(torch.cat([xf, xb], -1).squeeze(2))
            y = torch.exp(-s.g1(x)) * y; y = torch.cat([y, TE], -1); st = y.new_zeros(len(y), d); pr = []
            for i in range(y.shape[1]):
                g2 = torch.exp(-F.relu(s.g2(st if i == 0 else x[:, i - 1]))); st = s.cell(y[:, i], g2 * st); pr.append(st)
            return s.out(torch.stack(pr, 1)) * std + mean            # (n, h, 1)

    model = INCREASE().to(dev); opt = torch.optim.Adam(model.parameters(), lr=LR)
    Vt = torch.tensor(V, device=dev)

    def inputs(nodes, t0_, nwin):  # windows t0_ + k*h, k < nwin, for target nodes -> tensors
        tt = t0_ + np.arange(nwin)[:, None] * h + np.arange(h)[None]                      # (nwin, h)
        ti = torch.as_tensor(tt, device=dev)
        def gx(nb): return Vt[ti][:, :, torch.as_tensor(nb[nodes], device=dev)].permute(2, 0, 1, 3)  # (n, nwin, h, K)
        return gx(nfw), gx(nbw), ti

    def predict(nodes, a, b):  # estimate for nodes over [a, b)
        nwin = (b - a) // h; xf, xb, ti = inputs(nodes, a, nwin); wf = torch.tensor(gfw[nodes], dtype=torch.float32, device=dev)[:, None, None]
        wb = torch.tensor(gbw[nodes], dtype=torch.float32, device=dev)[:, None, None]; out = []; model.eval()
        with torch.no_grad():
            for k in range(nwin):
                te = torch.as_tensor(tod[a + k * h: a + (k + 1) * h], device=dev)[None].expand(len(nodes), -1)
                out.append(model(xf[:, k, ..., None], xb[:, k, ..., None], wf, wb, te)[..., 0])
        P_ = torch.cat(out, 1).T.cpu().numpy(); full = np.zeros((b - a, len(nodes)), np.float32); full[:len(P_)] = P_
        if len(P_) < b - a:  # tail: end-aligned window
            full[len(P_):] = predict_tail(nodes, b - h, b)[len(P_) - (b - a - h):]
        return full

    def predict_tail(nodes, a, b):
        xf, xb, ti = inputs(nodes, a, 1); wf = torch.tensor(gfw[nodes], dtype=torch.float32, device=dev)[:, None, None]
        wb = torch.tensor(gbw[nodes], dtype=torch.float32, device=dev)[:, None, None]
        te = torch.as_tensor(tod[a:b], device=dev)[None].expand(len(nodes), -1)
        with torch.no_grad(): return model(xf[:, 0, ..., None], xb[:, 0, ..., None], wf, wb, te)[..., 0].T.cpu().numpy()

    rng = np.random.default_rng(seed); best, bad = 1e18, 0; wf_tr = torch.tensor(gfw[trn], dtype=torch.float32, device=dev)[:, None, None]
    wb_tr = torch.tensor(gbw[trn], dtype=torch.float32, device=dev)[:, None, None]; Yt = Vt[:, torch.as_tensor(trn, device=dev)]
    for ep in range(env('EPOCHS', 1000)):
        model.train(); s0 = int(rng.integers(h)); nwin = (TR - s0) // h; xf, xb, ti = inputs(trn, s0, nwin); ls = []
        for k in rng.permutation(nwin):  # official: one batch = all train nodes x one h-window
            te = torch.as_tensor(tod[s0 + k * h: s0 + (k + 1) * h], device=dev)[None].expand(len(trn), -1)
            y = Yt[s0 + k * h: s0 + (k + 1) * h].T[..., None]; p = model(xf[:, k, ..., None], xb[:, k, ..., None], wf_tr, wb_tr, te)
            m = (y != 0).float(); m = m / m.mean().clamp_min(1e-8); loss = ((p - y) ** 2 * m).mean()
            opt.zero_grad(); loss.backward(); opt.step(); ls.append(loss.item())
        pv = predict(trn, TR, VA); yv = V[TR:VA][:, trn]; va = float(np.abs(pv - yv)[yv > 0].mean())
        print(f'ep {ep} train {np.mean(ls):.2f} val MAE(seen targets, val period) {va:.3f} ({time.time() - t0:.0f}s)', flush=True)
        if va < best: best, bad = va, 0; torch.save(model.state_dict(), f'{OUT}/{RUN}.pt')
        else:
            bad += 1
            if bad >= PAT: break
    model.load_state_dict(torch.load(f'{OUT}/{RUN}.pt'))
    Pd = predict(new, VA, T)

res = mets(Pd, V[VA:][:, new])
json.dump(dict(run=RUN, ds=DS, model=MODEL, rel=REL, split=H, seed=seed, n_new=len(new), best_val=best, epochs=ep + 1,
               test=res, sec=time.time() - t0), open(f'{OUT}/{RUN}.json', 'w'), indent=1)
print('TEST', json.dumps(res), flush=True)
