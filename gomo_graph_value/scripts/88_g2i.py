"""G2I (Graph-to-Identity): the road graph as a source of IDENTITY for never-observed sensors.
Motivation (C1-C3): for observed sensors a learned node identity replaces most of the graph's forecasting value; for a
never-observed sensor no identity can be learned from data, so it must be INFERRED from where it sits on the map.

Task = 79 / 86: current-state estimation (virtual sensing) of NEVER-observed sensors. Held-out split h uses the SAME rng
as 79 / 86 (default_rng(777 + h), 20 % of sensors) -> paired comparison with nbr_graph / knn / IGNNK / INCREASE.
Time split: GO-MO train [0,.7) val [.7,.8) test [.8,1); PEMS train [0,.6) val [.6,.8) test [.8,1).
Held-out sensors: no data in train / val / test inputs, no level, no statistics; only static map attributes + position.

Model (window of L steps, all nodes at once; target = the window's own values of the unknown nodes):
  identity   E_i (learned, seen nodes only).  Identity inference f_i = MLP([e0_i, mean_{k~i} id_k]),
             e0_i = MLP(static_i), id_k = E_k for currently known neighbours, e0_k for unknown ones.
             Teacher pass: pseudo-new nodes use E (true identity); student pass: they use f. Test: held-out use f.
             Consistency loss |f - sg(E)|^2 on pseudo-new nodes distils what the map can say about identity.
  level      m_i = G * exp(nbr_loglvl_i + MLP([id_i, static_i, nbr_loglvl_i, knn_loglvl_i]))   (flow scale, veh/h)
  shape      r_i(t) = prior_i(t) + Delta_i(t);  prior = mean relative flow x_k/lvl_k of currently observed road
             neighbours (1 hop, else 2 hops, else network time-of-week profile)  [= nbr_graph of 79, level-free]
             Delta from a temporal MLP encoder + calendar + identity, then LAYERS residual diffusion layers
             h <- h + MLP(LN[h, S_f h, S_b h, S_f^2 h, S_b^2 h]) on the directed road graph.
  output     y_hat_i(t) = m_i * r_i(t).  Loss: MAE (veh/h, /G) teacher + student + LAMBDA * consistency.
Variants (VAR):
  full     geometry + road graph (prior, supports, identity aggregation over road neighbours)
  euclid   geometry only: the road graph replaced by a symmetric 4-NN Euclidean graph everywhere (GO-MO only)
  none     no spatial relation at all: prior = network time-of-week profile, no supports, no coordinates
  noid     no identity (no E / f / consistency); level from static + neighbour levels only
  nores    shape = Delta only (prior still an input channel, but not the residual base)
  nolevel  level fixed to the neighbours' mean level (no learned level head)
Validation / early stopping: pseudo-new SEEN sensors (fixed 20 % of seen, rng 999, as 86) in the validation period,
student pass, raw MAE. Test: non-overlapping L-windows over the test period (+ one end-aligned window).
Metrics on held-out sensors = 79 / 86: raw MAE, shape MAE (per-sensor least-squares affine fit), Pearson r.
Env: L=12 D=64 DID=32 LAYERS=2 BS=32 LR=1e-3 EPOCHS=60 PATIENCE=10 PMIN=0.1 PMAX=0.4 LAMBDA=1.0 MAXB=0
Usage: 88_g2i.py DATASET VAR SPLIT SEED -> results/g2i/DATASET__VAR__hSPLIT__sSEED.json (+ _pred.npz)"""
import sys, os, json, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = '/home/pzhou27/project/ML_task'
DS, VAR, H, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
env = lambda k, d: type(d)(os.environ.get(k, d))
L, D, DID, LAYERS, BS, LR = env('L', 12), env('D', 64), env('DID', 32), env('LAYERS', 2), env('BS', 32), env('LR', 1e-3)
EPOCHS, PATIENCE, PMIN, PMAX, LAMBDA, MAXB = env('EPOCHS', 60), env('PATIENCE', 10), env('PMIN', .1), env('PMAX', .4), env('LAMBDA', 1.0), env('MAXB', 0)
assert VAR in ('full', 'euclid', 'none', 'noid', 'nores', 'nolevel'), VAR
REL = {'euclid': 'euclid', 'none': 'none'}.get(VAR, 'road'); USE_ID = VAR != 'noid'; RES = VAR != 'nores'; LEVEL = VAR != 'nolevel'
RUN = f'{DS}__{VAR}__h{H}__s{seed}'; OUT = f'{P}/results/g2i'; os.makedirs(OUT, exist_ok=True)
torch.manual_seed(seed); np.random.seed(seed); dev = 'cuda'; t0 = time.time()
torch.backends.cuda.matmul.allow_tf32 = True

# ---------------- data (identical to 86) ----------------
if DS.startswith('PEMS'):
    V = np.load(f'{P}/data/pems_raw/astgcn/data/{DS}/pems{DS[-2:]}.npz')['data'][..., 0].astype(np.float32); N = V.shape[1]
    E_ = pd.read_csv(f'{P}/data/pems_raw/astgcn/data/{DS}/distance.csv'); A = np.zeros((N, N), bool); A[E_['from'].values, E_['to'].values] = True
    xy = None; DT, SPL = 5, (.6, .8); dow0 = {'PEMS04': 0, 'PEMS08': 4}[DS]
else:
    from gomo_calendar import slice_meta
    S = f'{P}/data/gomo/slice_' + (DS[5:] if DS.startswith('gomo_') else 'h1_c500_dense'); V = np.load(f'{S}/flow.npy').astype(np.float32)
    g = np.load(f'{S}/graph.npz', allow_pickle=True); A = g['A'].astype(bool); xy = g['xy'].astype(np.float64); N = V.shape[1]; DT, SPL = 15, (.7, .8)
    meta = slice_meta(S); dow0 = pd.Timestamp(f"{meta['year']}-{meta['m0']:02d}-01").day_of_week
assert not (REL == 'euclid' and xy is None), 'PEMS has no coordinates'
np.fill_diagonal(A, False)
T = len(V); TR, VA = int(T * SPL[0]), int(T * SPL[1]); SPD = 1440 // DT; SPW = 7 * SPD
tod = np.arange(T) % SPD; dow = ((np.arange(T) // SPD) + dow0) % 7; tow = (np.arange(T) + dow0 * SPD) % SPW
hm = np.zeros(N, bool); hm[np.random.default_rng(777 + H).permutation(N)[:int(round(.2 * N))]] = True   # == 79 / 86
new, seen = np.nonzero(hm)[0], np.nonzero(~hm)[0]
vunk = np.random.default_rng(999).choice(seen, max(1, len(seen) // 5), replace=False)                  # == 86 IGNNK

# ---------------- statistics: SEEN sensors, TRAIN period only ----------------
lvl = np.zeros(N, np.float32)
for i in seen:
    x = V[:TR, i]; lvl[i] = x[x > 0].mean() if (x > 0).any() else 0.0
seen_ok = (~hm) & (lvl > 0); G = float(lvl[seen_ok].mean())
Xr = np.where((V > 0) & seen_ok[None], V / np.maximum(lvl, 1e-6)[None], 0.0).astype(np.float32)  # relative flow, seen only
Ob = ((V > 0) & seen_ok[None])
prof = np.ones(SPW, np.float32)                                                                       # network relative profile
for s in range(SPW):
    m = (tow[:TR] == s)[:, None] & Ob[:TR]; prof[s] = Xr[:TR][m].mean() if m.any() else 1.0

# ---------------- spatial relations ----------------
Eu = None if xy is None else np.linalg.norm(xy[:, None] - xy[None], axis=-1)
def knn_mat(k):
    M = np.zeros((N, N), bool); d = Eu.copy(); np.fill_diagonal(d, np.inf); M[np.repeat(np.arange(N), k), np.argsort(d, 1)[:, :k].ravel()] = True; return M
if REL == 'road': Ad = A.copy()
elif REL == 'euclid': Ad = knn_mat(4); Ad = Ad | Ad.T
else: Ad = np.zeros((N, N), bool)
Au = Ad | Ad.T; A2 = ((Au.astype(np.int32) @ Au.astype(np.int32)) > 0) | Au; np.fill_diagonal(A2, False)
K4 = knn_mat(4) if (xy is not None and REL != 'none') else np.zeros((N, N), bool)                     # geometry prior channel


def mean_seen_level(M):  # static log level of the seen members of each row of M (fallback G) -- train data of SEEN nodes only
    w = M & seen_ok[None]; c = w.sum(1); s = (w * lvl[None]).sum(1)
    return np.log(np.where(c > 0, s / np.maximum(c, 1), G) / G).astype(np.float32)
nb_ll = mean_seen_level(Au); nb_ll2 = mean_seen_level(A2); nb_ll = np.where((Au & seen_ok[None]).any(1), nb_ll, nb_ll2)
kn_ll = mean_seen_level(K4) if K4.any() else np.zeros(N, np.float32)

# ---------------- static map attributes (no traffic data) ----------------
cols = []
if xy is not None:
    from gomo_common import HW_RANK
    Ssen = pd.read_csv(f'{P}/data/gomo/raw/traffic_sensors.csv').set_index('id').reindex(g['ids'])
    Mt = pd.read_csv(f'{P}/data/gomo/sensor_to_rng.csv').set_index('sensor_id').reindex(g['ids'])
    cols += [Ssen.lanes.values, Ssen.max_speed.values] + [(Ssen.element_type.values == e) * 1.0 for e in ('URB', 'M30')]
    cols += [Mt.highway.map(HW_RANK).values, Mt.oneway.astype(float).values, g['q']] + [(g['how'] == h_) * 1.0 for h_ in ('oneway', 'token', 'righthand')]
    if REL != 'none': cols += [xy[:, 0], xy[:, 1], (Eu < 500).sum(1) - 1.0]
if REL != 'none': cols += [Ad.sum(1) * 1.0, Ad.sum(0) * 1.0, Au.sum(1) * 1.0]
cols.append(np.ones(N))
St = np.stack([np.asarray(c, np.float64) for c in cols], 1)
St = np.where(np.isnan(St), np.nanmedian(St, 0)[None], St); St = (St - St.mean(0)) / np.where(St.std(0) > 1e-9, St.std(0), 1.0)
St[:, -1] = 1.0

# ---------------- tensors ----------------
tt = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
Vt, Xrt, Obt = tt(V), tt(Xr), tt(Ob, torch.bool); LV, PROF, TOW = tt(lvl), tt(prof), tt(tow, torch.long)
TOD, DOW = tt(tod, torch.long), tt(dow, torch.long)
def rown(M): M = M.astype(np.float32); d = M.sum(1, keepdims=True); return tt(np.where(d > 0, M / np.maximum(d, 1), 0))
Au_t, A2_t, K4_t = tt(Au), tt(A2), tt(K4); Sf, Sb, Aun = rown(Ad.T), rown(Ad), rown(Au)   # Sf: aggregate from upstream (in-nbrs)
STt, NBL, KNL = tt(St), tt(nb_ll), tt(kn_ll); HM, SEEN = tt(hm, torch.bool), tt(seen_ok, torch.bool)
off = torch.arange(L, device=dev)


def nbr_avg(x, o, M):  # x,o (B,L,N): mean of currently observed rows of M -> (B,L,N), count
    s = x @ M.T; c = o.float() @ M.T; return s / c.clamp_min(1), c > 0


def features(t0, U):
    """t0 (B,) window starts, U (B,N) unknown nodes -> features (B,N,L,C), prior (B,L,N), observed mask"""
    ix = t0[:, None] + off; o = Obt[ix] & ~U[:, None, :]; x = Xrt[ix] * o; raw = Vt[ix] * o
    pf = PROF[TOW[ix]][..., None].expand_as(x)
    a1, c1 = nbr_avg(x, o, Au_t); a2, c2 = nbr_avg(x, o, A2_t)
    prior = torch.where(c1, a1, torch.where(c2, a2, pf))
    rw = torch.where(c1, (raw @ Au_t.T) / ((LV[None, None] * o) @ Au_t.T).clamp_min(1e-6), prior)   # level-weighted variant
    kn, ck = nbr_avg(x, o, K4_t); kn = torch.where(ck, kn, pf)
    f = torch.stack([x, o.float(), prior, rw, kn, pf, c1.float(), c2.float()], -1)                  # (B,L,N,C)
    return f.permute(0, 2, 1, 3), prior, ix


class MLP(nn.Sequential):
    def __init__(s, i, h, o): super().__init__(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class G2I(nn.Module):
    def __init__(s):
        super().__init__(); C = 8; Fs = St.shape[1]
        s.tenc = MLP(L * C, D, D); s.tod, s.dow = nn.Embedding(SPD, D), nn.Embedding(7, D)
        if USE_ID:
            s.E = nn.Parameter(torch.randn(N, DID) * .1); s.e0 = MLP(Fs, D, DID); s.f = MLP(2 * DID, D, DID); s.idp = nn.Linear(DID, D)
        s.gnn = nn.ModuleList([nn.Sequential(nn.LayerNorm(5 * D), MLP(5 * D, 2 * D, D)) for _ in range(LAYERS)])
        s.out = MLP(D, D, L)
        s.lev = MLP((DID if USE_ID else 0) + Fs + 2, D, 1); nn.init.zeros_(s.lev[2].weight); nn.init.zeros_(s.lev[2].bias)

    def identity(s, U):  # U (B,N) unknown -> E (N,DID), f (B,N,DID)
        e0 = s.e0(STt); known = (~U) & SEEN[None]
        idk = torch.where(known[..., None], s.E[None], e0[None])
        return s.f(torch.cat([e0[None].expand_as(idk), Aun @ idk], -1))

    def forward(s, t0, U, teacher):
        feat, prior, ix = features(t0, U); B = len(t0)
        h = s.tenc(feat.reshape(B, N, -1)) + (s.tod(TOD[ix[:, -1]]) + s.dow(DOW[ix[:, -1]]))[:, None]
        fid = None
        if USE_ID:
            fid = s.identity(U); use_E = SEEN[None] & (~U if not teacher else torch.ones_like(U))
            idn = torch.where(use_E[..., None], s.E[None], fid); h = h + s.idp(idn)
        for layer in s.gnn:
            sf = Sf @ h; sb = Sb @ h; h = h + layer(torch.cat([h, sf, sb, Sf @ sf, Sb @ sb], -1))
        r = s.out(h).transpose(1, 2) + (prior if RES else 0)                                           # (B,L,N)
        if LEVEL:
            z = [STt[None].expand(B, -1, -1), NBL[None, :, None].expand(B, -1, 1), KNL[None, :, None].expand(B, -1, 1)]
            if USE_ID: z = [idn] + z
            ll = NBL[None] + s.lev(torch.cat(z, -1))[..., 0]
        else:
            ll = NBL[None].expand(B, -1)
        return G * torch.exp(ll)[:, None, :] * r, fid


model = G2I().to(dev); opt = torch.optim.Adam(model.parameters(), lr=LR)
SEENIDX = tt(seen[seen_ok[seen]], torch.long)


def pseudo(B):  # random pseudo-new SEEN nodes, rate ~ U[PMIN, PMAX] per window
    rate = torch.empty(B, 1, device=dev).uniform_(PMIN, PMAX)
    Pm = torch.zeros(B, N, dtype=torch.bool, device=dev); Pm[:, SEENIDX] = torch.rand(B, len(SEENIDX), device=dev) < rate
    return Pm


def mae_on(yh, y, M):  # M (B,N) nodes on which the loss counts; entries with y>0
    m = (y > 0) & M[:, None, :]; return (yh - y)[m].abs().mean() / G if m.any() else yh.sum() * 0


def predict(a, b, unknown):  # student pass over [a,b), non-overlapping windows + end-aligned tail -> (b-a, N) numpy
    st = list(range(a, b - L + 1, L))
    if st[-1] + L < b: st.append(b - L)
    U = torch.zeros(N, dtype=torch.bool, device=dev); U[tt(unknown, torch.long)] = True; out = np.zeros((b - a, N), np.float32); model.eval()
    with torch.no_grad():
        for k in range(0, len(st), 64):
            s_ = tt(st[k:k + 64], torch.long); yh, _ = model(s_, U[None].expand(len(s_), -1), teacher=False)
            for j, s0 in enumerate(st[k:k + 64]): out[s0 - a:s0 - a + L] = yh[j].cpu().numpy()
    return out


def mets(Pd, Y):  # == 79 / 86
    ec = nc = 0; r = []
    for j in range(Y.shape[1]):
        m = Y[:, j] > 0; p, y = Pd[m, j], Y[m, j]
        if len(y) < 10: continue
        Xa = np.stack([p, np.ones_like(p)], 1); cf = np.linalg.lstsq(Xa, y, rcond=None)[0]; ec += np.abs(Xa @ cf - y).sum(); nc += len(y)
        r.append(np.corrcoef(p, y)[0, 1] if p.std() > 1e-9 else np.nan)
    m = Y > 0
    return dict(raw=float(np.abs(Pd - Y)[m].mean()), shape=float(ec / nc), corr=float(np.nanmean(r)))


print(f'{RUN}: N={N} T={T} new={len(new)} seen={seen_ok.sum()} G={G:.1f} REL={REL} ID={USE_ID} RES={RES} LEVEL={LEVEL} '
      f'static={St.shape[1]} road_edges={int(Ad.sum())} params={sum(p.numel() for p in model.parameters())} gpu={torch.cuda.get_device_name()}', flush=True)
tr_starts = np.arange(0, TR - L + 1); best, bad, hist = 1e18, 0, []
for ep in range(EPOCHS):
    model.train(); perm = np.random.permutation(tr_starts); ls = []; te0 = time.time()
    for b in range(0, len(perm) - BS + 1, BS):
        t0_ = tt(perm[b:b + BS], torch.long); Pm = pseudo(BS); U = Pm | HM[None]; y = Vt[t0_[:, None] + off]
        yt, fid = model(t0_, U, teacher=True); loss = mae_on(yt, y, Pm)
        if USE_ID:
            ys, _ = model(t0_, U, teacher=False); loss = loss + mae_on(ys, y, Pm)
            cm = Pm & SEEN[None]; loss = loss + LAMBDA * ((fid - model.E[None].detach()) ** 2)[cm].mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step(); ls.append(loss.item())
        if MAXB and len(ls) == MAXB:
            torch.cuda.synchronize(); dt = (time.time() - te0) / MAXB
            print(f'TIMING {dt:.3f}s/batch -> {dt * len(tr_starts) / BS / 60:.2f} min/epoch, peak mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB', flush=True); break
    pv = predict(TR, VA, np.r_[new, vunk]); yv = V[TR:VA][:, vunk]; va = float(np.abs(pv[:, vunk] - yv)[yv > 0].mean())
    hist.append(dict(ep=ep, train=float(np.mean(ls)), val=va))
    print(f'ep {ep} train {np.mean(ls):.4f} val MAE(pseudo-new seen, student) {va:.2f} ({time.time() - t0:.0f}s)', flush=True)
    if va < best: best, bad = va, 0; torch.save(model.state_dict(), f'{OUT}/{RUN}.pt')
    else:
        bad += 1
        if bad >= PATIENCE: break
    if MAXB: break
model.load_state_dict(torch.load(f'{OUT}/{RUN}.pt'))
Pd = predict(VA, T, new)[:, new]; Y = V[VA:][:, new]; res = mets(Pd, Y)
np.savez_compressed(f'{OUT}/{RUN}_pred.npz', pred=Pd, new=new)
json.dump(dict(run=RUN, ds=DS, var=VAR, split=H, seed=seed, n_new=len(new), best_val=best, epochs=ep + 1, test=res, hist=hist,
               cfg=dict(L=L, D=D, DID=DID, LAYERS=LAYERS, BS=BS, LR=LR, PMIN=PMIN, PMAX=PMAX, LAMBDA=LAMBDA, REL=REL),
               sec=time.time() - t0), open(f'{OUT}/{RUN}.json', 'w'), indent=1)
print('TEST', json.dumps(res), flush=True)
