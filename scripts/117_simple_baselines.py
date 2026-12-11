"""Reviewer question: is the dual-path gate needed, or does a simple rule / a tree model on the same information suffice?
Same windows (108 hourly forecast origins, horizons 1..12 = 15 min .. 3 h), same real-outage donor masks (train mtr0..2,
test mte0..2), same targets (true reading, scored where V>0), same calendar time-of-week profile as 108.
Methods (all predict flow at t+h for every sensor):
  profile      : calendar time-of-week profile (train period mean of the same weekday-class x 15-min slot)  [= 108 reference]
  R_own_prof   : own reading available at t -> profile(t+h) + phi_h * residual(t)   (residual = reading - profile)
                 own reading missing    -> profile(t+h)
  R_own_nbr    : as R_own_prof, but when down -> profile(t+h) + sd_i * psi_h * mean standardised residual of the AVAILABLE
                 1-hop up/downstream road neighbours at t (profile if none available)
  R_own_nbrraw : literal "neighbours' average": when down -> mean current flow of available 1-hop neighbours (else profile)
  R_last_nbr   : naive: own last reading when up; neighbour-residual rule when down
  phi_h, psi_h : one scalar per horizon, least squares on the training windows (train donor masks)
  GBDT         : sklearn HistGradientBoostingRegressor (absolute error), ONE model over all sensors / horizons / states,
                 target = standardised residual at t+h; features = the inputs the gate model sees (except the 768-d Sundial
                 embedding): own last 12 standardised residuals (NaN when missing), the gate's 5 availability features
                 (+ outage age), up/down 1- and 2-hop available-neighbour residual means (last step and last hour) and their
                 coverage, own residual same time yesterday and mean residual over the 3.5-day Sundial context, profile level,
                 sensor sd, time of day, day class, horizon. Early stopping on the validation windows (mtr0, as 108).
Outputs results/117_simple_baselines.json (MAE per stratum x horizon, per-node sums) + scratch/review/117_preds_te{k}.npz.
Usage: 117_simple_baselines.py   (CPU, ~30 GB, ~1 h)"""
import os, sys, json, time, copy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gomo_calendar import build_inputs, slice_meta
from sklearn.ensemble import HistGradientBoostingRegressor
P = '/home/pzhou27/project/ML_task'; S = f'{P}/data/gomo/slice_h1_c500_dense'; H, L, SPD = 12, 336, 96
OUTD = f'{P}/scratch/review'; os.makedirs(OUTD, exist_ok=True); t0 = time.time()
V = np.load(f'{S}/flow.npy').astype(np.float32); T, N = V.shape; TR, VA = int(T * .7), int(T * .8); ob = V > 0
cal = build_inputs(V, slice_meta(S), 'cal')[:, 0, 1:]
dow = np.where(cal[:, 8] > 0, 6, cal[:, 1:8].argmax(1)); tow = dow * SPD + np.rint(cal[:, 0] * SPD).astype(int) % SPD
prof = np.zeros((7 * SPD, N), np.float32)
for k in range(7 * SPD):
    m = tow[:TR] == k; prof[k] = (V[:TR][m] * ob[:TR][m]).sum(0) / np.maximum(ob[:TR][m].sum(0), 1)
PR = prof[tow]  # (T,N) = 108 Pt
R = np.where(ob, V - PR, 0.0).astype(np.float32); sd = np.array([R[:TR, i][ob[:TR, i]].std() + 1e-6 for i in range(N)], np.float32)
Z = R / sd
tt = np.load(f'{S}/sundial_L336_s4_t.npy'); tt = tt[tt + H < T]
wtr = np.nonzero(tt + H < TR)[0]; wva = np.nonzero((tt - 11 >= TR) & (tt + H < VA))[0]; wte = np.nonzero(tt - 11 >= VA)[0]
g = np.load(f'{S}/graph.npz'); W = g['W'].astype(np.float32)
two = lambda M: (M @ M) * (1 - np.eye(N, dtype=np.float32))
MS = [W.T.copy(), W.copy(), two(W.T.copy()), two(W.copy())]; MSUM = [m.sum(1) for m in MS]; M1 = MS[0] + MS[1]
bank = np.load(f'{S}/realmask_bank.npz')
hs = np.arange(1, H + 1)


def donor(pool, k):
    return bank[f'bad_{pool}'][:, np.load(f'{S}/sundial_L336_s4_m{pool}{k}_assign.npy')]


def state(B):
    """per-time arrays for one donor mask B (T,N): availability, age, nbr means, coverage, context missing frac."""
    av = ob & ~B; zf = np.where(av, Z, 0.0).astype(np.float32); a = av.astype(np.float32)
    age = np.zeros((T, N), np.int32); run = np.zeros(N, np.int32)
    for t in range(T): run = np.where(B[t], run + 1, 0); age[t] = run
    nb, cov = [], []
    for M, Ms in zip(MS, MSUM):
        num, den = zf @ M.T, a @ M.T
        nb.append(np.where(den > 0, num / np.maximum(den, 1e-9), np.nan).astype(np.float32)); cov.append((den / (Ms + 1e-6)).astype(np.float32))
    num, den = zf @ M1.T, a @ M1.T; nb1 = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan).astype(np.float32)
    vr = np.where(av, V, 0.0) @ (M1 > 0).T.astype(np.float32); cr = a @ (M1 > 0).T.astype(np.float32)
    nbraw = np.where(cr > 0, vr / np.maximum(cr, 1), np.nan).astype(np.float32)
    CB = np.r_[np.zeros((1, N), np.int64), np.cumsum(B, 0)]; CZ = np.r_[np.zeros((1, N)), np.cumsum(zf, 0)]; CA = np.r_[np.zeros((1, N)), np.cumsum(a, 0)]
    return dict(av=av, zf=zf, age=age, nb=nb, cov=cov, nb1=nb1, nbraw=nbraw, B=B, CB=CB, CZ=CZ, CA=CA)


def labels(st, t):  # = 108 strata (donor mask only)
    B, age = st['B'], st['age'][t]; sm = np.stack([B[t - k] for k in range(12)], -1).any(-1)
    lab = np.where(sm, 1, 0); lab = np.where(age > 0, 2, lab); lab = np.where(age > 4, 3, lab); return np.where(age > SPD, 4, lab).astype(np.int8)


def feats(st, t):
    """(W,N,F0) per-window features + list of names; horizon-specific ones added in rows()."""
    av, zf = st['av'], st['zf']; Wn = len(t)
    own = np.stack([np.where(av[t - k], Z[t - k], np.nan) for k in range(12)], -1)  # lag 0..11
    smk = np.stack([st['B'][t - k] for k in range(12)], -1).astype(np.float32)
    tail = np.cumprod(smk, -1).sum(-1) / 12
    lo = np.maximum(t + 1 - L, 0); ctx = (st['CB'][t + 1] - st['CB'][lo]) / (t + 1 - lo)[:, None]
    cz = (st['CZ'][t + 1] - st['CZ'][lo]); ca = (st['CA'][t + 1] - st['CA'][lo]); ctxmean = np.where(ca > 0, cz / np.maximum(ca, 1), np.nan)
    nbl = [nb[t] for nb in st['nb']]
    nbh = [np.nanmean(np.stack([nb[t - k] for k in range(4)], 0), 0) for nb in st['nb']]
    cov = [c[t] for c in st['cov']]
    F = np.concatenate([own, smk.mean(-1, keepdims=True), smk[..., :1], tail[..., None], ctx[..., None], np.log1p(st['age'][t])[..., None],
                        np.stack(nbl, -1), np.stack(nbh, -1), np.stack(cov, -1), ctxmean[..., None],
                        np.broadcast_to(sd[None, :, None], (Wn, N, 1)),
                        np.broadcast_to(cal[t, 0][:, None, None], (Wn, N, 1)), np.broadcast_to(dow[t][:, None, None].astype(np.float32), (Wn, N, 1))], -1)
    return F.astype(np.float32)


def rows(st, t, F):
    """expand to (W,N,H,F): + horizon, log profile level at t+h, own residual same time yesterday."""
    th = t[:, None] + hs[None]  # (W,H)
    lev = np.log1p(PR[th]).transpose(0, 2, 1)  # (W,N,H)
    yd = th - SPD; yz = np.where(st['av'][yd], Z[yd], np.nan).transpose(0, 2, 1)
    Wn = len(t); Fx = np.broadcast_to(F[:, :, None, :], (Wn, N, H, F.shape[-1]))
    hh = np.broadcast_to(hs[None, None, :, None].astype(np.float32), (Wn, N, H, 1))
    return np.concatenate([Fx, hh, lev[..., None], yz[..., None]], -1)


def targets(t):
    th = t[:, None] + hs[None]; y = V[th].transpose(0, 2, 1); return y, Z[th].transpose(0, 2, 1), PR[th].transpose(0, 2, 1)


def rules(st, t, phi, psi):
    y, _, pf = targets(t); up = st['av'][t]  # (W,N)
    r0 = Z[t]; nb = st['nb1'][t]
    own = pf + sd[None, :, None] * phi[None, None] * np.where(up, r0, 0)[..., None]
    nbr = pf + sd[None, :, None] * psi[None, None] * np.nan_to_num(nb)[..., None]
    raw = np.where(np.isnan(st['nbraw'][t]), np.nan, st['nbraw'][t])[..., None] + 0 * pf; raw = np.where(np.isnan(raw), pf, raw)
    last = np.broadcast_to(V[t][..., None], pf.shape)
    U = up[..., None]
    return {'profile': pf, 'R_own_prof': np.where(U, own, pf), 'R_own_nbr': np.where(U, own, nbr),
            'R_own_nbrraw': np.where(U, own, raw), 'R_last_nbr': np.where(U, last, nbr)}


# ---------------- fit phi / psi + GBDT training set ----------------
rng = np.random.default_rng(0); Xs, Ys, Ws = [], [], []
num_p = np.zeros(H); den_p = np.zeros(H); num_q = np.zeros(H); den_q = np.zeros(H)
for k in range(3):
    st = state(donor('tr', k)); t = tt[wtr]; F = feats(st, t); y, yz, pf = targets(t); ok = y > 0; up = st['av'][t]
    r0 = np.where(up, Z[t], 0); nb = st['nb1'][t]
    m = ok & up[..., None]; num_p += (r0[..., None] * yz * m).sum((0, 1)); den_p += ((r0 ** 2)[..., None] * m).sum((0, 1))
    m = ok & (~up & ~np.isnan(nb))[..., None]; nbz = np.nan_to_num(nb)
    num_q += (nbz[..., None] * yz * m).sum((0, 1)); den_q += ((nbz ** 2)[..., None] * m).sum((0, 1))
    X = rows(st, t, F); dn = (st['age'][t] > 0)[..., None] & ok; upk = ~dn & ok & (rng.random(ok.shape) < 0.04)
    for sel, wgt in [(dn, 1.0), (upk, 25.0)]:
        Xs.append(X[sel]); Ys.append(yz[sel]); Ws.append(np.full(sel.sum(), wgt, np.float32))
    print(f'train donor {k}: down rows {dn.sum()}, up rows kept {upk.sum()} ({time.time() - t0:.0f}s)', flush=True)
    del st, X, F
phi, psi = num_p / den_p, num_q / den_q
print('phi', np.round(phi, 3), 'psi', np.round(psi, 3), flush=True)
Xtr, Ytr, Wtr = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ws); del Xs, Ys, Ws
stv = state(donor('tr', 0)); tv = tt[wva]; Xv = rows(stv, tv, feats(stv, tv)); _, yzv, _ = targets(tv); okv = V[tv[:, None] + hs[None]].transpose(0, 2, 1) > 0
sv = rng.random(okv.shape) < 0.05; sv &= okv; sv |= okv & (stv['age'][tv] > 0)[..., None]
Xv, Yv = Xv[sv], yzv[sv]; del stv
print(f'GBDT train rows {len(Ytr)} val rows {len(Yv)} features {Xtr.shape[1]}', flush=True)
gb = HistGradientBoostingRegressor(loss='absolute_error', learning_rate=0.1, max_iter=600, max_leaf_nodes=63, min_samples_leaf=200,
                                   early_stopping=True, validation_fraction=None, n_iter_no_change=30, random_state=0)
# sklearn's early stopping needs X_val via validation_fraction; emulate with warm_start on a held-out set
gb.set_params(early_stopping=False, warm_start=True, max_iter=0); best, bi, it = 1e9, 0, 0
for it in range(50, 801, 50):
    gb.set_params(max_iter=it); gb.fit(Xtr, Ytr, sample_weight=Wtr)
    e = np.abs(gb.predict(Xv) - Yv).mean(); print(f'  GBDT iters {it}: val MAE(z) {e:.4f} ({time.time() - t0:.0f}s)', flush=True)
    if e < best - 1e-4: best, bi, gbest = e, it, copy.deepcopy(gb)
    elif it - bi >= 150: break
gb = gbest; del Xtr, Ytr, Xv, Yv
print(f'GBDT final iters {bi}', flush=True)

# ---------------- test ----------------
STR = ['clean12', 'gap12', 'down<1h', 'down1-24h', 'down>=1d']
acc = {}; t = tt[wte]; y, _, pf = targets(t); ok = y > 0


def add(name, pred, lab):
    e = np.abs(pred - y) * ok
    for s, nm in enumerate(STR):
        m = (lab == s)[..., None] & ok
        a = acc.setdefault(name, {}).setdefault(nm, [np.zeros(H), np.zeros(H), np.zeros(N), np.zeros(N)])
        a[0] += (e * m).sum((0, 1)); a[1] += m.sum((0, 1)); a[2] += (e * m).sum((0, 2)); a[3] += m.sum((0, 2))


for k in range(3):
    st = state(donor('te', k)); lab = labels(st, t); pr = rules(st, t, phi, psi)
    X = rows(st, t, feats(st, t)); zg = np.concatenate([gb.predict(X[i:i + 50].reshape(-1, X.shape[-1])) for i in range(0, len(X), 50)])
    pr['GBDT'] = np.maximum(pf + sd[None, :, None] * zg.reshape(pf.shape), 0)
    for nm, p in pr.items(): add(nm, p, lab)
    np.savez(f'{OUTD}/117_preds_te{k}.npz', lab=lab, **{nm: p.astype(np.float32) for nm, p in pr.items()})
    print(f'test donor {k} done ({time.time() - t0:.0f}s)', {nm: round(float((np.abs(p - y) * ok * (lab >= 4)[..., None]).sum() / max((ok * (lab >= 4)[..., None]).sum(), 1)), 2) for nm, p in pr.items()}, flush=True)
    del st, X

res = {'phi': phi.tolist(), 'psi': psi.tolist(), 'gbdt_iters': bi, 'horizons_min': (hs * 15).tolist(), 'methods': {}}
for nm, d in acc.items():
    res['methods'][nm] = {s: {'MAE': float(v[0].sum() / max(v[1].sum(), 1)), 'MAE_h': (v[0] / np.maximum(v[1], 1)).tolist(), 'n': int(v[1].sum()),
                              'node_sum': v[2].tolist(), 'node_n': v[3].tolist()} for s, v in d.items()}
    print(nm, {s: round(res['methods'][nm][s]['MAE'], 2) for s in STR}, flush=True)
json.dump(res, open(f'{P}/results/117_simple_baselines.json', 'w'))
