"""Graph-aware CPiRi (plan step 1): CPiRi's PE-free channel transformer, with STRUCTURAL encodings instead of index PE.
  token_i   = W_h h_i (frozen Sundial last-token, cached by 70_sundial_cache.py) + W_x x_i[-12:] + W_c calendar(t)
              + W_s s_i (node structure on the OBSERVED graph: out/in degree, sink/source, density, sensor heading)
  attention a_ij = q_i.k_j/sqrt(d) + MLP_l(e_ij)_h + gamma_lh * A_obs[i,j]      (per layer l, head h)
              e_ij = the audit pair features (gomo_audit: geo/head/struct/ctx/data) for candidate pairs (< 1.7 km);
              non-candidate pairs get a learned per-head constant. e_ij != e_ji -> asymmetric (directional) attention.
              No node ids / absolute coordinates anywhere -> permutation-equivariant, like CPiRi.
  head      : MLP -> 12 steps (15 min .. 3 h) of flow; masked MAE in veh/h (fast stand-in for CPiRi's flow head).
GRAPH=none  : same model without s_i / e_ij / A_obs  (= CPiRi-style graph-free baseline with the same inputs/head)
GRAPH=bias  : trained on the clean graph only;  AUG=1: each batch sees, with prob 0.5, a randomly corrupted graph
              (del+adddist+rev+swap mix, p ~ U[0, 0.3]) -> robustness to graph errors (goal G3).
Test: same windows for this model and the frozen clean-trained DCRNN, under true and corrupted graphs.
Env: GRAPH=bias AUG=1 FEATS=geo,head,struct,ctx,data D=256 LAYERS=4 HEADS=8 EPOCHS=40 BS=8 LR=1e-3 NPOOL=32
     DSEED=0 (DCRNN reference model seed) EVSEEDS=0
     speed (learned from the CPiRi runner): AMP=1 (bf16 autocast) TF32=1 COMPILE=0 (torch.compile the transformer
     layers) CACHE=L336_s4 (Sundial cache file suffix). Runs before 2026-11-30 used AMP=0 TF32=0 (fp32).
Usage: 72_cpiri_graph.py SLICE_TAG SEED -> results/cpiri_graph/<RUN>.json (+ .pt)"""
import os, sys, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gomo_audit as ga
from gomo_corrupt import load_slice, corrupt
from gomo_calendar import build_inputs, slice_meta
P = '/home/pzhou27/project/ML_task'; TAG, SEED = sys.argv[1], int(sys.argv[2]); env = lambda k, d: type(d)(os.environ.get(k, d))
GRAPH, AUG, FEATS = env('GRAPH', 'bias'), env('AUG', 1), tuple(env('FEATS', 'geo,head,struct,ctx,data').split(','))
D, LAYERS, HEADS, EPOCHS, BS, LR, NPOOL = env('D', 256), env('LAYERS', 4), env('HEADS', 8), env('EPOCHS', 40), env('BS', 8), env('LR', 1e-3), env('NPOOL', 32)
NODEID, AUGP = env('NODEID', 0), env('AUGP', 0.5)
# RESID=1: calendar-residual learning (as 82/85): per-node train-period time-of-week profile (holidays -> Sunday) is
# subtracted from inputs and targets; the transformer predicts the residual, the profile is added back.
RESID = env('RESID', 0)
AMP, TF32, COMPILE, CACHE = env('AMP', 1), env('TF32', 1), env('COMPILE', 0), env('CACHE', 'L336_s4')
# node-level missingness: a missing node loses its WHOLE input history (Sundial 3.5-day context + last 3 h);
# its Sundial token is replaced by a learned mask token. Train: per batch rate ~ U[0, NMISS]. Future targets untouched.
NMISS, EVAL_NMISS = env('NMISS', 0.0), [float(x) for x in env('EVAL_NMISS', '').split(',') if x]
# reconstruction (broken-sensor imputation): TARGET=recon predicts the CURRENT 12 steps (t-11..t) instead of the
# future, loss/metric only on masked sensors (self-supervised masking). Train mask rate ~ U[NMIN, NMISS].
# Ablation switches: USE_A=0 drops the observed adjacency bias, NSTRUCT=0 zeroes graph-derived node features
# (degrees / sink / source / balance) -> with FEATS=geo,head the model sees geometry but no road graph.
TARGET, NMIN, USE_A, NSTRUCT = env('TARGET', 'fcst'), env('NMIN', 0.0), env('USE_A', 1), env('NSTRUCT', 1)
REC = TARGET == 'recon'
# inductive NEW sensors: HOLDOUT fraction of sensors (split HSEED) is never observed in training -- input always missing,
# excluded from every loss and from model selection, data/wave pair features touching them zeroed (no history exists).
# Only their location / heading / road-graph position is known. Test: MAE_new on them (others observed, + optional rate).
HOLDOUT, HSEED = env('HOLDOUT', 0.0), env('HSEED', 0)
EVSPECS = env('EVSPECS', 'del:0.2,adddist:0.2,rev:0.2,swap:0.1,mix:0.2').split(',')
DSEED, EVSEEDS = env('DSEED', 0), [int(x) for x in env('EVSEEDS', '0').split(',')]
RUN = env('RUN', f'{TAG}__{GRAPH}{"_aug" if AUG and GRAPH != "none" else ""}{"_nid" if NODEID else ""}{"_resid" if RESID else ""}{f"_nm{NMISS}" if NMISS else ""}__s{SEED}')
os.makedirs(f'{P}/results/cpiri_graph', exist_ok=True); torch.manual_seed(SEED); np.random.seed(SEED); dev = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = bool(TF32)
if TF32: torch.set_float32_matmul_precision('high')
amp = lambda: torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(AMP))
SPEED = dict(AMP=AMP, TF32=TF32, COMPILE=COMPILE, CACHE=CACHE)
S = f'{P}/data/gomo/slice_{TAG}'; H = 12

# ---------------- data ----------------
V = np.load(f'{S}/flow.npy').astype(np.float32); T, N = V.shape; TR, VA = int(T * .7), int(T * .8)
hm_np = np.zeros(N, bool)
if HOLDOUT > 0: hm_np[np.random.default_rng(12345 + HSEED).permutation(N)[:int(round(HOLDOUT * N))]] = True
_vs = V[:TR][:, ~hm_np]; mean, std = float(_vs[_vs > 0].mean()), float(_vs[_vs > 0].std())  # seen sensors only
cal = build_inputs(V, slice_meta(S), 'cal')[:, 0, 1:]  # (T, 10) calendar, identical for all sensors
Hs = torch.tensor(np.load(f'{S}/sundial_{CACHE}.npy', mmap_mode='r')[:], device=dev)  # (W, N, 768) fp16
tt = np.load(f'{S}/sundial_{CACHE}_t.npy'); ok = tt + H < T; tt, Hs = tt[ok], Hs[torch.as_tensor(np.nonzero(ok)[0], device=dev)]
wtr = np.nonzero(tt + H < TR)[0]; wva = np.nonzero((tt - 11 >= TR) & (tt + H < VA))[0]; wte = np.nonzero(tt - 11 >= VA)[0]
Vt = torch.tensor(V, device=dev); Ct = torch.tensor(cal, device=dev, dtype=torch.float32)
if RESID:
    dow = np.where(cal[:, 8] > 0, 6, cal[:, 1:8].argmax(1))  # cal cols: tod, dow one-hot (7), holiday, break; holiday -> Sunday
    tow = dow * 96 + np.rint(cal[:, 0] * 96).astype(int) % 96; ob = V[:TR] > 0; prof = np.zeros((7 * 96, N), np.float32)
    for k in range(7 * 96):
        m = tow[:TR] == k; prof[k] = (V[:TR][m] * ob[m]).sum(0) / np.maximum(ob[m].sum(0), 1)
    Pt = torch.tensor(prof[tow], device=dev)  # (T, N) profile value at every step
    _r = (V[:TR] - prof[tow[:TR]])[(V[:TR] > 0) & ~hm_np[None]]; mean, std = 0.0, float(_r.std())
    Zt = torch.where(Vt > 0, (Vt - Pt) / std, 0.0)
else:
    Pt = None; Zt = torch.where(Vt > 0, (Vt - mean) / std, 0.0)
off_x, off_y = torch.arange(-11, 1, device=dev), torch.arange(1, H + 1, device=dev); Tt = torch.as_tensor(tt, device=dev)
hm = torch.as_tensor(hm_np, device=dev)
print(f'held-out new sensors: {hm_np.sum()} (HSEED={HSEED})', flush=True)
print(f'{RUN}: windows train/val/test {len(wtr)}/{len(wva)}/{len(wte)}  N={N}', flush=True)

# ---------------- graph encodings ----------------
g = load_slice(TAG); W_true = g['W'].astype(np.float32)
ctx = ga.Context(g, np.load(f'{S}/wave_bank.npz')); I, J = torch.as_tensor(ctx.I, device=dev), torch.as_tensor(ctx.J, device=dev)
_, names = ctx.features(W_true > 0); cols = [k for k, n in enumerate(names) if n.split(':')[0] in FEATS]
hd = np.radians(np.nan_to_num(ctx.heading)); hasd = np.isfinite(ctx.heading) * 1.0; dens = (ctx.E < 500).sum(1)


def node_feats(A):
    A = A.astype(np.float32); o, i = A.sum(1), A.sum(0)
    return np.stack([o, i, (o == 0) * 1.0, (i == 0) * 1.0, o - i, dens / 10, np.sin(hd) * hasd, np.cos(hd) * hasd, hasd], 1)


dcols = [k for k, c in enumerate(cols) if names[c].split(':')[0] in ('data', 'wave')]; hpair = hm_np[ctx.I] | hm_np[ctx.J]
X0, _ = ctx.features(W_true > 0); X0 = X0[:, cols]
mu, sd = X0.mean(0), np.where(X0.std(0) > 1e-6, X0.std(0), 1.0)
if HOLDOUT > 0 and dcols:  # data/wave columns: statistics from seen-seen pairs only
    Xs = X0[~hpair][:, dcols]; mu[dcols] = Xs.mean(0); sd[dcols] = np.where(Xs.std(0) > 1e-6, Xs.std(0), 1.0)
n0 = node_feats(W_true > 0)
nmu, nsd = n0.mean(0), n0.std(0) + 1e-6


def encode(W):
    """-> (pair feats (P, F) fp16, node feats (N, 9), dense observed adjacency (N, N)) on GPU."""
    A = W > 0; X = np.clip((ctx.features(A)[0][:, cols] - mu) / sd, -5, 5); nf = (node_feats(A) - nmu) / nsd
    if not NSTRUCT: nf[:, :5] = 0.0  # degree / sink / source / balance come from the road graph
    if HOLDOUT > 0: X[np.ix_(hpair, dcols)] = 0.0  # new sensors have no history -> no data/wave pair statistics
    return (torch.tensor(X, device=dev, dtype=torch.float16), torch.tensor(nf, device=dev, dtype=torch.float32),
            torch.tensor(A, device=dev, dtype=torch.float32))


def swap(W, p, rng):  # sensor <-> road mismatch: permute the graph rows/cols of a fraction of sensors
    k = max(2, int(round(p * len(W)))); s = rng.choice(len(W), k, replace=False); perm = np.arange(len(W)); perm[s] = s[rng.permutation(k)]
    return W[np.ix_(perm, perm)]


def make(spec, seed):
    if spec == 'true': return W_true.copy()
    mode, p = spec.split(':'); p = float(p)
    if mode == 'swap': return swap(W_true, p, np.random.default_rng(seed))
    if mode != 'mix': return corrupt(g, f'{mode}:{p}:{seed}')[0]
    gg = dict(g)
    for k, m in enumerate(['del', 'adddist', 'rev']):
        gg['W'] = corrupt(gg, f'{m}:{p / 3}:{seed * 10 + k}')[0]; gg['A'] = gg['W'] > 0
    return gg['W']


# ---------------- model ----------------
class Layer(nn.Module):
    def __init__(s):
        super().__init__(); s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D); s.qkv, s.o = nn.Linear(D, 3 * D), nn.Linear(D, D)
        s.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * D, D)); s.dp = nn.Dropout(0.1)

    def forward(s, x, bias):
        B = x.shape[0]; q, k, v = s.qkv(s.n1(x)).view(B, N, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias.to(q.dtype), dropout_p=0.1 if s.training else 0.0)
        x = x + s.dp(s.o(a.transpose(1, 2).reshape(B, N, D))); return x + s.dp(s.ff(s.n2(x)))


class Model(nn.Module):
    def __init__(s, nf):
        super().__init__(); s.h, s.x, s.c, s.s = nn.Linear(768, D), nn.Linear(24, D), nn.Linear(10, D), nn.Linear(9, D)
        s.layers = nn.ModuleList([Layer() for _ in range(LAYERS)]); s.norm = nn.LayerNorm(D)
        s.out = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, H))
        s.e = nn.Sequential(nn.Linear(nf, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, LAYERS * HEADS))
        s.nid = nn.Parameter(torch.randn(N, D) * 0.02) if NODEID else None  # STID-style identity (diagnostic)
        s.mtok = nn.Parameter(torch.zeros(D))  # Sundial token of a node whose history is unavailable
        s.far = nn.Parameter(torch.zeros(LAYERS, HEADS)); s.gam = nn.Parameter(torch.zeros(LAYERS, HEADS))

    def bias(s, enc):
        Xp, _, A = enc; b = s.far[:, :, None, None].expand(LAYERS, HEADS, N, N).clone()
        b[:, :, I, J] = s.e(Xp.float()).T.view(LAYERS, HEADS, -1).to(b.dtype)  # bf16 under autocast
        return b + s.gam[:, :, None, None] * A if USE_A else b  # (LAYERS, HEADS, N, N)

    def forward(s, w, enc, miss=None):
        t = Tt[w]; x = Zt[t[:, None] + off_x].transpose(1, 2); m = (x != 0).float()  # (B, N, 12)
        hz = s.h(Hs[w].float())
        if miss is not None:  # (B, N) bool: node's whole history unavailable
            x = x.masked_fill(miss[..., None], 0.0); m = m.masked_fill(miss[..., None], 0.0)
            hz = torch.where(miss[..., None], s.mtok.expand_as(hz), hz)
        z = hz + s.x(torch.cat([x, m], -1)) + s.c(Ct[t])[:, None]
        if s.nid is not None: z = z + s.nid[None]
        if enc is None: b = [None] * LAYERS
        else: z = z + s.s(enc[1])[None]; b = s.bias(enc)
        for l, layer in enumerate(s.layers): z = layer(z, None if b[0] is None else b[l][None])
        o = s.out(s.norm(z)).transpose(1, 2) * std + mean  # (B, H, N) veh/h (residual if RESID)
        return o if Pt is None else o + Pt[t[:, None] + (off_x if REC else off_y)]


def target(w): return Vt[Tt[w][:, None] + (off_x if REC else off_y)]  # (B, H, N): current window (recon) or future


def mmae(p, y): m = y != 0; return (p - y)[m].abs().mean()


model = Model(len(cols)).to(dev)
if COMPILE:
    for layer in model.layers: layer.compile(dynamic=False)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS); use_g = GRAPH != 'none'
enc_true = encode(W_true) if use_g else None
pool = []
if use_g and AUG:
    rng = np.random.default_rng(100 + SEED)
    for k in range(NPOOL):
        Wc = make(f'mix:{rng.uniform(0.02, 0.3):.3f}', 100 + SEED * 1000 + k)
        if rng.random() < 0.3: Wc = swap(Wc, rng.uniform(0.01, 0.1), rng)
        pool.append(encode(Wc))
    print(f'augmentation pool: {NPOOL} corrupted graphs', flush=True)


def node_mask(nw, rate, mseed):  # deterministic per (window set, rate, seed): identical across models / graphs
    return torch.as_tensor(np.random.default_rng([mseed, int(round(rate * 1000))]).random((nw, N)) < rate, device=dev)


PERNODE = {}


def evaluate(ws, enc, per_h=False, rate=0.0, mseed=0, key=None):
    model.eval(); P_, Y_ = [], []; Mk = node_mask(len(ws), rate, mseed) if rate > 0 else None
    if HOLDOUT > 0: Mk = hm[None].expand(len(ws), N) if Mk is None else (Mk | hm[None])
    with torch.no_grad():
        for b in range(0, len(ws), 16):
            w = torch.as_tensor(ws[b:b + 16], device=dev)
            with amp(): pr = model(w, enc, None if Mk is None else Mk[b:b + 16])
            P_.append(pr.float()); Y_.append(target(w))
    P_, Y_ = torch.cat(P_), torch.cat(Y_); r = {'MAE_all': mmae(P_, Y_).item()}
    if HOLDOUT > 0:  # seen sensors only (model selection); new sensors reported separately
        seen = ~hm[None, None, :].expand_as(Y_); ok = Y_ != 0; r['MAE_all'] = (P_ - Y_)[ok & seen].abs().mean().item()
        r['MAE_new'] = (P_ - Y_)[ok & ~seen].abs().mean().item()
        r.update({f'MAE_new@{nm}': (P_[:, h] - Y_[:, h])[(ok & ~seen)[:, h]].abs().mean().item() for h, nm in [(0, '15'), (3, '60'), (11, '180')]})
        # scale-free: a new sensor's LEVEL is unidentifiable from neighbours; is its temporal SHAPE right?
        # oracle per-node affine calibration y ~ a p + b over the test period -> MAE_cal; plus per-node Pearson corr
        ec, nc, cs = 0.0, 0, []
        for j in torch.nonzero(hm).flatten().tolist():
            m = ok[:, :, j]; p, y = P_[:, :, j][m].double(), Y_[:, :, j][m].double()
            if len(y) < 10: continue
            pc, yc = p - p.mean(), y - y.mean(); vp = (pc * pc).mean()
            a = (pc * yc).mean() / vp if vp > 1e-9 else torch.zeros((), dtype=p.dtype, device=p.device)  # OLS slope
            ec += (a * pc + y.mean() - y).abs().sum().item(); nc += len(y)
            vy = (yc * yc).mean(); cs.append(((pc * yc).mean() / (vp * vy).sqrt()).item() if (vp > 1e-9 and vy > 1e-9) else float('nan'))
        r['MAE_new_cal'] = ec / max(nc, 1); r['corr_new'] = float(np.nanmean(cs))
        r['MAE_new_rel'] = float(np.mean([((P_[:, :, j] - Y_[:, :, j])[ok[:, :, j]].abs().mean() / Y_[:, :, j][ok[:, :, j]].mean()).item()
                                          for j in torch.nonzero(hm).flatten().tolist() if ok[:, :, j].sum() > 10]))
    if Mk is not None:
        mk = Mk[:, None, :].expand_as(Y_); ok = Y_ != 0; mk_all = mk
        if HOLDOUT > 0: mk = mk & ~hm[None, None, :]  # MAE_miss / MAE_obs over seen sensors
        r['MAE_miss'] = (P_ - Y_)[ok & mk].abs().mean().item(); r['MAE_obs'] = (P_ - Y_)[ok & ~mk_all].abs().mean().item()
        if key is not None:  # per-node error on masked entries (sum, count) -> node-type analysis
            e = ((P_ - Y_).abs() * (ok & mk_all)).sum((0, 1)).cpu().numpy(); c = (ok & mk_all).sum((0, 1)).cpu().numpy()
            se, sc = PERNODE.get(key, (0, 0)); PERNODE[key] = (se + e, sc + c)
    if per_h:
        for h, nm in [(0, '15'), (1, '30'), (3, '60'), (11, '180')]: r[f'MAE@{nm}'] = mmae(P_[:, h], Y_[:, h]).item()
    return r


best, t0 = (1e9, None), time.time()
for ep in range(EPOCHS):
    model.train(); perm = np.random.permutation(wtr); ls = []
    for b in range(0, len(perm) - BS + 1, BS):
        w = torch.as_tensor(perm[b:b + BS], device=dev)
        enc = (pool[np.random.randint(len(pool))] if pool and np.random.rand() < AUGP else enc_true) if use_g else None
        miss = (torch.rand(len(w), N, device=dev) < np.random.uniform(NMIN, NMISS)) if NMISS > 0 else None
        if HOLDOUT > 0: miss = hm[None].expand(len(w), N) if miss is None else (miss | hm[None])
        with amp(): pr = model(w, enc, miss)
        y = target(w); lm = (y != 0) if HOLDOUT == 0 else (y != 0) & ~hm[None, None, :]
        if REC: loss = (pr.float() - y)[lm & miss[:, None, :]].abs().mean()
        else: loss = (pr.float() - y)[lm].abs().mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0); opt.step(); ls.append(loss.item())
    sched.step(); va = evaluate(wva, enc_true, rate=max(NMISS / 2, NMIN) if (REC or HOLDOUT == 0) else 0.0, mseed=999)['MAE_miss' if REC else 'MAE_all']  # val at the mid rate
    if va < best[0]: best = (va, {k: v.detach().clone() for k, v in model.state_dict().items()})
    print(f'ep {ep} train {np.mean(ls):.2f} val {va:.2f} ({time.time() - t0:.0f}s)', flush=True)
model.load_state_dict(best[1]); torch.save(best[1], f'{P}/results/cpiri_graph/{RUN}.pt')

# ---------------- key experiment: node-level missingness x graph condition ----------------
if EVAL_NMISS:
    conds = {'nograph': None} if not use_g else {'clean': 'true', **{sp: sp for sp in EVSPECS}}
    out = {'run': RUN, 'cfg': dict(GRAPH=GRAPH, NODEID=NODEID, NMISS=NMISS, NMIN=NMIN, TARGET=TARGET, USE_A=USE_A, NSTRUCT=NSTRUCT,
                                   FEATS=FEATS, EPOCHS=EPOCHS, HOLDOUT=HOLDOUT, HSEED=HSEED, **SPEED), 'best_val': best[0], 'res': {},
           'heldout': np.nonzero(hm_np)[0].tolist()}
    for rate in ([] if (REC or HOLDOUT > 0) else [0.0]) + EVAL_NMISS:
        for cn, sp in conds.items():
            rs = []
            for ms in EVSEEDS:
                enc = None if sp is None else (enc_true if sp == 'true' else encode(make(sp, ms)))
                rs.append(evaluate(wte, enc, rate=rate, mseed=ms, key=f'{rate}|{cn}'))
            out['res'][f'{rate}|{cn}'] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            print(f'node-miss {rate:.1f} {cn:12s}', {k: round(v, 2) for k, v in out['res'][f'{rate}|{cn}'].items()}, flush=True)
    json.dump(out, open(f'{P}/results/cpiri_graph/{RUN}__nodemiss.json', 'w'), indent=1)
    np.savez(f'{P}/results/cpiri_graph/{RUN}__pernode.npz', **{k: v[0] / np.maximum(v[1], 1) for k, v in PERNODE.items()},
             **{f'n|{k}': v[1] for k, v in PERNODE.items()}); sys.exit(0)

# ---------------- test: this model vs frozen clean-trained DCRNN, same windows, same graphs ----------------
from dcrnn import DCRNN, supports_from_adj
dr = f'{TAG}__true__cal__s{DSEED}'; ref = json.load(open(f'{P}/results/dcrnn/{dr}.json'))
dat = build_inputs(V, slice_meta(S), ref.get('feat', 'tod')); Xd = torch.tensor(dat, device=dev); Xn = Xd.clone()
Xn[..., 0] = torch.where(Xd[..., 0] > 0, (Xd[..., 0] - ref['mean']) / ref['std'], 0.0)
dc = DCRNN(in_dim=dat.shape[-1]).to(dev); dc.load_state_dict(torch.load(f'{P}/results/dcrnn/{dr}.pt')); dc.eval()


def dcrnn_mae(W):
    sups = [s_.to(dev) for s_ in supports_from_adj(W)]; P_, Y_ = [], []
    with torch.no_grad():
        for b in range(0, len(wte), 64):
            t = Tt[torch.as_tensor(wte[b:b + 64], device=dev)]
            P_.append(dc(Xn[t[:, None] + off_x], sups) * ref['std'] + ref['mean']); Y_.append(Xd[t[:, None] + off_y][..., 0])
    return mmae(torch.cat(P_)[..., 0] if torch.cat(P_).dim() == 4 else torch.cat(P_), torch.cat(Y_)).item()


out = {'run': RUN, 'cfg': dict(GRAPH=GRAPH, AUG=AUG, FEATS=FEATS, D=D, LAYERS=LAYERS, EPOCHS=EPOCHS, **SPEED), 'best_val': best[0],
       'test_true': evaluate(wte, enc_true, per_h=True), 'dcrnn_true': dcrnn_mae(W_true), 'graphs': {}}
if use_g: out['gamma'] = model.gam.detach().cpu().tolist()
print('test true graph', out['test_true'], 'DCRNN', round(out['dcrnn_true'], 3), flush=True)
for spec in [f'{m}:{p}' for m in ['del', 'adddist', 'rev', 'mix', 'swap'] for p in [0.05, 0.2]]:
    rs = []
    for sd in EVSEEDS:
        Wc = make(spec, sd); rs.append(dict(model=evaluate(wte, encode(Wc) if use_g else None)['MAE_all'], dcrnn=dcrnn_mae(Wc)))
    out['graphs'][spec] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
    print(spec, {k: round(v, 2) for k, v in out['graphs'][spec].items()}, flush=True)
worst = lambda k: max([out['test_true']['MAE_all'] if k == 'model' else out['dcrnn_true']] + [v[k] for v in out['graphs'].values()])
out['worst'] = {'model': worst('model'), 'dcrnn': worst('dcrnn')}; print('worst-case MAE', out['worst'])
json.dump(out, open(f'{P}/results/cpiri_graph/{RUN}.json', 'w'), indent=1)
