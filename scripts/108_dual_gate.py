"""Missing-input traffic forecasting with a dual-path gated model (GO-MO, real outage masks).
Motivation: a sensor's future flow can be read from two sources -- (A) its OWN recent history (+ identity + calendar,
+ content attention over all sensors, = the best graph-free forecaster we have, 72 none_nid) and (B) its REAL ROAD-GRAPH
neighbours' current state. When the sensor's own input is available (A) suffices (graph adds <=1%); when it is down,
(A) loses its main signal and only (B) remains. A gate decides per sensor / horizon from data-availability features.
  token e_i  = W_h Sundial_i (cache computed on the MASKED history, 109) + W_x [x_i, m_i] + W_c cal(t) + W_f f_i
               f_i = availability features: missing frac in last 12 steps, last step missing, trailing outage run,
                     missing frac over the 3.5-day Sundial context, whole-history-dropped flag   (all known online)
  path A     : SELF=tf  -> e_i + id_i -> 4 graph-free transformer layers (72 none_nid) -> MLP -> y_A
               SELF=mlp -> e_i + id_i -> MLP -> y_A                       (strictly per-node)
  path B     : messages v_j = MLP(e_j + id_j); availability-weighted means over upstream / downstream 1- and 2-hop
               neighbours of the graph GW (weights renormalised over neighbours whose data are present);
               [aggregates, coverage, id_i, cal] -> MLP -> y_B       (never sees sensor i's own data)
  FUSE=gate  : y = (1-g) y_A + g y_B, g = sigmoid(MLP[f_i, coverage_i]) per horizon; loss + AUX*(L_A + L_B)
  FUSE=flat  : graph aggregates added into the token of path A, one head (= "mix both into one graph")
  FUSE=self  : y_A only (no graph)            FUSE=graph : y_B only
  GW=true (OSM directed first-hit graph) | euclid (each sensor -> its k_i nearest, k_i = true out-degree, Gaussian
     kernel on straight-line distance) | shuffle (degree-preserving: edge targets permuted among edges)
Training masks: per batch, with prob PCLEAN the clean cache, else one of K train-donor masked caches (109 POOL=tr),
  and with prob RANDP an extra random whole-history drop of U[0,RANDMAX] of the sensors.
Test scenarios (same windows as 72): S0 clean; S1_r random whole-history drop (rate r, mask token); S2 real outages
  (109 POOL=te seeds EVSEEDS, test donors disjoint from train donors), stratified by the sensor's state at forecast
  time: clean12 / gap12 (some missing, last step ok) / down<1h / down1-24h / down>=1d. Calendar time-of-week profile
  (train period) is reported on every stratum as the no-input reference.
SELF=dcrnn|ginar|cpiri (FUSE=self only): published forecasters as path A on the SAME windows / masks / strata, trained
  with the same mask curriculum (PCLEAN/RANDP; PCLEAN=1 RANDP=0 = off-the-shelf). dcrnn = dcrnn.py (as 40/82, official
  optimiser), input [z, tod], diffusion supports of GW; ginar = official GinAR model1 (ext/GinAR, KDD'24), input
  [z, tod, dow], doubletransition of GW, official hyper-parameters (PEMS08 config) and optimiser; cpiri = CPiRi
  (ext/CPiRi) FROZEN-backbone stage: Sundial last-token hidden (= the 109 masked cache, bit-identical to CPiRi's
  encoder output) -> official 4-layer PE-free spatial TransformerEncoder (768-d, dropout .3) -> pretrained frozen Sundial
  flow head (1 sample with gradient in training, mean of NS samples at test), official optimiser. Missing = 0 in z.
HOLDOUT>0: inductive new sensors (never observed, excluded from loss; id untrained) -> MAE_new.
Env: SELF=tf FUSE=gate GW=true NODEID=1 AUX=0.5 PCLEAN=0.25 RANDP=0.3 RANDMAX=0.3 K=3 EVSEEDS=0,1,2 HOLDOUT=0 HSEED=0
     D=256 LAYERS=4 HEADS=8 EPOCHS=40 BS=8 LR=1e-3
Usage: 108_dual_gate.py SLICE_TAG SEED -> results/dual/<RUN>.json (+ .pt)"""
import os, sys, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gomo_calendar import build_inputs, slice_meta
P = '/home/pzhou27/project/ML_task'; TAG, SEED = sys.argv[1], int(sys.argv[2]); env = lambda k, d: type(d)(os.environ.get(k, d))
SELF, FUSE, GW, NODEID, AUX = env('SELF', 'tf'), env('FUSE', 'gate'), env('GW', 'true'), env('NODEID', 1), env('AUX', 0.5)
PCLEAN, RANDP, RANDMAX, K = env('PCLEAN', 0.25), env('RANDP', 0.3), env('RANDMAX', 0.3), env('K', 3)
EVSEEDS = [int(x) for x in env('EVSEEDS', '0,1,2').split(',')]; HOLDOUT, HSEED = env('HOLDOUT', 0.0), env('HSEED', 0)
# HOOK=file.py (with EVAL_ONLY=1): exec an external analysis after the model is loaded, then exit (placement/).
# EVAL_ONLY=1: load results/dual/<RUN>.pt, skip training, write <RUN>__eval.json + per-node errors (<RUN>__pernode.npz).
# EVQ=0.25,0.5,...: extra S2 evaluations in which a random fraction q of ALL sensors is additionally dropped (whole
# history) -> fewer available neighbours = controlled sensor-density experiment; dropped sensors are not scored.
EVAL_ONLY, EVQ = env('EVAL_ONLY', 0), [float(x) for x in env('EVQ', '').split(',') if x]
PEMS = TAG.startswith('PEMS')  # PEMS04/08 (freeway, no coordinates; SELF=stid, or tf with 114 Sundial caches); DT=5|15
DT = env('DT', 5 if PEMS else 15); SPD = 1440 // DT
D, LAYERS, HEADS, EPOCHS, BS, LR = env('D', 256), env('LAYERS', 4), env('HEADS', 8), env('EPOCHS', 40), env('BS', 8), env('LR', 1e-3)
RAW = SELF in ('stid', 'dcrnn', 'ginar')  # 12-step raw-input models: no Sundial cache, trained on every 15-min window
BASE = SELF in ('dcrnn', 'ginar', 'cpiri'); NS = env('NS', 8)
assert not BASE or FUSE == 'self', 'published baselines: path A only'
if BASE and 'BS' not in os.environ: BS = {'dcrnn': 64, 'ginar': 16, 'cpiri': 8}[SELF]
if BASE and 'EPOCHS' not in os.environ: EPOCHS = {'dcrnn': 100, 'ginar': 100, 'cpiri': 20}[SELF]
assert SELF in ('tf', 'mlp', 'stid', 'dcrnn', 'ginar', 'cpiri') and FUSE in ('gate', 'flat', 'self', 'graph') and GW in ('true', 'euclid', 'shuffle')
RUN = env('RUN', f'{TAG}' + (f'_dt{DT}' if TAG.startswith('PEMS') else '') + f'__{SELF}_{FUSE}' + (f'_{GW}' if FUSE != 'self' else '') + ('_nid' if NODEID else '')
          + (f'_ho{HSEED}' if HOLDOUT else '') + f'__s{SEED}')
OUT = f'{P}/results/dual'; os.makedirs(OUT, exist_ok=True)
torch.manual_seed(SEED); np.random.seed(SEED); dev = 'cuda'
if SELF != 'ginar':  # GinAR: strict fp32 (TF32 matmuls -> NaN in 286/300 steps, scratch/dbg_ginar3.py)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True; torch.set_float32_matmul_precision('high')
amp = lambda: torch.autocast('cuda', dtype=torch.bfloat16, enabled=SELF != 'ginar')  # GinAR: fp32 as official (bf16 -> NaN in training)
S = f'{P}/data/gomo/slice_{TAG}' if not PEMS else f'{P}/data/gomo/slice_h1_c500_dense'; H, L, CACHE = 12, 336, 'L336_s4'
if PEMS: assert (RAW or SELF == 'tf') and GW != 'euclid', 'PEMS: STID or tf (Sundial cache from 114) only, no coordinates for euclid'
SC = S if not PEMS else f'{P}/data/pems_cache/{TAG}_dt{DT}'  # Sundial caches (PEMS: scripts/114_pems_sundial_cache.py)
use_g = FUSE != 'self'

# ---------------- data ----------------
if PEMS:
    import stdata, pandas as pd
    _d = stdata.load(TAG, DT); V = _d.V; T, N = V.shape; TR, VA = _d.TR, _d.VA  # 60/20/20 split as 82/85
else:
    V = np.load(f'{S}/flow.npy').astype(np.float32); T, N = V.shape; TR, VA = int(T * .7), int(T * .8)
hm_np = np.zeros(N, bool)
if HOLDOUT > 0: hm_np[np.random.default_rng(12345 + HSEED).permutation(N)[:int(round(HOLDOUT * N))]] = True  # = 72
_vs = V[:TR][:, ~hm_np]; mean, std = float(_vs[_vs > 0].mean()), float(_vs[_vs > 0].std())
if PEMS:  # same 10 calendar columns as gomo_calendar FEAT=cal: tod, dow one-hot, holiday, school break (none)
    _ts = stdata.timestamps(TAG, T, DT); cal = np.zeros((T, 10), np.float32); cal[:, 0] = (np.arange(T) % SPD) / SPD
    cal[np.arange(T), 1 + _ts.dayofweek.values] = 1; cal[:, 8] = np.asarray(_ts.normalize().isin(pd.to_datetime(stdata.HOL[TAG])), float)
else:
    cal = build_inputs(V, slice_meta(S), 'cal')[:, 0, 1:]
dow = np.where(cal[:, 8] > 0, 6, cal[:, 1:8].argmax(1)); tow = dow * SPD + np.rint(cal[:, 0] * SPD).astype(int) % SPD
ob = V[:TR] > 0; prof = np.zeros((7 * SPD, N), np.float32)
for k in range(7 * SPD):
    m = tow[:TR] == k; prof[k] = (V[:TR][m] * ob[m]).sum(0) / np.maximum(ob[m].sum(0), 1)
Pt = torch.tensor(prof[tow], device=dev)  # calendar profile reference (not a model input)
tt = np.load(f'{S}/sundial_{CACHE}_t.npy') if not PEMS else np.arange(L - 1, T, 60 // DT)  # hourly forecast origins
okw = np.nonzero(tt + H < T)[0]; tt = tt[okw]
wtr = np.nonzero(tt + H < TR)[0]; wva = np.nonzero((tt - 11 >= TR) & (tt + H < VA))[0]; wte = np.nonzero(tt - 11 >= VA)[0]
Vt = torch.tensor(V, device=dev); Zt = torch.where(Vt > 0, (Vt - mean) / std, 0.0); Ct = torch.tensor(cal, device=dev)
off_x, off_y = torch.arange(-11, 1, device=dev), torch.arange(1, H + 1, device=dev); Tt = torch.as_tensor(tt, device=dev)
hm = torch.as_tensor(hm_np, device=dev)
bank = dict(np.load(f'{S}/realmask_bank.npz'))  # real GO-MO outage donors (15-min steps)
if PEMS:  # transplant: PEMS step k (k*DT minutes after midnight of day 0) <- GO-MO step floor(k*DT/15), wrapped
    _m = (np.arange(T) * DT // 15) % bank['bad_tr'].shape[0]; bank = {k: bank[k][_m] for k in ('bad_tr', 'bad_te')}


def load_cache(suf, onto=None):
    a = np.load(f'{SC}/sundial_{suf}.npy', mmap_mode='r'); x = torch.from_numpy(np.ascontiguousarray(a[okw]))
    return x.to(onto) if onto else x


class Src:
    """one input source: Sundial cache (+ the donor step-mask it was computed with, or none = clean)."""
    def __init__(s, suf, pool=None, onto=None):
        # SELF=stid needs no Sundial cache: only the donor assignment of the same cache name is used
        s.H = None if RAW else load_cache(suf, onto); s.gpu = onto is not None; s.B = s.CS = s.AGE = None
        if pool is not None:
            asg = (np.load(f'{S}/sundial_{suf}_assign.npy') if not PEMS else
                   np.random.default_rng([109, int(suf[-1]), 0 if pool == 'tr' else 1]).integers(0, bank[f'bad_{pool}'].shape[1], N))
            Bm = bank[f'bad_{pool}'][:, asg]  # (T, N)
            age = np.zeros_like(Bm, dtype=np.int32); run = np.zeros(N, np.int32)
            for t in range(T): run = np.where(Bm[t], run + 1, 0); age[t] = run
            s.B = torch.as_tensor(Bm, device=dev); s.AGE = torch.as_tensor(age, device=dev)
            s.CS = torch.as_tensor(np.r_[np.zeros((1, N), np.int32), np.cumsum(Bm, 0, dtype=np.int32)], device=dev)

    def get(s, w, t=None):  # w: np int array of window indices (or t: tensor of time steps, SELF=stid only)
        if s.H is None: h = None
        else: h = s.H[torch.as_tensor(w, device=dev)] if s.gpu else s.H[torch.as_tensor(w)].to(dev, non_blocking=True)
        if t is None: t = Tt[torch.as_tensor(w, device=dev)]
        if s.B is None: return h, t, torch.zeros(len(w), N, 12, dtype=torch.bool, device=dev), torch.zeros(len(w), N, device=dev)
        sm = s.B[t[:, None] + off_x].transpose(1, 2)  # (B, N, 12)
        lo = torch.clamp(t + 1 - L, min=0); ctx = (s.CS[t + 1] - s.CS[lo]).float() / (t + 1 - lo).float()[:, None]
        return h, t, sm, ctx


t0 = time.time()
clean = Src(CACHE, onto=dev)
trains = [Src(f'{CACHE}_mtr{k}', 'tr') for k in range(K)] if not EVAL_ONLY else []
print(f'{RUN}: windows {len(wtr)}/{len(wva)}/{len(wte)} N={N} held-out {hm_np.sum()}  caches loaded {time.time() - t0:.0f}s', flush=True)

# ---------------- graph ----------------
if PEMS:  # directed distance.csv pairs, Gaussian kernel of road distance (sigma = std), as gomo_graph.kernel_weights
    _e = pd.read_csv(f'{P}/data/pems_raw/astgcn/data/{TAG}/distance.csv'); W = np.zeros((N, N), np.float32); _c = _e['cost'].values
    W[_e['from'].values, _e['to'].values] = np.exp(-(_c / _c.std()) ** 2); np.fill_diagonal(W, 0); A = W > 0; xy = None
else:
    g = np.load(f'{S}/graph.npz'); W = g['W'].astype(np.float32); A = W > 0; xy = g['xy']
if GW == 'euclid':
    E = np.linalg.norm(xy[:, None] - xy[None], axis=-1); np.fill_diagonal(E, np.inf); kd = np.maximum(A.sum(1), 1)
    Ae = np.zeros_like(A)
    for i in range(N): Ae[i, np.argsort(E[i])[:kd[i]]] = True
    sig = E[Ae].std(); W = np.where(Ae, np.exp(-(np.where(Ae, E, 0) / sig) ** 2), 0).astype(np.float32)
elif GW == 'shuffle':
    rng = np.random.default_rng(1000 + SEED); ed = np.argwhere(A); wv = W[A]
    for _ in range(100):
        j = rng.permutation(ed[:, 1]); Ws = np.zeros_like(W); bad = (ed[:, 0] == j)
        Ws[ed[:, 0], j] = wv
        if not bad.any() and (Ws > 0).sum() >= .97 * len(ed): break
    np.fill_diagonal(Ws, 0); W = Ws
print(f'graph {GW}: edges {(W > 0).sum()}, jaccard vs true {((W > 0) & A).sum() / ((W > 0) | A).sum():.3f}', flush=True)
Wt = torch.tensor(W, device=dev); Mup = Wt.T.contiguous(); Mdn = Wt.clone()  # M[i, j]: weight of neighbour j for node i
two = lambda M: (M @ M) * (1 - torch.eye(N, device=dev))
MS = [Mup, Mdn, two(Mup), two(Mdn)]; MSUM = [m.sum(1) for m in MS]


# ---------------- model ----------------
class Layer(nn.Module):  # = 72
    def __init__(s):
        super().__init__(); s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D); s.qkv, s.o = nn.Linear(D, 3 * D), nn.Linear(D, D)
        s.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * D, D)); s.dp = nn.Dropout(0.1)

    def forward(s, x):
        B = x.shape[0]; q, k, v = s.qkv(s.n1(x)).view(B, N, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1 if s.training else 0.0)
        x = x + s.dp(s.o(a.transpose(1, 2).reshape(B, N, D))); return x + s.dp(s.ff(s.n2(x)))


head = lambda i=D: nn.Sequential(nn.LayerNorm(i), nn.Linear(i, D), nn.GELU(), nn.Linear(D, H))
NF = 5


sys.path.insert(0, f'{P}/ext/CPiRi')
from baselines.STID.arch.mlp import MultiLayerPerceptron


class STID(nn.Module):  # official STID (= 85 STIDG without road mixing): embed 32, 3 residual MLP layers, tod/dow embeddings
    def __init__(s, n, node, L=12, emb=32, nd=32, td=32, dd=32, layers=3):
        super().__init__(); s.node = node
        if node: s.node_emb = nn.Parameter(torch.empty(n, nd)); nn.init.xavier_uniform_(s.node_emb)
        s.tid = nn.Parameter(torch.empty(SPD, td)); nn.init.xavier_uniform_(s.tid)
        s.diw = nn.Parameter(torch.empty(7, dd)); nn.init.xavier_uniform_(s.diw)
        s.ts = nn.Conv2d(2 * L, emb, 1); hd = emb + nd * int(node) + td + dd
        s.enc = nn.Sequential(*[MultiLayerPerceptron(hd, hd) for _ in range(layers)]); s.reg = nn.Conv2d(hd, H, 1)

    def forward(s, x, ti, di):  # x (B, L, N, 2) = [value z-scored (0 = missing), time of day]; ti/di (B,) last input step
        Bn, L_, N_, C_ = x.shape; h = [s.ts(x.transpose(1, 2).reshape(Bn, N_, L_ * C_).transpose(1, 2).unsqueeze(-1))]
        if s.node: h.append(s.node_emb.T[None, :, :, None].expand(Bn, -1, -1, -1))
        h += [s.tid[ti][:, :, None, None].expand(-1, -1, N_, 1), s.diw[di][:, :, None, None].expand(-1, -1, N_, 1)]
        return s.reg(s.enc(torch.cat(h, 1)))[..., 0].transpose(1, 2)  # (B, N, H)


from dcrnn import DCRNN, supports_from_adj
sys.path.insert(0, f'{P}/ext/GinAR'); from model1.ginar_arch import GinAR
SUPS = [x.to(dev) for x in supports_from_adj(W)]  # = GinAR 'doubletransition' (P_f^T, P_b^T) of the GW graph
CUR, NB, CLIP, NSKIP = {}, [0], 3.0, [0]
if SELF == 'cpiri':  # pretrained Sundial flow-matching head, frozen (CPiRi never trains it in the frozen stage)
    from baselines.Sundial.arch.modeling_sundial import SundialForPrediction
    from baselines.Sundial.arch.configuration_sundial import SundialConfig
    from safetensors.torch import load_model
    from torch.utils.checkpoint import checkpoint
    _scfg = SundialConfig.from_pretrained(f'{P}/ext/CPiRi/baselines/Sundial/arch'); _sund = SundialForPrediction(_scfg)
    load_model(_sund, f'{P}/ext/CPiRi/baselines/Sundial/ckpt/model.safetensors'); FLOW = _sund.flow_loss.to(dev).requires_grad_(False); del _sund

    def flow_sample(z):  # = 60_cpiri_train.sample: 1 Euler sample with gradient (train) / mean of NS samples (eval)
        if not torch.is_grad_enabled():
            return FLOW.sample(z, NS).mean(1)[:, :H]
        noise = torch.randn(z.shape[0], FLOW.in_channels, device=dev); x = noise; n = FLOW.num_sampling_steps
        for i in range(n):
            tt_ = torch.full((x.shape[0],), i / n, device=dev)
            x = x + (checkpoint(FLOW.net, x, tt_ * 1000, z, use_reentrant=False) - noise) / n
        return x[:, :H]
TODI = torch.as_tensor(np.rint(cal[:, 0] * SPD).astype(int) % SPD, device=dev); DOWI = torch.as_tensor(dow, device=dev)
TODF = torch.as_tensor(cal[:, 0], device=dev)


class Model(nn.Module):
    def __init__(s):
        super().__init__(); s.x, s.c, s.f = nn.Linear(24, D), nn.Linear(10, D), nn.Linear(NF, D)
        if not RAW and SELF != 'cpiri': s.h = nn.Linear(768, D)
        if SELF == 'stid' and FUSE != 'graph': s.stid = STID(N, bool(NODEID))
        s.mtok = nn.Parameter(torch.zeros(D)); s.nid = nn.Parameter(torch.randn(N, D) * 0.02) if NODEID else None
        if SELF == 'tf' and FUSE != 'graph': s.layers = nn.ModuleList([Layer() for _ in range(LAYERS)])
        if FUSE != 'graph' and SELF in ('tf', 'mlp'): s.headA = head()
        if SELF == 'dcrnn': s.dcrnn = DCRNN(in_dim=2)
        if SELF == 'ginar': s.ginar = GinAR(12, N, H, 3, 16, 8, 2, 0.15, [x.to(dev) for x in SUPS])
        if SELF == 'cpiri':
            s.mtok768 = nn.Parameter(torch.zeros(768))
            s.spatial = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=768, nhead=_scfg.num_attention_heads,
                dim_feedforward=_scfg.intermediate_size, batch_first=True, norm_first=True, activation='gelu', dropout=0.3),
                num_layers=4, enable_nested_tensor=False, norm=nn.LayerNorm(768))
        if use_g:
            s.msg = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.GELU()); s.agg = nn.Linear(4 * D, D); s.cov = nn.Linear(4, D)
        if FUSE in ('gate', 'graph'): s.cB = nn.Linear(10, D); s.headB = head()
        if FUSE == 'gate': s.gate = nn.Sequential(nn.Linear(NF + 4, 32), nn.GELU(), nn.Linear(32, H))

    def forward(s, h, t, sm, ctx, td):
        """h (B,N,768) Sundial; sm (B,N,12) step-missing; ctx (B,N) context-missing frac; td (B,N) whole history dropped."""
        sm = sm | td[..., None]; ctx = torch.where(td, 1.0, ctx)
        x = Zt[t[:, None] + off_x].transpose(1, 2).masked_fill(sm, 0.0); m = ((x != 0) & ~sm).float()
        hz = 0.0 if RAW or SELF == 'cpiri' else torch.where(td[..., None], s.mtok.expand(*td.shape, D), s.h(h.float()))
        smf = sm.float(); tail = torch.cumprod(smf.flip(-1), -1).sum(-1) / 12
        f = torch.stack([smf.mean(-1), smf[..., -1], tail, ctx, td.float()], -1)  # (B,N,NF)
        e = hz + s.x(torch.cat([x, m], -1)) + s.c(Ct[t])[:, None] + s.f(f)
        nid = s.nid[None] if s.nid is not None else 0.0
        out = {}
        if use_g:
            a = (1 - smf.mean(-1)) * (1 - td.float())  # neighbour availability
            v = s.msg(e + nid); aggs, covs = [], []
            for M, Ms in zip(MS, MSUM):
                Ma = M[None] * a[:, None, :]; den = Ma.sum(-1)
                aggs.append(torch.bmm(Ma.to(v.dtype), v) / (den[..., None] + 1e-6).to(v.dtype)); covs.append(den / (Ms[None] + 1e-6))
            G = s.agg(torch.cat(aggs, -1)); cov = torch.stack(covs, -1); Gc = G + s.cov(cov)
        if FUSE != 'graph' and SELF == 'stid':  # official STID on the zero-filled masked input (no mask features)
            assert FUSE != 'flat', 'flat fusion not defined for STID'
            xs = torch.stack([x.transpose(1, 2), TODF[t[:, None] + off_x][:, :, None].expand(-1, -1, N)], -1)
            out['A'] = s.stid(xs, TODI[t], DOWI[t])
        elif SELF == 'dcrnn':  # (B,12,N,2) = [z (0 = missing), tod]; scheduled sampling from CUR (training only)
            xs = torch.stack([x.transpose(1, 2), TODF[t[:, None] + off_x][:, :, None].expand(-1, -1, N)], -1)
            out['A'] = s.dcrnn(xs, SUPS, CUR.get('y'), CUR.get('bs', 0))[..., 0].transpose(1, 2)
        elif SELF == 'ginar':  # official in_size 3 = [value, tod, dow]
            tx = t[:, None] + off_x
            xs = torch.stack([x.transpose(1, 2), TODF[tx][:, :, None].expand(-1, -1, N), (DOWI[tx].float() / 7)[:, :, None].expand(-1, -1, N)], -1)
            out['A'] = s.ginar(xs).transpose(1, 2)
        elif SELF == 'cpiri':  # whole-history-dropped channels: learned token + excluded as attention keys (official subset)
            hc = torch.where(td[..., None], s.mtok768.expand(*td.shape, 768), h.float())
            z = s.spatial(hc, src_key_padding_mask=td if bool(td.any()) else None)
            with torch.autocast('cuda', enabled=False):
                out['A'] = flow_sample(z.float().reshape(-1, 768)).reshape(td.shape[0], N, H)
        elif FUSE != 'graph':
            z = e + nid + (Gc if FUSE == 'flat' else 0.0)
            if SELF == 'tf':
                for layer in s.layers: z = layer(z)
            out['A'] = s.headA(z)  # (B,N,H)
        if FUSE in ('gate', 'graph'):
            out['B'] = s.headB(Gc + nid + s.cB(Ct[t])[:, None])
        if FUSE == 'gate':
            gt = torch.sigmoid(s.gate(torch.cat([f, cov], -1))); out['g'] = gt; out['y'] = (1 - gt) * out['A'] + gt * out['B']
        else:
            out['y'] = out['A'] if FUSE != 'graph' else out['B']
        return {k: (v.transpose(1, 2).float() * std + mean if k != 'g' else v.transpose(1, 2).float()) for k, v in out.items()}  # (B,H,N)


model = Model().to(dev)
if SELF == 'dcrnn':  # official DCRNN optimiser (= 82): Adam 1e-2 eps 1e-3, MultiStepLR [20,30,40,50] x0.1, clip 5
    opt = torch.optim.Adam(model.parameters(), lr=0.01, eps=1e-3); sched = torch.optim.lr_scheduler.MultiStepLR(opt, [20, 30, 40, 50], .1)
    ttr_all = np.arange(11, TR - H); CLIP = 5.0
elif SELF == 'ginar':  # official GinAR: Adam 6e-3, lr x0.5 at epochs [1,15,40,70,90], clip 5
    opt = torch.optim.Adam(model.parameters(), lr=0.006); sched = torch.optim.lr_scheduler.MultiStepLR(opt, [1, 15, 40, 70, 90], .5)
    ttr_all = np.arange(11, TR - H); CLIP = 5.0
elif SELF == 'cpiri':  # official CPiRi: Adam 1e-3 wd 1e-5, MultiStepLR [1,10,25,40] x0.5, clip 3
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5); sched = torch.optim.lr_scheduler.MultiStepLR(opt, [1, 10, 25, 40], .5)
elif SELF == 'stid':  # STID's official optimiser (85): Adam 2e-3, wd 1e-4, MultiStepLR [1,50,80] x0.5; trained on every 15-min window
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.MultiStepLR(opt, [1, 50, 80], .5)
    ttr_all = np.arange(11, TR - H)
else:
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
print(f'params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M', flush=True)
target = lambda t: Vt[t[:, None] + off_y]  # (B,H,N)
STRATA = ['clean12', 'gap12', 'down<1h', 'down1-24h', 'down>=1d']


def strata(src, t, sm, td):
    """(B,N) int label of the sensor's state at forecast time t (real masks) / 0-1 obs-miss (random drop)."""
    if src.B is None: return torch.where(td, 2, 0)
    age = src.AGE[t]; lab = torch.where(sm.any(-1), 1, 0)  # thresholds in steps: 1 h = 60/DT, 1 day = 1440/DT
    lab = torch.where(age > 0, 2, lab); lab = torch.where(age > 60 // DT, 3, lab); lab = torch.where(age > SPD, 4, lab)
    return torch.where(td & ~hm[None], 5, lab)  # 5 = extra random drop (EVQ density test): not scored


def evaluate(ws, src, rate=0.0, mseed=0, acc=None, pn=None):
    """accumulates sums into acc (dict) -> returns acc. pn (dict): per-node (sum, count) per stratum and for the profile."""
    model.eval(); acc = acc if acc is not None else {}
    rng = np.random.default_rng([mseed, int(round(rate * 1000))]); TD = torch.as_tensor(rng.random((len(ws), N)) < rate, device=dev)
    with torch.no_grad():
        for b in range(0, len(ws), 16):
            w = ws[b:b + 16]; h, t, sm, ctx = src.get(w); td = TD[b:b + 16] | hm[None]
            with amp(): o = model(h, t, sm, ctx, td)
            y = target(t); ok = y != 0; lab = strata(src, t, sm, td)[:, None, :].expand_as(y)
            seen = ~hm[None, None, :].expand_as(y); pr = Pt[t[:, None] + off_y]
            def add(key, msk, err):
                s_, c_ = acc.get(key, (0.0, 0)); acc[key] = (s_ + err[msk].sum().item(), c_ + int(msk.sum().item()))
            e, ep = (o['y'] - y).abs(), (pr - y).abs()
            add('all', ok & seen, e); add('all|profile', ok & seen, ep)
            for hh, nm in [(0, '15'), (3, '60'), (11, '180')]: add(f'all@{nm}', (ok & seen)[:, hh], e[:, hh])
            for k, nm in enumerate(STRATA):
                mk = ok & seen & (lab == k)
                if mk.any():
                    add(nm, mk, e); add(f'{nm}|profile', mk, ep)
                    if 'g' in o: add(f'{nm}|gate', mk, o['g'])
                    for pth in ('A', 'B'):
                        if pth in o and FUSE == 'gate': add(f'{nm}|path{pth}', mk, (o[pth] - y).abs())
            if HOLDOUT > 0: add('new', ok & ~seen, e); add('new|profile', ok & ~seen, ep)
            if pn is not None:
                for k, nm in enumerate(STRATA):
                    mk = (ok & seen & (lab == k)).float()
                    for key, err in [(nm, e), (f'{nm}|profile', ep)]:
                        s_, c_ = pn.get(key, (0.0, 0.0)); pn[key] = (s_ + (err * mk).sum((0, 1)).cpu().numpy(), c_ + mk.sum((0, 1)).cpu().numpy())
    return acc


fin = lambda acc: {k: v[0] / max(v[1], 1) for k, v in acc.items()} | {f'n|{k}': v[1] for k, v in acc.items() if '|' not in k}

best, t0 = (1e9, None, -1), time.time()
SS_SCALE = 375.0 / max((len(ttr_all) if RAW else len(wtr)) // BS, 1)  # DCRNN teacher-forcing decay per epoch = 82
for ep in range(0 if EVAL_ONLY else EPOCHS):
    model.train(); perm = np.random.permutation(ttr_all if RAW else wtr); ls = []
    for b in range(0, len(perm) - BS + 1, BS):
        w = perm[b:b + BS]; src = clean if np.random.rand() < PCLEAN else trains[np.random.randint(K)]
        h, t, sm, ctx = src.get(w, torch.as_tensor(w, device=dev)) if RAW else src.get(w)
        td = (torch.rand(len(w), N, device=dev) < np.random.uniform(0, RANDMAX)) if np.random.rand() < RANDP else torch.zeros(len(w), N, dtype=torch.bool, device=dev)
        td = td | hm[None]
        y = target(t)
        if SELF == 'dcrnn': CUR['y'] = torch.where(y > 0, (y - mean) / std, 0.0)[..., None]; CUR['bs'] = NB[0] * SS_SCALE; NB[0] += 1
        with amp(): o = model(h, t, sm, ctx, td)
        CUR.clear(); lm = (y != 0) & ~hm[None, None, :]
        loss = (o['y'] - y)[lm].abs().mean()
        if FUSE == 'gate' and AUX > 0: loss = loss + AUX * ((o['A'] - y)[lm].abs().mean() + (o['B'] - y)[lm].abs().mean())
        opt.zero_grad(); loss.backward(); gn = nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        if not (torch.isfinite(loss) and torch.isfinite(gn)):  # skip a non-finite step (counted + reported; 0 for all earlier runs)
            NSKIP[0] += 1; print(f'  non-finite step skipped (ep {ep}, total {NSKIP[0]})', flush=True); opt.zero_grad(); continue
        opt.step(); ls.append(loss.item())
    sched.step(); va = fin(evaluate(wva, trains[0], mseed=999))['all']
    if va < best[0]: best = (va, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
    print(f'ep {ep} train {np.mean(ls):.2f} val(real tr0) {va:.2f} ({time.time() - t0:.0f}s)', flush=True)
if EVAL_ONLY: model.load_state_dict(torch.load(f'{OUT}/{RUN}.pt'))
else: model.load_state_dict(best[1]); torch.save(best[1], f'{OUT}/{RUN}.pt')
del trains
# HOOK=path.py: run an external analysis with this script's globals (model loaded), then exit (used by placement/)
if env('HOOK', ''): exec(open(env('HOOK', '')).read()); sys.exit(0)
res = {'S0': fin(evaluate(wte, clean))}
for r in [0.1, 0.3]:
    acc = {}
    for ms in EVSEEDS: evaluate(wte, clean, rate=r, mseed=ms, acc=acc)
    res[f'S1_{r}'] = fin(acc)
acc, pn, accq = {}, {}, {q: {} for q in EVQ}
for ms in EVSEEDS:
    te = Src(f'{CACHE}_mte{ms}', 'te'); evaluate(wte, te, acc=acc, pn=pn)
    for q in EVQ: evaluate(wte, te, rate=q, mseed=ms, acc=accq[q])
    del te
res['S2'] = fin(acc)
for q in EVQ: res[f'S2_drop{q}'] = fin(accq[q])
if EVAL_ONLY: np.savez(f'{OUT}/{RUN}__pernode.npz', **{f'{k}|sum': v[0] for k, v in pn.items()}, **{f'{k}|n': v[1] for k, v in pn.items()})
for k, v in res.items(): print(k, {a: round(b, 2) for a, b in v.items() if not a.startswith('n|')}, flush=True)
json.dump({'run': RUN, 'cfg': dict(SELF=SELF, FUSE=FUSE, GW=GW, NODEID=NODEID, AUX=AUX, PCLEAN=PCLEAN, RANDP=RANDP, RANDMAX=RANDMAX,
                                   K=K, HOLDOUT=HOLDOUT, HSEED=HSEED, EPOCHS=EPOCHS, D=D, LAYERS=LAYERS, SEED=SEED, DT=DT, EVQ=EVQ),
           'best_val': best[0], 'best_ep': best[2], 'n_skipped_steps': NSKIP[0], 'res': res}, open(f'{OUT}/{RUN}' + ('__eval' if EVAL_ONLY else '') + '.json', 'w'), indent=1)
