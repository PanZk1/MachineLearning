"""Step 6: traffic-wave (LWR) event features on a GO-MO slice, and a test of the METR-LA conclusions
  (a) event ordering gives direction where lagged correlation does not (METR-LA: onset 69-71%, recovery 71-77%);
  (b) keeping congestion onset and recovery separate beats pooling them.
LWR on a link i->j (i upstream): a congestion ONSET is a backward shock -> appears at downstream j first, then i;
a RECOVERY (queue tail receding / demand drop) moves forward -> appears at upstream i first, then j.
Congestion indicator = occupancy (GO-MO urban sensors have no speed). Thresholds are per-sensor percentiles of the
training-period occupancy (absolute % is not comparable across loop sizes) plus absolute 15/25 %.
  onset at t   : occ_t >= hi  after RUN steps with occ < hi
  recovery at t: occ_t <  lo  after RUN steps with occ >= hi
Pair features (training period only, 70% split as DCRNN): co-event rate  ev[i,j] = #{i at t, j at t+l, 1<=l<=K} /
sqrt(n_i n_j), K in {1,2,4} steps (15/30/60 min), plus lag-0 co-events (symmetric).
Usage: 50_wave_events.py SLICE_TAG  -> data/gomo/slice_TAG/wave_bank.npz, results/50_wave_TAG.json"""
import sys, os, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
P = '/home/pzhou27/project/ML_task'; TAG = sys.argv[1]; S = f'{P}/data/gomo/slice_{TAG}'
g = np.load(f'{S}/graph.npz', allow_pickle=True); A = g['A'].astype(bool); N = len(A); off = ~np.eye(N, dtype=bool)
Occ = np.load(f'{S}/occ.npy').astype(np.float64); Fl = np.load(f'{S}/flow.npy').astype(np.float64)
T = len(Occ); TR = int(T * .7); O, F = Occ[:TR], Fl[:TR]; RUN = 2  # 30 min of stable state before an event
ow = np.argwhere(A & ~A.T)  # one-way true edges i->j
print(f'{TAG}: N={N} edges={A.sum()} one-way={len(ow)} train steps={TR}', flush=True)


def run_before(cond):  # cond held for RUN consecutive steps ending at t-1
    return pd.DataFrame(cond.astype(np.int8)).rolling(RUN, min_periods=RUN).sum().shift(1).fillna(0).values == RUN


def lagsum(X, Y, K):  # sum_{l=1..K} X[t]^T Y[t+l]
    return sum(X[:len(X) - l].T @ Y[l:] for l in range(1, K + 1))


def thresholds(kind):
    pos = np.where(O > 0, O, np.nan)
    if kind.startswith('p'):
        hi = np.nanpercentile(pos, float(kind[1:]), axis=0); lo = np.nanpercentile(pos, 50, axis=0)
    else:
        hi = np.full(N, float(kind)); lo = hi * 0.6
    ok = np.isfinite(hi) & (np.sum(O > 0, 0) > 0.3 * TR)
    return np.where(ok, hi, np.inf), np.where(ok, lo, -np.inf)


bank, counts = {}, {}
for kind in ['p90', 'p95', '15', '25']:
    hi, lo = thresholds(kind); high = O >= hi
    on = (high & run_before(~high)).astype(np.float32)
    rc = ((O < lo) & run_before(high)).astype(np.float32)
    mix = np.clip(on + rc, 0, 1)
    counts[kind] = dict(onset_per_sensor_median=float(np.median(on.sum(0))), recovery_per_sensor_median=float(np.median(rc.sum(0))))
    for nm, E in [('on', on), ('rc', rc), ('mix', mix)]:
        n = E.sum(0); norm = np.sqrt(np.outer(n, n)) + 1
        for K in [1, 2, 4]: bank[f'{nm}_{kind}_K{K}'] = (lagsum(E, E, K) / norm).astype(np.float32)
        bank[f'{nm}0_{kind}'] = ((E.T @ E) / norm).astype(np.float32)

# ---- reference (non-event) relations: deseasonalised flow/occupancy, lagged correlation
SPD = 96; tow = np.arange(TR) % (7 * SPD)


def resid_z(X):
    obs = X > 0; prof = np.zeros((7 * SPD, N))
    for h in range(7 * SPD):
        m = tow == h; prof[h] = (X[m] * obs[m]).sum(0) / np.maximum(obs[m].sum(0), 1)
    Z = np.where(obs, X - prof[tow], 0); return (Z - Z.mean(0)) / (Z.std(0) + 1e-6)


Zf, Zo = resid_z(F), resid_z(O)
ref = {'pearson_flow': Zf.T @ Zf / TR, 'pearson_occ': Zo.T @ Zo / TR}
for K in [1, 2, 4]:
    ref[f'lagcorr_flow_K{K}'] = lagsum(Zf, Zf, K) / TR; ref[f'lagcorr_occ_K{K}'] = lagsum(Zo, Zo, K) / TR
np.savez_compressed(f'{S}/wave_bank.npz', **bank, **{k: v.astype(np.float32) for k, v in ref.items()})

# ---- (a) direction accuracy on one-way edges: P(score says i upstream of j) among pairs where it is decided
I, J = ow[:, 0], ow[:, 1]


def dir_acc(M, sign):  # sign=+1: M[i,j]>M[j,i] means i upstream (i leads j); sign=-1: j leads i means i upstream
    d = sign * (M[I, J] - M[J, I]); dec = d != 0
    return dict(acc=float((d > 0).sum() / max(dec.sum(), 1)), coverage=float(dec.mean()))


rows = {}
for k, M in {**bank, **ref}.items():
    if k.startswith(('on0', 'rc0', 'mix0', 'pearson')): continue
    rows[k] = {'upstream_leads': dir_acc(M, +1)}  # raw: does upstream i lead?
print('\n(a) one-way edges: fraction where UPSTREAM sensor leads (0.5 = no direction info; onset expected < .5, recovery > .5)')
for k in sorted(rows):
    r = rows[k]['upstream_leads']; print(f'  {k:22s} upstream leads {r["acc"]:.3f}  coverage {r["coverage"]:.2f}')

# combined antisymmetric W = z(rc_ij - rc_ji) - z(on_ij - on_ji)  (METR-LA step 15)
def zanti(M): D = M - M.T; return D / (np.abs(D[off]).std() + 1e-9)
Wc = {f'W_{kind}_K{K}': zanti(bank[f'rc_{kind}_K{K}']) - zanti(bank[f'on_{kind}_K{K}']) for kind in ['p90', 'p95', '15', '25'] for K in [1, 2, 4]}
for k, M in Wc.items(): rows[k] = {'upstream_leads': dir_acc(M, +1)}

# ---- (b) learned direction classifier, 5-fold grouped by edge: separate onset/recovery bank vs pooled events
rng = np.random.default_rng(0); fold = rng.integers(0, 5, len(ow))
def pairfeat(keys):
    M = bank | ref
    Fij = np.stack([M[k][I, J] for k in keys] + [M[k][J, I] for k in keys], 1)
    Fji = np.stack([M[k][J, I] for k in keys] + [M[k][I, J] for k in keys], 1)
    return Fij, Fji  # ordered features for the true orientation and for the reversed one

def cv_dir(keys):
    a, b = pairfeat(keys); X = np.concatenate([a, b]); y = np.r_[np.ones(len(a)), np.zeros(len(b))]; fo = np.r_[fold, fold]
    p = np.zeros(len(y))
    for f in range(5):
        c = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X[fo != f], y[fo != f])
        p[fo == f] = c.predict_proba(X[fo == f])[:, 1]
    acc = float((p[:len(a)] > p[len(a):]).mean() + 0.5 * (p[:len(a)] == p[len(a):]).mean())
    return dict(pair_acc=acc, auc=float(roc_auc_score(y, p)))

kinds, Ks = ['p90', 'p95', '15', '25'], [1, 2, 4]
sets = {'lagcorr only': [f'lagcorr_{v}_K{K}' for v in ['flow', 'occ'] for K in Ks],
        'pooled events (mix)': [f'mix_{k}_K{K}' for k in kinds for K in Ks],
        'onset only': [f'on_{k}_K{K}' for k in kinds for K in Ks],
        'recovery only': [f'rc_{k}_K{K}' for k in kinds for K in Ks],
        'onset + recovery separate': [f'{e}_{k}_K{K}' for e in ['on', 'rc'] for k in kinds for K in Ks],
        'separate + lagcorr': [f'{e}_{k}_K{K}' for e in ['on', 'rc'] for k in kinds for K in Ks] + [f'lagcorr_{v}_K{K}' for v in ['flow', 'occ'] for K in Ks]}
print('\n(b) learned direction (5-fold by edge, both orientations of each one-way edge)')
learned = {}
for nm, ks in sets.items(): learned[nm] = cv_dir(ks); print(f'  {nm:28s} pair acc {learned[nm]["pair_acc"]:.3f}  AUC {learned[nm]["auc"]:.3f}')

# ---- (c) existence: true edges vs Euclidean-distance-matched non-edges (hard negatives), 5-fold
xy = g['xy']; Eu = np.linalg.norm(xy[:, None] - xy[None], axis=-1); E1 = np.argwhere(A & off); NE = np.argwhere(~A & off)
de, dn = Eu[E1[:, 0], E1[:, 1]], Eu[NE[:, 0], NE[:, 1]]; bins = np.quantile(de, np.linspace(0, 1, 21)); bins[-1] += 1e-6; neg = []
for b in range(20):
    pool = np.where((dn >= bins[b]) & (dn < bins[b + 1]))[0]; m = ((de >= bins[b]) & (de < bins[b + 1])).sum()
    neg += list(rng.choice(pool, min(m, len(pool)), replace=False))
NEs = NE[np.array(neg)]; PR = np.concatenate([E1, NEs]); y = np.r_[np.ones(len(E1)), np.zeros(len(NEs))]
fo = rng.integers(0, 5, len(PR)); allf = bank | ref
def cv_exist(keys):
    X = np.stack([allf[k][PR[:, 0], PR[:, 1]] for k in keys] + [allf[k][PR[:, 1], PR[:, 0]] for k in keys], 1); p = np.zeros(len(y))
    for f in range(5):
        c = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X[fo != f], y[fo != f])
        p[fo == f] = c.predict_proba(X[fo == f])[:, 1]
    return dict(auc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)))
esets = {'pearson flow+occ': ['pearson_flow', 'pearson_occ'],
         'pearson + lagcorr': ['pearson_flow', 'pearson_occ'] + sets['lagcorr only'],
         'pearson + pooled events': ['pearson_flow', 'pearson_occ'] + sets['pooled events (mix)'] + [f'mix0_{k}' for k in kinds],
         'pearson + separate on/rc': ['pearson_flow', 'pearson_occ'] + sets['onset + recovery separate'] + [f'{e}0_{k}' for e in ['on', 'rc'] for k in kinds],
         'all': ['pearson_flow', 'pearson_occ'] + sets['separate + lagcorr'] + [f'{e}0_{k}' for e in ['on', 'rc', 'mix'] for k in kinds]}
print(f'\n(c) existence: {len(E1)} true edges vs {len(NEs)} distance-matched non-edges (base rate {y.mean():.2f})')
exist = {}
for nm, ks in esets.items(): exist[nm] = cv_exist(ks); print(f'  {nm:26s} AUC {exist[nm]["auc"]:.3f}  AUPRC {exist[nm]["auprc"]:.3f}')

lag0 = {k: float(np.mean([bank[f'{e}0_{k}'][A & off].mean() / max(bank[f'{e}_{k}_K1'][A & off].mean(), 1e-9) for e in ['on', 'rc']])) for k in kinds}
print('\nco-events at lag 0 relative to lag 1..15min on true edges (>>1 => waves faster than the 15-min resolution):', {k: round(v, 2) for k, v in lag0.items()})
json.dump(dict(slice=TAG, n_oneway=int(len(ow)), event_counts=counts, direction=rows, learned_direction=learned, existence=exist,
               lag0_over_lag1=lag0), open(f'{P}/results/50_wave_{TAG}.json', 'w'), indent=1)
