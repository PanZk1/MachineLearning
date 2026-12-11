"""Select sensors, build the true graph on them, cut the time slice, validate.  -> data/gomo/slice_TAG/
Selection MODE:
  nearest : N arterial, direction-resolved, quality-ok sensors nearest the centre (previous Mac version; no q)
  learned : additionally q >= QMIN and the matched road name does not contradict osm_name; then grow a CONNECTED
            region from the centre over the first-hit graph of all eligible sensors (frontier = closest to centre)
The true graph is recomputed on the kept sensors only, so i->j = first kept sensor downstream.
Env: GOODMIN=0.95 (min monthly good-reading fraction) NAMEFILT=1 (drop sensors whose matched road name contradicts osm_name)
     ROADCLASS=all|hwy|urb (hwy: matched OSM edge is motorway/trunk(+_link); urb: everything else). Default all = old behaviour.
Usage: 33_gomo_slice.py MODE N TAG [YEAR=2024 M0=3 M1=5 QMIN=0.8 lon lat]"""
import sys, os, json, pickle, numpy as np, pandas as pd, pyarrow.dataset as ds
from gomo_common import *
from gomo_graph import first_hit, kernel_weights

MODE, N, TAG = sys.argv[1], int(sys.argv[2]), sys.argv[3]
YEAR, M0, M1 = (int(x) for x in (sys.argv[4:7] if len(sys.argv) > 6 else (2024, 3, 5)))
QMIN = float(sys.argv[7]) if len(sys.argv) > 7 else 0.8
lon0, lat0 = (float(sys.argv[8]), float(sys.argv[9])) if len(sys.argv) > 9 else (-3.7038, 40.4168)  # Puerta del Sol
out = f'{P}/data/gomo/slice_{TAG}'; os.makedirs(out, exist_ok=True)
R, E, geom = load_rng(); S = load_sensors()
M = dict(np.load(f'{P}/data/gomo/match.npz', allow_pickle=True)); assert (M['ids'] == S.id.values).all()
Q = np.load(f'{P}/results/30_quality_{YEAR}.npz'); assert (Q['ids'] == S.id.values).all()
r_km = np.hypot((S.longitude - lon0) * np.cos(np.radians(lat0)), S.latitude - lat0).values * 111.32
r_km = np.where(np.isnan(r_km), 1e9, r_km)
GOODMIN, NAMEFILT = float(os.environ.get('GOODMIN', .95)), int(os.environ.get('NAMEFILT', 1))
ok_q = Q['good'][:, M0 - 1:M1].min(1) >= GOODMIN
ok_g = M['main'] & np.isin(M['how'], ['oneway', 'token', 'righthand'])
ROADCLASS = os.environ.get('ROADCLASS', 'all')
if ROADCLASS != 'all':
    hwc = pd.read_csv(f'{P}/data/gomo/sensor_to_rng.csv').set_index('sensor_id').reindex(S.id.values)['highway'].astype(str).values
    is_hwy = np.isin(hwc, ['motorway', 'motorway_link', 'trunk', 'trunk_link'])
    ok_g = ok_g & (is_hwy if ROADCLASS == 'hwy' else ~is_hwy)
if MODE == 'nearest':
    elig = np.where(ok_q & ok_g)[0]; keep = elig[np.argsort(r_km[elig])[:N]]
else:
    elig = np.where(ok_q & ok_g & (M['q'] >= QMIN) & ((M['name_ok'] != 0) | (not NAMEFILT)))[0]
    Ae, _ = first_hit(elig, M, E, geom); U = Ae | Ae.T
    start = int(np.argmin(r_km[elig])); inreg = {start}; front = set(np.where(U[start])[0])
    while len(inreg) < N and front:
        b = min(front, key=lambda x: r_km[elig[x]]); inreg.add(b); front |= set(np.where(U[b])[0]); front -= inreg
    keep = elig[sorted(inreg)]
keep = keep[np.argsort(S.id.values[keep])]; ids = S.id.values[keep]; N = len(keep)
A, D = first_hit(keep, M, E, geom); W, sig = kernel_weights(A, D)
print(f'[{MODE}] eligible {len(elig)} (quality {ok_q.sum()}, arterial+direction {ok_g.sum()}); kept {N} '
      f'within {r_km[keep].max():.2f} km; mean q {M["q"][keep].mean():.3f}; q<0.8: {(M["q"][keep] < .8).mean():.3f}', flush=True)

# ---- time slice, filtered inside the parquet scan
t0 = (pd.Timestamp(f'{YEAR}-{M0:02d}-01') - pd.Timestamp(f'{YEAR}-01-01')) // pd.Timedelta('15min')
t1 = (pd.Timestamp(f'{YEAR}-{M1:02d}-01') + pd.offsets.MonthBegin(1) - pd.Timestamp(f'{YEAR}-01-01')) // pd.Timedelta('15min')
tb = ds.dataset(f'{P}/data/gomo/traffic_{YEAR}.parquet').to_table(
    filter=(ds.field('t') >= t0) & (ds.field('t') < t1) & ds.field('sensor').isin(ids.tolist()))
d = tb.to_pandas(); T = int(t1 - t0); col = {s: k for k, s in enumerate(ids)}
r, c = d.t.values - t0, d.sensor.map(col).values
good = (d.err.values == 0) & ((d.interp.values & 4) == 0) & (d.flow.values >= 0)
X = {}
for v in ['flow', 'occ']:
    Mx = np.zeros((T, N), np.float32); Mx[r[good], c[good]] = d[v].values[good]; X[v] = Mx; np.save(f'{out}/{v}.npy', Mx)
# baseline graph: GO-MO's own routes graph (Gaussian kernel of route distance) restricted to the kept sensors
G = pickle.load(open(f'{P}/data/gomo/raw/routes-graph.pkl', 'rb')); Wr = np.zeros((N, N), np.float32)
for a, b, x in G.edges(data=True):
    if int(a) in col and int(b) in col and int(a) != int(b): Wr[col[int(a)], col[int(b)]] = max(Wr[col[int(a)], col[int(b)]], x['weight'])
xy = np.stack([S.utm_x.values[keep], S.utm_y.values[keep]], 1)
np.savez(f'{out}/graph.npz', ids=ids, A=A, D=D, W=W, W_routes=Wr, xy=xy, q=M['q'][keep], how=M['how'][keep])
np.save(f'{out}/W_true.npy', W); np.save(f'{out}/W_routes.npy', Wr); np.save(f'{out}/W_identity.npy', np.zeros_like(W))

# ---- validation
F = X['flow']; Eu = np.linalg.norm(xy[:, None] - xy[None], axis=-1); np.fill_diagonal(Eu, np.inf)
off = ~np.eye(N, dtype=bool); ne = int(A.sum())
k = max(int(round(ne / N)), 1); knn = np.zeros_like(A)
knn[np.repeat(np.arange(N), k), np.argsort(Eu, 1)[:, :k].ravel()] = True
ball = Eu <= np.sort(Eu[off])[ne - 1]
jac = lambda X_, Y_: float((X_ & Y_).sum() / (X_ | Y_).sum())
TR = int(T * .7); spd = 96; tow = np.arange(T) % (7 * spd)
obs = F > 0; prof = np.zeros((7 * spd, N))
for h in range(7 * spd):
    m = (tow[:TR] == h); prof[h] = np.where(obs[:TR][m].any(0), (F[:TR][m] * obs[:TR][m]).sum(0) / np.maximum(obs[:TR][m].sum(0), 1), 0)
Z = np.where(obs, F - prof[tow], 0)[:TR]; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6); Cm = Z.T @ Z / len(Z)
de, dn = Eu[A], Eu[(~A) & off]; bins = np.quantile(de, np.linspace(0, 1, 11)); cn = Cm[(~A) & off]
lift = np.mean([Cm[A][(de >= bins[i]) & (de <= bins[i + 1])].mean() - cn[(dn >= bins[i]) & (dn <= bins[i + 1])].mean()
                for i in range(10)])
C1 = Z[:-1].T @ Z[1:] / (len(Z) - 1)  # C1[i,j] = corr(z_i(t), z_j(t+1))
up = float((C1[A] > C1.T[A]).mean())
rep = {'mode': MODE, 'N': N, 'qmin': QMIN, 'goodmin': GOODMIN, 'namefilt': NAMEFILT, 'eligible': int(len(elig)),
       'sensors_per_km2': N / (np.pi * float(r_km[keep].max()) ** 2), 'T': T, 'radius_km': float(r_km[keep].max()), 'mean_q': float(M['q'][keep].mean()),
       'frac_q_below_0.8': float((M['q'][keep] < .8).mean()), 'flow_zero_or_missing': float(1 - obs.mean()),
       'edges': ne, 'density': ne / (N * (N - 1)), 'reciprocal': float((A & A.T).sum() / max(ne, 1)),
       'outdeg_pct_5_50_95': np.percentile(A.sum(1), [5, 50, 95]).tolist(), 'sinks': int((A.sum(1) == 0).sum()),
       'sources': int((A.sum(0) == 0).sum()), 'isolated': int(((A.sum(1) + A.sum(0)) == 0).sum()),
       'edge_m_median': float(np.median(D[A])), 'sigma_m': sig,
       'jaccard_true_vs_kNN_euclid': jac(A, knn), 'jaccard_true_vs_ball_euclid': jac(A, ball),
       'jaccard_true_vs_GOMO_routes_kernel': jac(A, Wr > 0), 'GOMO_routes_density': float((Wr > 0)[off].mean()),
       'corr_true_edges': float(Cm[A].mean()), 'corr_lift_vs_dist_matched_nonedges': float(lift),
       'upstream_leads_frac_lag1': up}
json.dump(rep, open(f'{out}/validation.json', 'w'), indent=1)
json.dump({'year': YEAR, 'm0': M0, 'm1': M1, 'mode': MODE, 'N': N, 'qmin': QMIN, 'goodmin': GOODMIN, 'namefilt': NAMEFILT, 'roadclass': ROADCLASS}, open(f'{out}/meta.json', 'w'))
for kk, vv in rep.items(): print(f'  {kk:38s} {vv}')
