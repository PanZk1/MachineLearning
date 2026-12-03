"""Step 1: audit METR-LA speed data + DCRNN adjacency; check proposal's numbers."""
import pandas as pd, numpy as np, pickle, json
import tables
with tables.open_file('data/dl/DCRNN/metr-la.h5') as f:
    v = f.root.df.block0_values[:]; cols = [c.decode() if isinstance(c, bytes) else str(c) for c in f.root.df.axis0[:]]
    tidx = pd.to_datetime(f.root.df.axis1[:])
df = pd.DataFrame(v, index=tidx, columns=cols)
out = {}
out['shape'] = v.shape; out['start'] = str(df.index[0]); out['end'] = str(df.index[-1])
out['nan'] = int(np.isnan(v).sum()); out['zeros'] = int((v == 0).sum()); out['size'] = int(v.size)
with open('ext/DCRNN/data/sensor_graph/adj_mx.pkl', 'rb') as f:
    ids, idmap, A = pickle.load(f, encoding='latin1')
np.save('data/adj_ref.npy', A); np.save('data/speed.npy', v.astype(np.float32))
off = (A > 0) & ~np.eye(207, dtype=bool)
out['adj_pos'] = int((A > 0).sum()); out['self_loops'] = int(np.trace(A > 0)); out['nonself'] = int(off.sum())
out['symmetric'] = bool(np.allclose(A, A.T)); out['ids_match'] = list(map(str, df.columns)) == list(ids)
out['reciprocal_pairs'] = int((off & off.T).sum() // 2)
w = A[off]; out['w_quantiles'] = np.quantile(w, [0, .1, .25, .5, .75, .9, 1]).round(3).tolist()
out['outdeg'] = [int(off.sum(1).min()), float(np.median(off.sum(1))), int(off.sum(1).max())]
out['indeg'] = [int(off.sum(0).min()), float(np.median(off.sum(0))), int(off.sum(0).max())]
out['isolated_nodes_out'] = int((off.sum(1) == 0).sum())
allz = (v == 0).all(1); out['timestamps_all_zero'] = int(allz.sum())
pz = (v == 0).mean(0); out['sensor_zero_frac_max'] = float(pz.max()); out['sensors_zero_gt10pct'] = int((pz > .1).sum())
# zero runs: length distribution (data gaps -> corrupt attention windows)
runs = []
for j in range(207):
    z = np.r_[0, (v[:, j] == 0).astype(int), 0]; d = np.diff(z)
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]; runs += list(e - s)
runs = np.array(runs); out['zero_runs'] = len(runs); out['zero_run_len_q'] = np.quantile(runs, [.5, .9, .99, 1]).tolist()
out['zero_in_runs_ge_288'] = int(runs[runs >= 288].sum())
# fraction of 336-step windows (CPiRi input) containing any zero for a sensor
L = 336; T = len(v); cz = np.r_[np.zeros((1, 207)), np.cumsum(v == 0, 0)]
starts = np.arange(0, T - L, 12); wz = (cz[starts + L] - cz[starts]) > 0
out['frac_336win_sensor_has_zero'] = float(wz.mean()); out['frac_336win_any_sensor_zero'] = float(wz.any(1).mean())
# Distances: is the adj a Gaussian kernel of road distance? sparsity threshold
dist = pd.read_csv('ext/DCRNN/data/sensor_graph/distances_la_2012.csv', dtype={'from': 'str', 'to': 'str'})
ids = list(map(str, ids)); ix = {s: i for i, s in enumerate(ids)}
D = np.full((207, 207), np.inf)
for r in dist.itertuples():
    if r[1] in ix and r[2] in ix: D[ix[r[1]], ix[r[2]]] = r[3]
np.save('data/road_dist.npy', D)
std = D[~np.isinf(D)].std(); K = np.exp(-(D / std) ** 2); K[K < 0.1] = 0
out['kernel_reproduces_adj'] = float(np.abs(K - A).max())
out['road_dist_finite_pairs'] = int((~np.isinf(D)).sum())
print(json.dumps(out, indent=1, default=str))
json.dump(out, open('results/01_data_audit.json', 'w'), indent=1, default=str)
