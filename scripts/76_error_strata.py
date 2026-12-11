"""Error stratification of the broken-sensor reconstruction ablation (72 TARGET=recon, per-node npz from 73_recon.sh).
Question: does the road graph help exactly where straight-line geometry is AMBIGUOUS (near but not connected)?
Per masked sensor i (mask rate RATE, clean graph, all variants share the same masks), node-weighted MAE averaged over seeds.
Ambiguity strata (from geometry + true graph + OSM travel direction; no traffic data):
  purity5     fraction of the 5 Euclidean-nearest sensors within <=2 undirected hops of i (low = geometry misleads)
  confnear    some sensor < 250 m away is > 3 hops away / unreachable (e.g. parallel road, other side of a junction)
  opptwin     some sensor < 150 m away travels the opposite direction (other carriageway)
  dens500     number of sensors within 500 m
Pairs: geo - graph (positive = graph helps), data - all, geo - graphonly, graph - graph_aug, geo_id - graph_id.
Reliability: split-seed correlation of the per-node difference (is the per-node gain signal or seed noise?).
Usage: 76_error_strata.py [TAG] [RATE] -> results/76_error_strata_TAG.json"""
import sys, json, glob, re, pickle, numpy as np, pandas as pd
from collections import defaultdict
from scipy.sparse.csgraph import shortest_path
P = '/home/pzhou27/project/ML_task'; TAG = sys.argv[1] if len(sys.argv) > 1 else 'h1_c500_dense'
RATE = sys.argv[2] if len(sys.argv) > 2 else '0.3'; R = f'{P}/results/cpiri_graph'; rng = np.random.default_rng(0)

# ---------- per-node errors ----------
pern = defaultdict(dict)
for f in glob.glob(f'{R}/{TAG}__recon_*__s[0-9]__pernode.npz'):
    v, s = re.match(rf'.*/{TAG}__recon_(.+)__s(\d)__pernode.npz', f).groups(); z = np.load(f)
    k = f'{RATE}|clean' if f'{RATE}|clean' in z else f'{RATE}|nograph'
    pern[v][int(s)] = (z[k], z[f'n|{k}'])
ERR = {v: np.stack([d[k][0] for k in sorted(d)]) for v, d in pern.items()}  # (seeds sorted by seed id, N)
assert len({tuple(sorted(d)) for d in pern.values()}) == 1, 'variants have different seed sets'
CNT = pern['geo'][0][1]; ok = CNT > 0
print(f'[{TAG}] rate {RATE}: variants {sorted(ERR)}; nodes with masked entries {ok.sum()}')

# ---------- strata ----------
g = np.load(f'{P}/data/gomo/slice_{TAG}/graph.npz', allow_pickle=True); A = g['A']; xy = g['xy']; N = len(A)
E = np.linalg.norm(xy[None] - xy[:, None], axis=-1); np.fill_diagonal(E, np.inf)
hop = shortest_path((A | A.T).astype(float), unweighted=True, directed=False)
nn5 = np.argsort(E, 1)[:, :5]; purity5 = (hop[np.arange(N)[:, None], nn5] <= 2).mean(1)
confnear = ((E < 250) & (hop > 3)).any(1)
M = pd.read_csv(f'{P}/data/gomo/sensor_to_rng.csv').set_index('sensor_id').reindex(g['ids'])
Rg = pickle.load(open(f'{P}/data/gomo/raw/road-network-graph.pkl', 'rb')); nd = Rg.nodes
vec = np.array([[nd[v]['x'] - nd[u]['x'], nd[v]['y'] - nd[u]['y']] for u, v in zip(M.u, M.v)])
brg = np.degrees(np.arctan2(vec[:, 0], vec[:, 1]))
ad = np.abs((brg[:, None] - brg[None] + 180) % 360 - 180)
opptwin = ((E < 150) & (ad > 135)).any(1); dens = (E < 500).sum(1)
o, i_ = A.sum(1), A.sum(0); deg = o + i_
flow = np.load(f'{P}/data/gomo/slice_{TAG}/flow.npy', mmap_mode='r'); mflow = np.array([c[c > 0].mean() for c in np.asarray(flow).T])
hw = M.highway.astype(str).values
S = {'purity5 <0.4': purity5 < 0.4, 'purity5 0.4-0.8': (purity5 >= 0.4) & (purity5 < 0.8), 'purity5 >=0.8': purity5 >= 0.8,
     'confnear yes': confnear, 'confnear no': ~confnear, 'opptwin yes': opptwin, 'opptwin no': ~opptwin,
     'dens500 <=3': dens <= 3, 'dens500 4-7': (dens >= 4) & (dens <= 7), 'dens500 >=8': dens >= 8,
     'isolated (deg 0)': deg == 0, 'boundary': ((o == 0) ^ (i_ == 0)), 'pass-through': (o == 1) & (i_ == 1),
     'junction': ((o >= 2) | (i_ >= 2)) & (o > 0) & (i_ > 0),
     'motorway/trunk': np.isin(hw, ['motorway', 'motorway_link', 'trunk', 'trunk_link']),
     'primary': np.isin(hw, ['primary', 'primary_link']), 'sec/tert': np.isin(hw, ['secondary', 'secondary_link', 'tertiary', 'tertiary_link']),
     'oneway': M.oneway.values.astype(bool), 'twoway': ~M.oneway.values.astype(bool), 'all': np.ones(N, bool)}
S['AMBIGUOUS (purity<0.4 | confnear | opptwin)'] = (purity5 < 0.4) | confnear | opptwin
S['CLEAN geometry (complement)'] = ~S['AMBIGUOUS (purity<0.4 | confnear | opptwin)']

PAIRS = [('geo', 'graph'), ('geo', 'graphonly'), ('data', 'all'), ('geo', 'all'), ('geo_id', 'graph_id'), ('graph', 'graph_aug'), ('geo', 'graph_aug')]
PAIRS = [p for p in PAIRS if p[0] in ERR and p[1] in ERR]


def boot(x, B=2000):
    if len(x) < 2: return (np.nan, np.nan)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]); return tuple(np.percentile(m, [2.5, 97.5]))


out = {'tag': TAG, 'rate': RATE, 'n_nodes': int(ok.sum()), 'strata': {}, 'reliability': {}, 'corr': {}}
print('\nreliability: corr over nodes of per-node gain, seed a vs seed b (signal if >> 0)')
for a, b in PAIRS:
    d = ERR[a] - ERR[b]; s = min(len(ERR[a]), len(ERR[b])); rs = []
    for x in range(s):
        for y in range(x + 1, s): rs.append(np.corrcoef(d[x][ok], d[y][ok])[0, 1])
    out['reliability'][f'{a}-{b}'] = float(np.mean(rs)); print(f'  {a:>7s}-{b:<10s} r={np.mean(rs):.2f}')

print(f'\nper-node gain  mean[{{A}} - {{B}}] veh/h (positive = B better), 95% bootstrap CI over nodes; rel = gain / node mean flow (%)')
hdr = f'{"stratum":44s} {"n":>4s}' + ''.join(f' {a + "-" + b:>24s}' for a, b in PAIRS); print(hdr)
for name, m in S.items():
    m = m & ok; row = {'n': int(m.sum())}; cells = []
    for a, b in PAIRS:
        d = (ERR[a].mean(0) - ERR[b].mean(0))[m]; lo, hi = boot(d)
        row[f'{a}-{b}'] = dict(mean=float(d.mean()) if len(d) else np.nan, lo=float(lo), hi=float(hi),
                               rel=float(100 * np.mean(d / mflow[m])) if len(d) else np.nan,
                               mae_a=float(ERR[a].mean(0)[m].mean()) if len(d) else np.nan, mae_b=float(ERR[b].mean(0)[m].mean()) if len(d) else np.nan)
        star = '*' if (lo > 0 or hi < 0) else ' '
        cells.append(f'{d.mean():6.2f} [{lo:5.1f},{hi:5.1f}]{star}{row[f"{a}-{b}"]["rel"]:4.1f}%' if len(d) else ' ' * 24)
    out['strata'][name] = row; print(f'{name:44s} {m.sum():4d} ' + ' '.join(cells))

print('\nSpearman corr of per-node gain with node descriptors (all nodes)')
from scipy.stats import spearmanr
desc = {'purity5': purity5, 'dens500': dens, 'deg': deg, 'mean_flow': mflow, 'confnear': confnear * 1.0, 'opptwin': opptwin * 1.0}
for a, b in PAIRS:
    d = ERR[a].mean(0) - ERR[b].mean(0); r = {k: spearmanr(d[ok], x[ok]) for k, x in desc.items()}
    out['corr'][f'{a}-{b}'] = {k: [float(v.statistic), float(v.pvalue)] for k, v in r.items()}
    print(f'  {a:>7s}-{b:<10s} ' + '  '.join(f'{k}={v.statistic:+.2f}{"*" if v.pvalue < .01 else " "}' for k, v in r.items()))
out['node'] = dict(purity5=purity5.tolist(), confnear=confnear.tolist(), opptwin=opptwin.tolist(), dens500=dens.tolist())
json.dump(out, open(f'{P}/results/76_error_strata_{TAG}.json', 'w'), indent=1)
