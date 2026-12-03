"""Realistic (structured) graph errors on the main slice, produced by the failure modes of a real sensor->road matching
pipeline instead of uniformly random edge edits (answers threat-to-validity #3 / gap 7: 'graph errors are simulated').
Every error graph is rebuilt with the SAME first-hit contraction (gomo_graph.first_hit) from an altered match, so errors
propagate through the topology the way they would in practice (one mis-snapped sensor rewires all its neighbours).
Kept sensors are those of slice h1_c500_dense; only their snapping changes.
  nearest        naive pipeline: every sensor snapped to the geometrically nearest arterial directed edge; on two-way roads
                 the two directed edges are equidistant -> direction is whatever the tie-break gives (no direction logic)
  opp:P          wrong carriageway: P of the sensors that have an opposite-direction candidate (twin edge or the other
                 carriageway of a dual road, same name, heading differs > 120 deg, within 30 m) are moved to it; the
                 LOWEST-confidence sensors (matcher q) are moved first -> errors sit where a real matcher is unsure
  road2:P        wrong road: P of the sensors that have a runner-up arterial road (different road, within 30 m) are moved
                 to it (direction closest to the original heading), lowest q first
  stale:P        outdated map: P of the arterial OSM segments inside the slice's bounding box that carry no sensor are
                 removed (closed / not yet mapped roads) and the graph is recontracted
  randmatch_X    size-matched random control for error graph X: delete the same number of true edges uniformly and add
                 the same number of false edges, distance-matched (as gomo_corrupt 'adddist')
Writes data/gomo/slice_h1_c500_dense/W_err_<name>.npy (binary, same convention as 82: W>0) + results/93_real_errors.json
Usage: 93_real_errors.py  (CPU, avoid node7)"""
import json, collections, numpy as np
from shapely.geometry import Point
from shapely import STRtree
from gomo_common import *
from gomo_graph import first_hit

TAG = 'h1_c500_dense'; SL = f'{P}/data/gomo/slice_{TAG}'; SNAP = 30.0
R, E, geom = load_rng(); S = load_sensors(); M = dict(np.load(f'{P}/data/gomo/match.npz', allow_pickle=True))
g = np.load(f'{SL}/graph.npz', allow_pickle=True); ids = g['ids']; A0 = g['A'].astype(bool); N = len(ids)
row = {s: r for r, s in enumerate(S.id.values)}; keep = np.array([row[s] for s in ids])
A_chk, _ = first_hit(keep, M, E, geom); assert (A_chk == A0).all(), 'first_hit does not reproduce the slice graph'
main = E.main.values; tree = STRtree(geom); pts = [Point(S.utm_x.values[p], S.utm_y.values[p]) for p in keep]
rng = np.random.default_rng(0)


def head(e, pt):
    return bearing(tangent(geom[e], geom[e].project(pt)))


# candidate directed main edges within SNAP m of every kept sensor
cand = collections.defaultdict(list)
pi, ei = tree.query(pts, predicate='dwithin', distance=SNAP)
for a, e in zip(pi, ei):
    if main[e]: cand[a].append(e)
q = M['q'][keep]; cur = M['snap_e'][keep]


def with_snaps(new_e):
    Mx = {k: v.copy() for k, v in M.items()}
    for a, e in new_e.items():
        p = keep[a]; Mx['snap_e'][p] = e; Mx['snap_s'][p] = geom[e].project(pts[a])
    return Mx


def build(Mx, Ex=E):
    A, _ = first_hit(keep, Mx, Ex, geom); return A


def diff(A):
    return dict(edges=int(A.sum()), removed=int((A0 & ~A).sum()), added=int((A & ~A0).sum()),
                reversed=int((A0 & ~A & A.T & ~A0.T).sum()), jaccard=float((A & A0).sum() / (A | A0).sum()))


G, info = {}, {}
# --- nearest
ne = {}
for a in range(N):
    if cand[a]: ne[a] = min(cand[a], key=lambda e: (geom[e].distance(pts[a]), e))
G['nearest'] = build(with_snaps(ne)); info['nearest'] = dict(moved=int(sum(ne[a] != cur[a] for a in ne)))
# --- opposite carriageway / runner-up road candidates
opp, alt = {}, {}
for a in range(N):
    e0 = cur[a]; h0 = head(e0, pts[a]); n0 = set(E.names[e0]); und0 = frozenset((E.u[e0], E.v[e0]))
    o = [e for e in cand[a] if e != e0 and angdiff(head(e, pts[a]), h0) > 120
         and (frozenset((E.u[e], E.v[e])) == und0 or (n0 and n0 & set(E.names[e])))]
    if o: opp[a] = min(o, key=lambda e: geom[e].distance(pts[a]))
    r2 = [e for e in cand[a] if frozenset((E.u[e], E.v[e])) != und0 and not (n0 and n0 & set(E.names[e]))]
    if r2:
        best = min(r2, key=lambda e: (geom[e].distance(pts[a]), angdiff(head(e, pts[a]), h0)))
        und = frozenset((E.u[best], E.v[best]))
        same = [e for e in r2 if frozenset((E.u[e], E.v[e])) == und]
        alt[a] = min(same, key=lambda e: angdiff(head(e, pts[a]), h0))
info['n_with_opposite_candidate'] = len(opp); info['n_with_runnerup_road'] = len(alt)


def by_conf(pool, p):  # lowest matcher confidence first, random tie-break
    pool = np.array(sorted(pool)); o = np.lexsort((rng.random(len(pool)), q[pool])); return pool[o[:int(round(p * len(pool)))]]


for p in [0.1, 0.25, 0.5, 1.0]:
    sel = by_conf(list(opp), p); G[f'opp{int(p * 100)}'] = build(with_snaps({a: opp[a] for a in sel}))
    sel = by_conf(list(alt), p); G[f'road2{int(p * 100)}'] = build(with_snaps({a: alt[a] for a in sel}))
# --- stale map
xy = g['xy']; bb = (xy[:, 0].min() - 500, xy[:, 0].max() + 500, xy[:, 1].min() - 500, xy[:, 1].max() + 500)
mid = np.array([[gm.interpolate(.5, normalized=True).x, gm.interpolate(.5, normalized=True).y] for gm in geom])
sensor_e = set(cur.tolist())
pool = np.where(main & (mid[:, 0] > bb[0]) & (mid[:, 0] < bb[1]) & (mid[:, 1] > bb[2]) & (mid[:, 1] < bb[3])
                & ~np.isin(np.arange(len(E)), list(sensor_e)))[0]
info['stale_pool_segments'] = int(len(pool))
for p in [0.05, 0.1, 0.2]:
    drop = rng.choice(pool, int(round(p * len(pool))), replace=False); Ex = E.copy(); mm = Ex.main.values.copy(); mm[drop] = False; Ex['main'] = mm
    G[f'stale{int(p * 100)}'] = build(M, Ex)
# --- size-matched random controls
Eu = np.linalg.norm(xy[:, None] - xy[None], axis=-1); off = ~np.eye(N, dtype=bool)
for name in list(G):
    d = diff(G[name]); A = A0.copy(); te = np.argwhere(A0)
    rem = te[rng.choice(len(te), min(d['removed'], len(te)), replace=False)]; A[rem[:, 0], rem[:, 1]] = False
    non = np.argwhere(~A0 & off); de = Eu[te[:, 0], te[:, 1]]; dn = Eu[non[:, 0], non[:, 1]]
    bins = np.quantile(de, np.linspace(0, 1, 21)); bins[-1] += 1e-6; per = np.diff(np.linspace(0, d['added'], 21).round().astype(int)); add = []
    for b in range(20):
        pl = np.where((dn >= bins[b]) & (dn < bins[b + 1]))[0]; add += list(rng.choice(pl, min(per[b], len(pl)), replace=False))
    add = non[np.array(add, int)]; A[add[:, 0], add[:, 1]] = True; G[f'randmatch_{name}'] = A
out = {'info': info, 'true': diff(A0)}
for name, A in G.items():
    np.save(f'{SL}/W_err_{name}.npy', A.astype(np.float32)); out[name] = diff(A)
    print(f'{name:22s}', out[name], flush=True)
json.dump(out, open(f'{P}/results/93_real_errors.json', 'w'), indent=1)
print(json.dumps(info))
