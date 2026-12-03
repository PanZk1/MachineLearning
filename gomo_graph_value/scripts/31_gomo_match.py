"""Learned sensor -> directed OSM road-segment matcher (layer 1: geometry + metadata only, NO traffic data, so the
ground-truth graph built from it cannot be biased toward data-driven repair methods).

Stage A (which road): candidates = undirected road pieces within SNAP m of the sensor. Pointwise GBDT on
  geometry/metadata features; weak label = road name equals GO-MO's own `osm_name` for the sensor (name never used
  as a feature). 5-fold GroupKFold by sensor -> honest out-of-fold top-1 accuracy vs nearest-edge baselines.
Stage B (which direction, on two-way roads): label from the direction token in the sensor name (N-S, O-E, ...),
  features = signed offset from the centreline, offset relative to a paired detector on the same road, metadata.
  Baseline = right-hand-traffic rule.
Final match: name prior (if a candidate carries the osm_name, pick the best-scoring of those) + token direction if
  present, else model. Confidence q = q_road * q_dir from the out-of-fold models.
Usage: 31_gomo_match.py  ->  data/gomo/match.npz, data/gomo/sensor_to_rng.csv, results/31_match_report.json"""
import json, collections, numpy as np, pandas as pd
from shapely.geometry import Point
from shapely import STRtree
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import GroupKFold
from gomo_common import *

SNAP, PAIR_M = 30.0, 60.0
R, E, geom = load_rng(); S = load_sensors(); n_s = len(S)
tree = STRtree(geom)
pts = [Point(x, y) for x, y in zip(S.utm_x, S.utm_y)]
pi, ei = tree.query(pts, predicate='dwithin', distance=SNAP)
near = collections.defaultdict(list)
for p, e in zip(pi, ei): near[p].append(e)
uv2e = {(E.u[e], E.v[e]): e for e in range(len(E))}
etype = S.element_type.map({'URB': 0, 'M30': 1}).fillna(2).values

# ---------------- Stage A: road candidates
rows = []
for p in range(n_s):
    es = near.get(p, [])
    if not es: continue
    roads = collections.OrderedDict()
    for e in es:
        key = frozenset((E.u[e], E.v[e])); roads.setdefault(key, []).append(e)
    dists = {e: geom[e].distance(pts[p]) for e in es}; dmin = min(dists.values())
    tb = BEAR.get(S.token[p])
    order = sorted(roads, key=lambda k: min(dists[e] for e in roads[k]))
    for rank, key in enumerate(order):
        es_r = roads[key]; e = min(es_r, key=lambda x: dists[x]); g = geom[e]
        s = g.project(pts[p]); L = g.length
        ang = np.nan
        if tb is not None:
            bs = [bearing(tangent(geom[x], geom[x].project(pts[p]))) for x in es_r]
            if len(es_r) == 1 and not E.oneway[e]: bs += [(bs[0] + 180) % 360]
            ang = min(angdiff(b, tb) for b in bs)
        rows.append(dict(p=p, e=e, edges=es_r, dist=dists[e], gap=dists[e] - dmin, rank=rank, ncand=len(roads),
                         hw_rank=E.hw_rank[e], main=E.main[e], tunnel=E.tunnel[e], bridge=E.bridge[e],
                         roundabout=E.roundabout[e], oneway=E.oneway[e], lanes=E.lanes[e],
                         lanes_diff=abs(E.lanes[e] - S.lanes[p]), maxspeed=E.maxspeed[e],
                         speed_diff=abs(E.maxspeed[e] - S.max_speed[p]), m30=E.m30[e], etype=etype[p],
                         s_lanes=S.lanes[p], s_speed=S.max_speed[p], tok_ang=ang,
                         end_dist=min(s, L - s), seg_len=L,
                         y=(S.osm_norm[p] is not None) and (S.osm_norm[p] in E.names[e])))
C = pd.DataFrame(rows)
FA = ['dist', 'gap', 'rank', 'ncand', 'hw_rank', 'main', 'tunnel', 'bridge', 'roundabout', 'oneway', 'lanes',
      'lanes_diff', 'maxspeed', 'speed_diff', 'm30', 'etype', 's_lanes', 's_speed', 'tok_ang', 'end_dist', 'seg_len']
FA_GEO = ['dist', 'gap', 'rank', 'ncand', 'hw_rank', 'main', 'tunnel', 'bridge', 'roundabout', 'oneway', 'tok_ang',
          'end_dist', 'seg_len', 'etype']
lab_s = C.groupby('p').y.any(); lab_s = set(lab_s[lab_s].index)  # sensors whose osm_name is among candidates
C['lab'] = C.p.isin(lab_s)


def oof(feats, seed=0):
    """out-of-fold candidate scores on labelled sensors; unlabelled sensors scored by a model fit on all labelled."""
    sc = np.full(len(C), np.nan); L = C[C.lab]
    for tr, te in GroupKFold(5).split(L, groups=L.p):
        m = HGB(max_iter=300, learning_rate=0.05, random_state=seed).fit(L.iloc[tr][feats].astype(float), L.iloc[tr].y)
        sc[L.index[te]] = m.predict_proba(L.iloc[te][feats].astype(float))[:, 1]
    m = HGB(max_iter=300, learning_rate=0.05, random_state=seed).fit(L[feats].astype(float), L.y)
    U = C[~C.lab]; sc[U.index] = m.predict_proba(U[feats].astype(float))[:, 1]
    return sc


def top1_acc(score):
    d = C[C.lab].assign(s=score[C.lab.values]); pick = d.loc[d.groupby('p').s.idxmax()]
    return float(pick.y.mean())


rep = {'sensors': n_s, 'with_candidates': int(C.p.nunique()), 'labelled_sensors': len(lab_s)}
rep['A_top1_nearest'] = top1_acc(-C.dist.values)
rep['A_top1_nearest_arterial'] = top1_acc(-(C.dist.values + 1000 * (~C.main.values)))
sc_geo = oof(FA_GEO); rep['A_top1_gbdt_geometry'] = top1_acc(sc_geo)
sc = oof(FA); rep['A_top1_gbdt_geometry+metadata'] = top1_acc(sc)
C['score'] = sc
C['share'] = C.score / C.groupby('p').score.transform('sum')
C['road_id'] = [tuple(E.names[e]) if E.names[e] else ('#', e) for e in C.e]  # same named road = same road
C['q_road'] = C.groupby(['p', 'road_id']).share.transform('sum')  # P(this is the right road)
print(json.dumps(rep, indent=1), flush=True)

# final road choice: name prior first, then model score
C['pick_key'] = C.y.astype(int) * 10 + C.score
choice = C.loc[C.groupby('p').pick_key.idxmax()].set_index('p')

# ---------------- Stage B: direction on two-way roads
road_of = {p: frozenset((E.u[r.e], E.v[r.e])) for p, r in choice.iterrows()}
rowsB = []
for p, r in choice.iterrows():
    e = r.e; u, v = E.u[e], E.v[e]
    twin = uv2e.get((v, u))
    if twin is None: continue  # one-way piece: direction is fixed
    # canonical A = the direction the sensor is on the RIGHT of (right-hand rule); label = rule is correct
    out = []
    for x in (e, twin):
        g = geom[x]; s = g.project(pts[p]); t = tangent(g, s); q = g.interpolate(s)
        side = t[0] * (pts[p].y - q.y) - t[1] * (pts[p].x - q.x)  # >0: left of travel direction
        out.append((x, side, t, s))
    A = min(out, key=lambda o: o[1]); B = [o for o in out if o is not A][0]
    rowsB.append(dict(p=p, eA=A[0], eB=B[0], sideA=A[1], abs_side=abs(A[1]), tA=A[2], dist=r.dist,
                      hw_rank=r.hw_rank, lanes=r.lanes, etype=r.etype, s_lanes=r.s_lanes, tok=S.token[p]))
B = pd.DataFrame(rowsB)
# paired detectors (vectorised by road key): relative offset of p w.r.t. its partner, along A's left normal
relv, npair = np.full(len(B), np.nan), np.zeros(len(B))
xy = np.stack([S.utm_x.values, S.utm_y.values], 1)
# also allow partners on the *same named road* nearby (dual carriageways map to two different pieces)
choice_names = {p: tuple(E.names[r.e]) for p, r in choice.iterrows()}
kd = collections.defaultdict(list)
for p in choice.index: kd[(int(xy[p, 0] // PAIR_M), int(xy[p, 1] // PAIR_M))].append(p)
for i, r in B.iterrows():
    p = r.p; cx, cy = int(xy[p, 0] // PAIR_M), int(xy[p, 1] // PAIR_M)
    nb = [p2 for dx in (-1, 0, 1) for dy in (-1, 0, 1) for p2 in kd[(cx + dx, cy + dy)]
          if p2 != p and np.hypot(*(xy[p2] - xy[p])) < PAIR_M
          and (road_of.get(p2) == road_of[p] or (choice_names[p2] and choice_names[p2] == choice_names[p]))]
    npair[i] = len(nb)
    if nb:
        p2 = min(nb, key=lambda q: np.hypot(*(xy[q] - xy[p]))); d = xy[p] - xy[p2]; t = r.tA
        relv[i] = t[0] * d[1] - t[1] * d[0]  # >0: p is left of its partner w.r.t. A's travel direction
B['rel_pair'] = relv; B['npair'] = npair
tbB = B.tok.map(BEAR)
bA = np.array([bearing(tangent(geom[e], geom[e].project(pts[p]))) for e, p in zip(B.eA, B.p)])
angA = np.array([angdiff(b, t) if not np.isnan(t) else np.nan for b, t in zip(bA, tbB.astype(float))])
B['yB'] = np.where(np.isnan(angA), np.nan, (angA < 90).astype(float))  # 1 = right-hand rule direction is correct
B['tok_clear'] = ~np.isnan(angA) & (np.abs(angA - 90) > 30)
FB = ['sideA', 'abs_side', 'rel_pair', 'npair', 'dist', 'hw_rank', 'lanes', 'etype', 's_lanes']
LB = B[B.tok_clear]
rep['B_token_sensors'] = int(len(LB)); rep['B_acc_righthand_rule'] = float(LB.yB.mean())
pB = np.full(len(B), np.nan); oofB = np.full(len(LB), np.nan)
for tr, te in GroupKFold(5).split(LB, groups=LB.p):
    m = HGB(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0).fit(LB.iloc[tr][FB].astype(float), LB.iloc[tr].yB)
    oofB[te] = m.predict_proba(LB.iloc[te][FB].astype(float))[:, 1]
rep['B_acc_gbdt'] = float(((oofB > .5) == LB.yB.values).mean())
mB = HGB(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0).fit(LB[FB].astype(float), LB.yB)
pB[:] = mB.predict_proba(B[FB].astype(float))[:, 1]; pB[np.where(B.tok_clear)[0]] = oofB
# accuracy of the model where it disagrees with the rule (where learning matters)
dis = (oofB < .5); rep['B_frac_model_overrides_rule'] = float(dis.mean())
# the model does not beat the rule, so the rule decides; the model's P(rule correct) is kept as a confidence.
# Is that confidence informative? rule accuracy in the low / high half of the out-of-fold confidence:
lo = oofB < np.median(oofB)
rep['B_rule_acc_low_conf_half'] = float(LB.yB.values[lo].mean()); rep['B_rule_acc_high_conf_half'] = float(LB.yB.values[~lo].mean())
print(json.dumps({k: v for k, v in rep.items() if k.startswith('B_')}, indent=1), flush=True)

# ---------------- assemble final match
snap_e = np.full(n_s, -1); snap_s = np.zeros(n_s); how = np.array(['none'] * n_s, dtype=object)
q_road = np.zeros(n_s); q_dir = np.zeros(n_s); name_ok = np.full(n_s, -1)
for p, r in choice.iterrows():
    snap_e[p] = r.e; q_road[p] = r.q_road; q_dir[p] = 1.0; how[p] = 'oneway'
    name_ok[p] = -1 if S.osm_norm[p] is None else int(r.y)
Bi = B.set_index('p')
for p, r in Bi.iterrows():
    pr = pB[B.index[B.p == p][0]]
    if r.tok_clear:
        use_A = bool(r.yB); how[p] = 'token'; q_dir[p] = 0.97
    else:
        use_A = True; how[p] = 'righthand'; q_dir[p] = pr  # rule decides, model says how reliable it is here
    snap_e[p] = r.eA if use_A else r.eB
for p in range(n_s):
    if snap_e[p] >= 0: snap_s[p] = geom[snap_e[p]].project(pts[p])
main = np.array([E.main[e] if e >= 0 else False for e in snap_e])
how[(snap_e >= 0) & ~main] = 'minor'
q = q_road * q_dir
rep['final'] = {'how': dict(collections.Counter(how)), 'name_agree_frac_of_labelled': float(np.mean(name_ok[name_ok >= 0])),
                'q_quantiles_arterial_10_50_90': np.percentile(q[(snap_e >= 0) & main], [10, 50, 90]).round(3).tolist()}
print(json.dumps(rep['final'], indent=1))
np.savez(f'{P}/data/gomo/match.npz', ids=S.id.values, snap_e=snap_e, snap_s=snap_s, how=how.astype(str),
         q_road=q_road, q_dir=q_dir, q=q, name_ok=name_ok, main=main)
T = pd.DataFrame({'sensor_id': S.id, 'element_type': S.element_type, 'method': how, 'q': q.round(4),
                  'q_road': q_road.round(4), 'q_dir': q_dir.round(4), 'name_ok': name_ok, 'osm_name': S.osm_name})
T['u'] = [E.u[e] if e >= 0 else None for e in snap_e]; T['v'] = [E.v[e] if e >= 0 else None for e in snap_e]
T['edge_name'] = [' | '.join(E.names[e]) if e >= 0 else None for e in snap_e]
T['highway'] = [E.hw[e] if e >= 0 else None for e in snap_e]
T['oneway'] = [E.oneway[e] if e >= 0 else None for e in snap_e]
T['pos_m'] = snap_s.round(1)
T.astype({'u': 'Int64', 'v': 'Int64'}).to_csv(f'{P}/data/gomo/sensor_to_rng.csv', index=False)
json.dump(rep, open(f'{P}/results/31_match_report.json', 'w'), indent=1, default=float)
