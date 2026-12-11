"""Can traffic data break ties in the matcher's direction decision for two-way roads?

For every slice sensor on a two-way road whose direction is labelled by its name token (N-S, O-E, ...):
  H_true : sensor on its labelled carriageway (as matched)      H_flip : sensor moved to the opposite twin edge
Rebuild the first-hit graph under each hypothesis (other sensors fixed) -> different up/downstream neighbour sets.
Data evidence for hypothesis h (only neighbours that differ between the two hypotheses):
  corr : mean residual corr(p, neighbours_h)                      (same-direction traffic should co-move)
  lag  : mean lead-lag asymmetry, upstream leads p, p leads downstream
Geometry evidence: right-hand rule (sensor right of travel direction) and |offset from centreline| (low = ambiguous).
Reports accuracy of rule / data / rule+data (5-fold logistic), overall and on the ambiguous half.
Usage: 91_dir_tiebreak.py [TAG]  -> results/91_dir_tiebreak_TAG.json"""
import sys, json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from shapely.geometry import Point
from gomo_common import *
from gomo_graph import first_hit

TAG = sys.argv[1] if len(sys.argv) > 1 else 'h1_c500_dense'
SL = f'{P}/data/gomo/slice_{TAG}'
R, E, geom = load_rng(); S = load_sensors(); M = dict(np.load(f'{P}/data/gomo/match.npz', allow_pickle=True))
g = np.load(f'{SL}/graph.npz'); pos = {s: i for i, s in enumerate(S.id.values)}
keep = np.array([pos[i] for i in g['ids']]); N = len(keep)
uv2e = {(u, v): e for e, (u, v) in enumerate(zip(E.u.values, E.v.values))}
A0, _ = first_hit(keep, M, E, geom); assert (A0 == g['A']).all()

T = np.load(f'{SL}/flow.npy').shape[0]; tow = np.arange(T) % (96 * 7); ntr = int(0.7 * T)


def resid(X):
    X = X.astype(np.float64).copy(); X[X == 0] = np.nan
    prof = np.stack([np.nanmean(X[:ntr][tow[:ntr] == k], 0) for k in range(96 * 7)])
    Z = X - prof[tow]; Z = (Z - np.nanmean(Z, 0)) / (np.nanstd(Z, 0) + 1e-9); return np.nan_to_num(Z)


C = {}
for v in ['flow', 'occ']:
    Z = resid(np.load(f'{SL}/{v}.npy')); C[v] = (Z.T @ Z / T, Z[:-1].T @ Z[1:] / (T - 1))


def side(e, p):  # >0: sensor left of travel direction of edge e
    pt = Point(S.utm_x[p], S.utm_y[p]); gm = geom[e]; s = gm.project(pt); t = tangent(gm, s); q = gm.interpolate(s)
    return t[0] * (pt.y - q.y) - t[1] * (pt.x - q.x)


def evidence(A, a, other):
    """data scores for sensor a under graph A, using only neighbours not shared with the alternative graph."""
    up = set(np.nonzero(A[:, a])[0]) - set(np.nonzero(other[:, a])[0])
    dn = set(np.nonzero(A[a])[0]) - set(np.nonzero(other[a])[0])
    out = {'n_up': len(up), 'n_dn': len(dn)}
    for v, (C0, C1) in C.items():
        nb = list(up | dn)
        out[f'corr_{v}'] = float(np.mean(C0[a, nb])) if nb else 0.0
        lg = [C1[u, a] - C1[a, u] for u in up] + [C1[a, d] - C1[d, a] for d in dn]
        out[f'lag_{v}'] = float(np.mean(lg)) if lg else 0.0
    return out


rows = []
for a, p in enumerate(keep):
    if M['how'][p] != 'token': continue
    e = int(M['snap_e'][p]); twin = uv2e.get((E.u[e], E.v[e])[::-1])
    if twin is None: continue
    Mf = {k: v.copy() for k, v in M.items()}; Mf['snap_e'][p] = twin
    Mf['snap_s'][p] = geom[twin].project(Point(S.utm_x[p], S.utm_y[p]))
    Af, _ = first_hit(keep, Mf, E, geom)
    et, ef = evidence(A0, a, Af), evidence(Af, a, A0)
    rule_true = side(e, p) < side(twin, p)  # right-hand rule picks the edge the sensor is to the right of
    rows.append(dict(sensor=int(S.id[p]), abs_side=abs(side(e, p)), rule_true=bool(rule_true),
                     changed=bool(et['n_up'] + et['n_dn'] + ef['n_up'] + ef['n_dn'] > 0),
                     **{f't_{k}': v for k, v in et.items()}, **{f'f_{k}': v for k, v in ef.items()}))
print(f'{TAG}: {len(rows)} token-labelled two-way sensors', flush=True)

import pandas as pd
D = pd.DataFrame(rows); D = D[D.changed].reset_index(drop=True)
# reframe as: is the RULE's choice correct?  (y=1)  features oriented as rule-choice minus alternative
y = D.rule_true.values.astype(int); sgn = np.where(D.rule_true, 1.0, -1.0)
feats = {}
for k in ['corr_flow', 'corr_occ', 'lag_flow', 'lag_occ']:
    feats[k] = sgn * (D[f't_{k}'] - D[f'f_{k}']).values  # >0: data favours the rule's choice
amb = D.abs_side.values < np.median(D.abs_side.values)
res = {'tag': TAG, 'n_labelled_twoway': len(rows), 'n_graph_changes_when_flipped': int(len(D)),
       'n_rule_wrong': int((y == 0).sum())}


def acc(pred_true, m=None):  # pred_true: bool per sensor, True = the correct carriageway was chosen
    pred_true = np.asarray(pred_true); m = np.ones(len(pred_true), bool) if m is None else m
    return round(float(pred_true[m].mean()), 4) if m.any() else None


res['rule'] = {'all': acc(y == 1), 'ambiguous_half': acc(y == 1, amb)}
true_minus_flip = {k: (D[f't_{k}'] - D[f'f_{k}']).values for k in feats}
for k, v in true_minus_flip.items():
    res[f'data_{k}'] = {'all': acc(v > 0), 'ambiguous_half': acc(v > 0, amb),
                        'on_rule_wrong': acc(v[y == 0] > 0) if (y == 0).any() else None}
# combined: logistic on [abs_side, data feats oriented to rule choice] -> P(rule correct); override when < 0.5
X = np.c_[np.log(D.abs_side.values + 0.1), np.stack(list(feats.values()), 1)]
if (y == 0).sum() >= 5:
    pr = np.zeros(len(D))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = LogisticRegression(C=1.0, class_weight=None, max_iter=1000).fit(X[tr], y[tr]); pr[te] = m.predict_proba(X[te])[:, 1]
    final_true = np.where(pr >= 0.5, y == 1, y == 0)
    res['rule+data_logistic'] = {'all': acc(final_true), 'ambiguous_half': acc(final_true, amb),
                                 'n_overrides': int((pr < 0.5).sum()), 'overrides_correct': int(((pr < 0.5) & (y == 0)).sum())}
    from sklearn.metrics import roc_auc_score
    res['auc_detect_rule_error'] = {'geometry_only': round(roc_auc_score(1 - y, -X[:, 0]), 4),
                                    'data_only': round(roc_auc_score(1 - y, -X[:, 1:].sum(1)), 4),
                                    'combined_cv': round(roc_auc_score(1 - y, 1 - pr), 4)}
print(json.dumps(res, indent=1))
D.to_csv(f'{P}/results/91_dir_tiebreak_{TAG}.csv', index=False)
json.dump(res, open(f'{P}/results/91_dir_tiebreak_{TAG}.json', 'w'), indent=1)
