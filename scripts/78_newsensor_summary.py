"""Summarise the inductive new-sensor test (77_newsensor.sh -> 72 HOLDOUT=0.2) + non-learned baselines on the same
held-out sensors / test windows. Metrics on new sensors: MAE_new (raw veh/h), MAE_new_rel (per-node MAE / node mean),
MAE_new_cal (after oracle per-node affine calibration = shape error), corr_new (per-node Pearson).
Baselines (no own history, only seen sensors' current data):
  global_tow  network-wide time-of-week mean profile (no spatial info)
  knn_euclid  mean of the 4 straight-line-nearest seen sensors     nbr_graph  mean of seen true-graph neighbours (fallback knn)
  for fcst the neighbours' values at the target time are unknown -> they are persisted from the window end (t).
Usage: 78_newsensor_summary.py [TAG] -> results/78_newsensor_summary_TAG.json"""
import sys, json, glob, re, numpy as np
from collections import defaultdict
P = '/home/pzhou27/project/ML_task'; TAG = sys.argv[1] if len(sys.argv) > 1 else 'h1_c500_dense'; R = f'{P}/results/cpiri_graph'
runs = defaultdict(dict)
for f in glob.glob(f'{R}/{TAG}__new_*__h[0-9]__nodemiss.json'):
    tg, v, h = re.match(rf'.*/{TAG}__new_(recon|fcst)_(.+)__h(\d)__nodemiss.json', f).groups(); runs[(tg, v)][int(h)] = json.load(open(f))
METS = ['MAE_new', 'MAE_new_rel', 'MAE_new_cal', 'corr_new']; out = {'tag': TAG, 'models': {}, 'baselines': {}}

# ---------- baselines ----------
S = f'{P}/data/gomo/slice_{TAG}'; H = 12
V = np.load(f'{S}/flow.npy').astype(np.float64); T, N = V.shape; TR, VA = int(T * .7), int(T * .8)
tt = np.load(f'{S}/sundial_L336_s4_t.npy'); tt = tt[tt + H < T]; tte = tt[tt - 11 >= VA]
g = np.load(f'{S}/graph.npz'); U = g['A'] | g['A'].T; xy = g['xy']
Eu = np.linalg.norm(xy[:, None] - xy[None], axis=-1); np.fill_diagonal(Eu, np.inf)
tow = np.arange(T) % (96 * 7); obs = V > 0
G = np.array([(V[:TR][tow[:TR] == k] * obs[:TR][tow[:TR] == k]).sum() / max(obs[:TR][tow[:TR] == k].sum(), 1) for k in range(96 * 7)])


def mets(Pd, Y):  # (W, H, n) prediction / truth for the new sensors
    r = defaultdict(list); ec = nc = 0
    for j in range(Y.shape[2]):
        m = Y[:, :, j] > 0; p, y = Pd[:, :, j][m], Y[:, :, j][m]
        if len(y) < 10: continue
        r['MAE_new_rel'].append(np.abs(p - y).mean() / y.mean())
        Xa = np.stack([p, np.ones_like(p)], 1); c = np.linalg.lstsq(Xa, y, rcond=None)[0]; ec += np.abs(Xa @ c - y).sum(); nc += len(y)
        r['corr_new'].append(np.corrcoef(p, y)[0, 1] if p.std() > 1e-9 else np.nan)
    m = Y > 0
    return {'MAE_new': float(np.abs(Pd - Y)[m].mean()), 'MAE_new_rel': float(np.mean(r['MAE_new_rel'])),
            'MAE_new_cal': float(ec / nc), 'corr_new': float(np.nanmean(r['corr_new']))}


B = defaultdict(lambda: defaultdict(list))
for h in range(3):
    hm = np.zeros(N, bool); hm[np.random.default_rng(12345 + h).permutation(N)[:int(round(0.2 * N))]] = True
    new, seen = np.nonzero(hm)[0], np.nonzero(~hm)[0]
    knn = {j: seen[np.argsort(Eu[j, seen])[:4]] for j in new}
    nbr = {j: (seen[U[j, seen]] if U[j, seen].any() else knn[j]) for j in new}
    for tg, off in [('recon', np.arange(-11, 1)), ('fcst', np.arange(1, H + 1))]:
        idx = tte[:, None] + off[None]; Y = V[idx][:, :, new]
        src = idx if tg == 'recon' else np.repeat(tte[:, None], H, 1)  # fcst: persist neighbours' value at t
        Xs = V[src]; Ms = Xs > 0
        for name, nb in [('knn_euclid', knn), ('nbr_graph', nbr)]:
            Pd = np.stack([(Xs[:, :, nb[j]] * Ms[:, :, nb[j]]).sum(-1) / np.maximum(Ms[:, :, nb[j]].sum(-1), 1) for j in new], -1)
            for k, x in mets(Pd, Y).items(): B[tg][name].append(x)
        Pd = np.repeat(G[tow[idx]][:, :, None], len(new), 2)
        for k, x in mets(Pd, Y).items(): B[tg]['global_tow'].append(x)
for tg in B:
    out['baselines'][tg] = {}
    for name, xs in B[tg].items():
        a = np.array(xs).reshape(3, 4).mean(0); out['baselines'][tg][name] = dict(zip(METS, a.tolist()))

# ---------- learned ----------
ORDER = ['none', 'geo', 'graphonly', 'graph', 'all', 'graph_aug']
for tg in ['recon', 'fcst']:
    print(f'\n=== {tg}: new (never-observed) sensors, 20% held out, mean +- std over 3 splits   [{TAG}]')
    print(f'{"model":12s} {"graph cond":10s} ' + ' '.join(f'{m:>16s}' for m in METS) + '  splits')
    for v in [v for v in ORDER if (tg, v) in runs]:
        rr = runs[(tg, v)]; conds = ['nograph'] if v == 'none' else ['clean', 'del:0.2', 'mix:0.2']
        for c in conds:
            key = f'0.0|{c}'; vals = {m: [rr[h]['res'][key].get(m, np.nan) for h in rr if key in rr[h]['res']] for m in METS}
            out['models'].setdefault(tg, {}).setdefault(v, {})[c] = {m: (float(np.mean(x)), float(np.std(x))) for m, x in vals.items()}
            print(f'{v:12s} {c:10s} ' + ' '.join(f'{np.mean(x):9.3f}+-{np.std(x):5.3f}' for x in vals.values()) + f'  {len(rr)}')
    for name, d in out['baselines'].get(tg, {}).items():
        print(f'{name:12s} {"(baseline)":10s} ' + ' '.join(f'{d[m]:9.3f}{"":6s}' for m in METS))
json.dump(out, open(f'{P}/results/78_newsensor_summary_{TAG}.json', 'w'), indent=1)
