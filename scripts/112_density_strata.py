"""Does the neighbour path need DENSE sensors?  (on 108 EVAL_ONLY outputs, GO-MO h1_c500_dense)
(1) per-sensor: gain of the gate over the own-history model on the sensor's DOWN windows (real outages, S2, all 3 test
    donor seeds pooled) vs the sensor's road-graph neighbourhood: nearest 1-hop neighbour road distance, number of 1-hop
    neighbours (in + out), number of 2-hop neighbours. Quartile bins + Spearman correlation; node bootstrap CIs.
(2) controlled density: S2 with an extra random fraction q of ALL sensors dropped (EVQ) -> gate vs own-history error on
    the real-outage sensors as neighbours get sparser.
Inputs : results/dual/h1_c500_dense__{tf_gate_true_nid,tf_self_nid,tf_gate_euclid_nid,tf_flat_true_nid}__s{0,1,2}__pernode.npz / __eval.json
Output : results/112_density_strata.json"""
import json, numpy as np
from scipy.stats import spearmanr
P = '/home/pzhou27/project/ML_task'; R = f'{P}/results/dual'; TAG = 'h1_c500_dense'
CF = {'gate': 'tf_gate_true_nid', 'self': 'tf_self_nid', 'euclid': 'tf_gate_euclid_nid', 'flat': 'tf_flat_true_nid'}
DOWN = ['down<1h', 'down1-24h', 'down>=1d']; SEEDS = [0, 1, 2]
g = np.load(f'{P}/data/gomo/slice_{TAG}/graph.npz'); A, D = g['A'].astype(bool), g['D']; N = len(A)
U = A | A.T; deg1 = U.sum(1); U2 = (U.astype(int) @ U.astype(int) > 0) & ~U & ~np.eye(N, dtype=bool); deg2 = U2.sum(1)
Dm = np.where(A, D, np.inf); Dm = np.minimum(Dm, Dm.T); nn_dist = Dm.min(1)  # nearest 1-hop neighbour road distance (m)


def pernode(cfg, keys):
    s = n = 0
    for sd in SEEDS:
        z = np.load(f'{R}/{TAG}__{CF[cfg]}__s{sd}__pernode.npz')
        for k in keys: s = s + z[f'{k}|sum']; n = n + z[f'{k}|n']
    return s / np.maximum(n, 1), n


out = {'graph': {'deg1_pct_25_50_75': np.percentile(deg1, [25, 50, 75]).tolist(), 'nn_dist_m_pct_25_50_75': np.percentile(nn_dist, [25, 50, 75]).tolist()}}
eg, n = pernode('gate', DOWN); es, _ = pernode('self', DOWN); ee, _ = pernode('euclid', DOWN); ep, _ = pernode('self', [f'{k}|profile' for k in DOWN])
ok = n >= 12 * 3  # at least ~3 down windows x 12 horizons
gain = (es - eg) / np.maximum(es, 1e-6)  # relative error reduction of the gate on that sensor's down windows
geu = (ee - eg) / np.maximum(ee, 1e-6)   # real road graph vs straight-line kNN
rng = np.random.default_rng(0)


def boot(x):
    return np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)], [2.5, 97.5]).tolist()


out['n_sensors_with_down'] = int(ok.sum())
out['overall'] = {'gain_vs_self_mean': float(gain[ok].mean()), 'ci': boot(gain[ok]), 'frac_sensors_better': float((gain[ok] > 0).mean()),
                  'gain_vs_euclid_mean': float(geu[ok].mean()), 'ci_euclid': boot(geu[ok])}
for name, x in [('nn_dist_m', nn_dist), ('deg1', deg1), ('deg2', deg2)]:
    q = np.quantile(x[ok], [0, .25, .5, .75, 1]); rows = []
    for i in range(4):
        m = ok & (x >= q[i]) & ((x <= q[i + 1]) if i == 3 else (x < q[i + 1]))
        if m.sum() < 5: continue
        # error-weighted (pooled) means are more stable than means of per-sensor ratios
        rows.append({'bin': [float(q[i]), float(q[i + 1])], 'n': int(m.sum()), 'gain_mean': float(gain[m].mean()), 'ci': boot(gain[m]),
                     'mae_gate': float(np.average(eg[m], weights=n[m])), 'mae_self': float(np.average(es[m], weights=n[m])),
                     'mae_profile': float(np.average(ep[m], weights=n[m])), 'gain_vs_euclid': float(geu[m].mean())})
    r, p = spearmanr(x[ok], gain[ok]); out[name] = {'quartiles': rows, 'spearman_gain': float(r), 'p': float(p)}
    print(name, f'rho={r:.3f} p={p:.3g}', [(round(b['bin'][0], 1), b['n'], round(b['gain_mean'], 3), round(b['mae_gate'], 1), round(b['mae_self'], 1)) for b in rows], flush=True)

# (2) controlled density
dens = {}
for cfg in CF:
    for sd in SEEDS:
        r = json.load(open(f'{R}/{TAG}__{CF[cfg]}__s{sd}__eval.json'))['res']
        for key, v in r.items():
            if not key.startswith('S2'): continue
            q = 0.0 if key == 'S2' else float(key.split('drop')[1])
            num = sum(v.get(k, 0) * v.get(f'n|{k}', 0) for k in DOWN); den = sum(v.get(f'n|{k}', 0) for k in DOWN)
            dens.setdefault(cfg, {}).setdefault(q, []).append({'down': num / max(den, 1), 'down>=1d': v.get('down>=1d'), 'clean12': v.get('clean12'),
                                                               'profile_down': sum(v.get(f'{k}|profile', 0) * v.get(f'n|{k}', 0) for k in DOWN) / max(den, 1)})
out['density'] = {cfg: {str(q): {m: float(np.mean([x[m] for x in L])) for m in L[0]} | {'sd_down': float(np.std([x['down'] for x in L]))}
                        for q, L in sorted(d.items())} for cfg, d in dens.items()}
for cfg, d in out['density'].items(): print('density', cfg, {q: round(v['down'], 2) for q, v in d.items()})
json.dump(out, open(f'{P}/results/112_density_strata.json', 'w'), indent=1)
