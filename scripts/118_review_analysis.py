"""Reviewer analyses on the 116 dumps (108 tf models, 3 seeds; test = 3 real-outage donor sets pooled, + clean S0).
 (1) gate alternatives on the trained gate model's own two paths A (own history) and B (road neighbours):
       pathA, pathB, global w, per-horizon w_h, per-detector w_i, per-state w (outage-state x horizon lookup table, i.e. a
       rule using only availability), learned gate; all fixed weights fitted on the validation windows (train donor mtr0).
       Flat fusion and self-only come from their own trained models (116 dumps of tf_flat / tf_self).
 (2) MAE by horizon (15 min .. 3 h) per state, incl. 117 rules / GBDT.
 (3) calendar-profile composition of each outage state: detectors, flow level, profile MAE, profile MAE of the SAME
     detectors in their clean windows.
 (4) matched comparison: same (window, detector, horizon) samples scored with complete input (S0) vs with the outage.
Usage: 118_review_analysis.py -> results/118_review_analysis.json"""
import json, numpy as np
P = '/home/pzhou27/project/ML_task'; D = f'{P}/scratch/review'; RUNS = 'h1_c500_dense__tf_{}_nid__s{}'
STR = ['clean12', 'gap12', 'down<1h', 'down1-24h', 'down>=1d']; G = np.linspace(0, 1, 101); H = 12
rng = np.random.default_rng(0)


def mae(p, y, m): return float((np.abs(p - y) * m).sum() / max(m.sum(), 1))


def fit_w(A, B, y, m, axis=None):
    """grid search w in [0,1] minimising MAE of (1-w)A + wB; axis: reduce over all but that axis (returns per-index w)."""
    best = None
    for w in G:
        e = np.abs((1 - w) * A + w * B - y) * m
        s = e.sum() if axis is None else e.sum(tuple(i for i in range(e.ndim) if i != axis))
        best = (s, np.full_like(s, w, dtype=float)) if best is None else (np.minimum(best[0], s), np.where(s < best[0], w, best[1]))
    return best[1]


out = {'seeds': {}}
for s in range(3):
    g = np.load(f'{D}/{RUNS.format("gate_true", s)}.npz'); f = np.load(f'{D}/{RUNS.format("flat_true", s)}.npz'); o = np.load(f'{D}/{RUNS.format("self", s)}.npz')
    # validation fit (W,H,N)
    yv, mv = g['va|tgt'], g['va|tgt'] > 0; Av, Bv = g['va|A'], g['va|B']; labv = np.broadcast_to(g['va|lab'][:, None, :], yv.shape)
    w_glob = fit_w(Av, Bv, yv, mv); w_h = fit_w(Av, Bv, yv, mv, axis=1); w_i = fit_w(Av, Bv, yv, mv, axis=2)
    w_st = np.zeros((5, H))
    for k in range(5):
        mk = mv & (labv == k); w_st[k] = fit_w(Av, Bv, yv, mk, axis=1) if mk.sum() > 1000 else w_h
    y, pf = g['S0|tgt'], g['S0|prof']; m0 = y > 0
    R = {'n': {}, 'MAE': {}, 'MAE_h': {}, 'node': {}, 'w': {'global': float(w_glob), 'per_horizon': w_h.tolist(), 'per_state': w_st.tolist(),
                                                           'per_detector_pct_10_50_90': np.percentile(w_i, [10, 50, 90]).tolist()}}
    acc = {}
    for k in range(3):
        te = f'te{k}'; lab = g[f'{te}|lab']; L3 = np.broadcast_to(lab[:, None, :], y.shape); A, B, gg = g[f'{te}|A'], g[f'{te}|B'], g[f'{te}|g']
        P_ = {'pathA_own': A, 'pathB_nbr': B, 'fixed_global': (1 - w_glob) * A + w_glob * B,
              'fixed_per_horizon': (1 - w_h[None, :, None]) * A + w_h[None, :, None] * B,
              'fixed_per_detector': (1 - w_i[None, None, :]) * A + w_i[None, None, :] * B,
              'gate_learned': g[f'{te}|y'], 'flat': f[f'{te}|y'], 'self_only': o[f'{te}|y'], 'profile': pf,
              'gate_complete_input': np.broadcast_to(g['S0|y'], y.shape), 'self_complete_input': np.broadcast_to(o['S0|y'], y.shape),
              'flat_complete_input': np.broadcast_to(f['S0|y'], y.shape)}
        wst = w_st[L3, np.broadcast_to(np.arange(H)[None, :, None], y.shape)]; P_['state_lookup'] = (1 - wst) * A + wst * B
        P_['gate_value'] = gg
        for nm, p in P_.items():
            e = np.abs(p - y) * m0 if nm != 'gate_value' else p * m0
            for j, st in enumerate(STR):
                mk = m0 & (L3 == j); a = acc.setdefault(nm, {}).setdefault(st, [np.zeros(H), np.zeros(H), np.zeros(y.shape[2]), np.zeros(y.shape[2])])
                a[0] += (e * mk).sum((0, 2)); a[1] += mk.sum((0, 2)); a[2] += (e * mk).sum((0, 1)); a[3] += mk.sum((0, 1))
        # target flow level per state
        for j, st in enumerate(STR):
            mk = m0 & (L3 == j); a = acc.setdefault('target_mean', {}).setdefault(st, [np.zeros(H), np.zeros(H), np.zeros(y.shape[2]), np.zeros(y.shape[2])])
            a[0] += (y * mk).sum((0, 2)); a[1] += mk.sum((0, 2)); a[2] += (y * mk).sum((0, 1)); a[3] += mk.sum((0, 1))
    for nm, d in acc.items():
        R['MAE'][nm] = {st: float(v[0].sum() / max(v[1].sum(), 1)) for st, v in d.items()}
        R['MAE_h'][nm] = {st: (v[0] / np.maximum(v[1], 1)).tolist() for st, v in d.items()}
        R['node'][nm] = {st: [v[2].tolist(), v[3].tolist()] for st, v in d.items()}
    R['n'] = {st: int(acc['profile'][st][1].sum()) for st in STR}
    R['n_detectors'] = {st: int((acc['profile'][st][3] > 0).sum()) for st in STR}
    out['seeds'][s] = R
    print('seed', s, {nm: {st: round(v, 1) for st, v in R['MAE'][nm].items()} for nm in R['MAE']}, flush=True)

# ---- aggregate over seeds (mean of seed MAEs) + detector bootstrap for key contrasts on pooled node sums ----
S = out['seeds']; names = list(S[0]['MAE'])
out['mean'] = {nm: {st: float(np.mean([S[s]['MAE'][nm][st] for s in range(3)])) for st in STR} for nm in names}
out['mean_h'] = {nm: {st: np.mean([S[s]['MAE_h'][nm][st] for s in range(3)], 0).tolist() for st in STR} for nm in names}
out['n'] = S[0]['n']; out['n_detectors'] = S[0]['n_detectors']; out['w'] = {s: S[s]['w'] for s in range(3)}


def node(nm, st):
    a = sum(np.array(S[s]['node'][nm][st][0]) for s in range(3)); b = sum(np.array(S[s]['node'][nm][st][1]) for s in range(3)); return a, b


BS = rng.integers(0, 500, (2000, 500)); out['contrast'] = {}
for a_, b_ in [('gate_learned', 'state_lookup'), ('gate_learned', 'fixed_per_detector'), ('gate_learned', 'fixed_global'),
               ('gate_learned', 'flat'), ('gate_learned', 'self_only'), ('gate_learned', 'profile'), ('gate_learned', 'gate_complete_input')]:
    out['contrast'][f'{a_}-{b_}'] = {}
    for st in STR:
        sa, n = node(a_, st); sb, _ = node(b_, st); d = (sa[BS].sum(1) - sb[BS].sum(1)) / np.maximum(n[BS].sum(1), 1)
        out['contrast'][f'{a_}-{b_}'][st] = {'diff': float((sa.sum() - sb.sum()) / n.sum()), 'ci95': np.percentile(d, [2.5, 97.5]).tolist()}

# ---- (3) composition: down>=1d detectors -> their profile MAE / flow in clean windows vs down windows ----
pa, pn = node('profile', 'down>=1d'); dets = pn > 0
comp = {'down>=1d_detectors': int(dets.sum())}
for st in STR:
    s_, n_ = node('profile', st); t_, _ = node('target_mean', st)
    comp[st] = {'profile_MAE_all_detectors': float(s_.sum() / n_.sum()), 'mean_flow_all_detectors': float(t_.sum() / n_.sum()),
                'profile_MAE_on_down>=1d_detectors': float(s_[dets].sum() / max(n_[dets].sum(), 1)),
                'mean_flow_on_down>=1d_detectors': float(t_[dets].sum() / max(n_[dets].sum(), 1)),
                'share_samples_from_down>=1d_detectors': float(n_[dets].sum() / n_.sum())}
    for nm in ['gate_learned', 'gate_complete_input', 'self_only', 'self_complete_input', 'profile']:
        s2, n2 = node(nm, st); comp[st][f'{nm}_on_down>=1d_detectors'] = float(s2[dets].sum() / max(n2[dets].sum(), 1))
# per-detector-weighted (each detector equal weight) profile MAE per state
for st in STR:
    s_, n_ = node('profile', st); ok = n_ > 0; comp[st]['profile_MAE_detector_avg'] = float((s_[ok] / n_[ok]).mean())
out['composition'] = comp
# top detectors share of down>=1d samples
srt = np.sort(pn)[::-1]; out['composition']['down>=1d_top5_share'] = float(srt[:5].sum() / pn.sum())
json.dump(out, open(f'{P}/results/118_review_analysis.json', 'w'), indent=1)
print(json.dumps({'mean': out['mean'], 'n': out['n'], 'n_detectors': out['n_detectors'], 'contrast': out['contrast'], 'composition': comp}, indent=1))
