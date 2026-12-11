"""Summary of 108 (dual-path gate, missing-input forecasting) -> results/111_dual_summary.json + printed tables.
Seeds are paired (identical windows and masks across configs), so differences vs the main model are paired per seed."""
import json, glob, re, numpy as np
P = '/home/pzhou27/project/ML_task'; R = f'{P}/results/dual'; TAG = 'h1_c500_dense'
CFGS = ['tf_gate_true', 'tf_flat_true', 'tf_self', 'graph_true', 'tf_gate_euclid', 'tf_gate_shuffle', 'mlp_gate_true', 'mlp_self',
        'stid_clean', 'stid_self', 'stid_gate_true', 'stid_gate_euclid']
FILE = {'tf_gate_true': 'tf_gate_true_nid', 'tf_flat_true': 'tf_flat_true_nid', 'tf_self': 'tf_self_nid', 'graph_true': 'tf_graph_true_nid',
        'tf_gate_euclid': 'tf_gate_euclid_nid', 'tf_gate_shuffle': 'tf_gate_shuffle_nid', 'mlp_gate_true': 'mlp_gate_true_nid', 'mlp_self': 'mlp_self_nid',
        'stid_clean': 'stid_self_clean_nid', 'stid_self': 'stid_self_nid', 'stid_gate_true': 'stid_gate_true_nid', 'stid_gate_euclid': 'stid_gate_euclid_nid'}
COLS = [('S0', 'all'), ('S1_0.3', 'all'), ('S1_0.3', 'down<1h'), ('S2', 'all'), ('S2', 'clean12'), ('S2', 'gap12'),
        ('S2', 'down<1h'), ('S2', 'down1-24h'), ('S2', 'down>=1d')]


def load(name, suffix=''):
    out = {}
    for f in sorted(glob.glob(f'{R}/{TAG}__{FILE.get(name, name)}{suffix}__s*.json')):
        out[int(re.search(r'__s(\d+)\.json$', f).group(1))] = json.load(open(f))['res']
    return out


res, tab = {}, {}
for c in CFGS:
    d = load(c)
    if not d: continue
    tab[c] = {}
    for sc, st in COLS:
        v = [d[s][sc].get(st, np.nan) for s in sorted(d)]; tab[c][f'{sc}|{st}'] = {'mean': float(np.nanmean(v)), 'sd': float(np.nanstd(v)), 'n': len(v), 'seeds': sorted(d)}
    tab[c]['gate'] = {st: float(np.mean([d[s]['S2'].get(f'{st}|gate', np.nan) for s in d])) for _, st in COLS[4:]} if 'gate' in c else None
ref = load('tf_gate_true')
if ref:
    s0 = sorted(ref)[0]; tab['profile'] = {f'{sc}|{st}': {'mean': ref[s0][sc].get(f'{st}|profile', np.nan)} for sc, st in COLS}
    tab['counts'] = {f'{sc}|{st}': ref[s0][sc].get(f'n|{st}', None) for sc, st in COLS}
res['table'] = tab

# paired differences vs main
diffs = {}
for c in CFGS:
    d = load(c)
    if c == 'tf_gate_true' or not d or not ref: continue
    common = sorted(set(d) & set(ref)); diffs[c] = {}
    for sc, st in COLS:
        x = np.array([ref[s][sc].get(st, np.nan) - d[s][sc].get(st, np.nan) for s in common])
        diffs[c][f'{sc}|{st}'] = {'main_minus_cfg': float(np.nanmean(x)), 'per_seed': x.tolist(), 'all_seeds_better': bool((x < 0).all())}
res['main_vs'] = diffs
# STID family: our gate on top of the official STID vs STID alone (mask-trained and off-the-shelf)
sref = load('stid_gate_true'); sd = {}
for c in ['stid_clean', 'stid_self', 'stid_gate_euclid', 'tf_gate_true']:
    d = load(c)
    if not d or not sref: continue
    common = sorted(set(d) & set(sref)); sd[c] = {}
    for sc, st in COLS:
        x = np.array([sref[s][sc].get(st, np.nan) - d[s][sc].get(st, np.nan) for s in common])
        sd[c][f'{sc}|{st}'] = {'stidgate_minus_cfg': float(np.nanmean(x)), 'per_seed': x.tolist(), 'all_seeds_better': bool((x < 0).all())}
res['stid_gate_vs'] = sd

# held-out new sensors
ho = {}
for c in ['tf_gate_true', 'tf_self', 'tf_gate_euclid']:
    fs = sorted(glob.glob(f'{R}/{TAG}__{FILE[c]}_ho*__s0.json'))
    if not fs: continue
    rr = [json.load(open(f))['res'] for f in fs]
    ho[c] = {sc: {'new': float(np.mean([r[sc]['new'] for r in rr])), 'new_profile_oracle': float(np.mean([r[sc]['new|profile'] for r in rr])),
                  'seen': float(np.mean([r[sc]['all'] for r in rr])), 'n_splits': len(rr)} for sc in ['S0', 'S2']}
res['new_sensors'] = ho
json.dump(res, open(f'{P}/results/111_dual_summary.json', 'w'), indent=1)

hdr = 'config'.ljust(16) + ''.join(f'{sc[:6]}:{st[:9]}'.rjust(17) for sc, st in COLS)
print(hdr)
for c, row in tab.items():
    if c in ('counts',): continue
    print(c.ljust(16) + ''.join((f"{row[f'{sc}|{st}']['mean']:.2f}" + (f"±{row[f'{sc}|{st}']['sd']:.2f}" if 'sd' in row[f'{sc}|{st}'] else '')).rjust(17) for sc, st in COLS))
if 'counts' in tab: print('n'.ljust(16) + ''.join(str(tab['counts'][f'{sc}|{st}']).rjust(17) for sc, st in COLS))
for c in tab:
    if tab[c] and c not in ('profile', 'counts') and tab[c].get('gate'): print('gate', c, {k: round(v, 2) for k, v in tab[c]['gate'].items()})
for c, d in diffs.items():
    print('main -', c.ljust(16), {k: (round(v['main_minus_cfg'], 2), v['all_seeds_better']) for k, v in d.items()})
for c, d in sd.items():
    print('stid_gate -', c.ljust(16), {k: (round(v['stidgate_minus_cfg'], 2), v['all_seeds_better']) for k, v in d.items()})
for c, d in ho.items(): print('new sensors', c, d)
