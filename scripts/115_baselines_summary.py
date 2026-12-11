"""Published forecasters vs the dual-path gate under real outages (108 SELF=dcrnn|ginar|cpiri) -> results/115_baselines_summary.json.
Same windows, same donor masks (te0..2), same strata as 111; seeds paired (main seed s vs baseline seed s).
<m>_self = trained with the mask curriculum (fair); <m>_clean = off-the-shelf (PCLEAN=1 RANDP=0, clean inputs only).
Paired difference main - baseline per seed (negative = main better) + all_seeds_better."""
import json, glob, re, numpy as np
P = '/home/pzhou27/project/ML_task'; R = f'{P}/results/dual'; TAG = 'h1_c500_dense'
FILE = {'main (tf_gate_true)': 'tf_gate_true_nid', 'tf_self': 'tf_self_nid', 'stid_self': 'stid_self_nid', 'stid_clean': 'stid_self_clean_nid',
        'dcrnn_self': 'dcrnn_self', 'dcrnn_clean': 'dcrnn_self_clean', 'ginar_self': 'ginar_self', 'ginar_clean': 'ginar_self_clean',
        'cpiri_self': 'cpiri_self', 'cpiri_clean': 'cpiri_self_clean'}
COLS = [('S0', 'all'), ('S1_0.3', 'all'), ('S2', 'all'), ('S2', 'clean12'), ('S2', 'gap12'), ('S2', 'down<1h'), ('S2', 'down1-24h'), ('S2', 'down>=1d')]


def load(f):
    out = {}
    for p in sorted(glob.glob(f'{R}/{TAG}__{f}__s*.json')):
        m = re.search(r'__s(\d+)\.json$', p)
        if m: out[int(m.group(1))] = json.load(open(p))['res']
    return out


D = {k: load(v) for k, v in FILE.items()}; D = {k: v for k, v in D.items() if v}
ref = D['main (tf_gate_true)']; tab, diff = {}, {}
for k, d in D.items():
    tab[k] = {f'{a}|{b}': {'mean': float(np.mean([d[s][a][b] for s in d])), 'sd': float(np.std([d[s][a][b] for s in d])), 'seeds': sorted(d)} for a, b in COLS}
    if k == 'main (tf_gate_true)': continue
    com = sorted(set(d) & set(ref)); diff[k] = {}
    for a, b in COLS:
        x = np.array([ref[s][a][b] - d[s][a][b] for s in com])
        diff[k][f'{a}|{b}'] = {'main_minus': float(x.mean()), 'rel': float(x.mean() / np.mean([d[s][a][b] for s in com])), 'per_seed': x.tolist(), 'all_seeds_better': bool((x < 0).all())}
s0 = sorted(ref)[0]; tab['profile'] = {f'{a}|{b}': {'mean': ref[s0][a][f'{b}|profile']} for a, b in COLS}
json.dump({'table': tab, 'main_minus': diff}, open(f'{P}/results/115_baselines_summary.json', 'w'), indent=1)
print(f'{"model":22s}' + ''.join(f'{a + "|" + b:>16s}' for a, b in COLS))
for k, v in tab.items():
    print(f'{k:22s}' + ''.join(f'{v[f"{a}|{b}"]["mean"]:12.1f}' + (f'±{v[f"{a}|{b}"]["sd"]:.1f}' if 'sd' in v[f"{a}|{b}"] else '    ') for a, b in COLS)
          + ('' if k == 'profile' else f'  n={len(v["S0|all"]["seeds"])}'))
print('\nmain - baseline (rel %, * = all seeds main better)')
for k, v in diff.items():
    print(f'{k:22s}' + ''.join(f'{100 * v[f"{a}|{b}"]["rel"]:+15.1f}' + ('*' if v[f"{a}|{b}"]["all_seeds_better"] else ' ') for a, b in COLS))
