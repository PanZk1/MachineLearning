"""Does 5-min sampling change the value of the neighbour path?  Summary of 108 on PEMS04/08 (freeway) at DT=5 and 15,
STID family (no Sundial cache on PEMS): off-the-shelf STID, mask-trained STID, STID + gate (true graph), STID + gate
(degree-preserving shuffled graph). GO-MO (urban, 15 min) STID rows from 111 added for comparison.
Real outage masks are GO-MO donor patterns transplanted onto the PEMS time axis (same minutes since day 0).
Paired by seed. Output: results/113_pems_summary.json"""
import json, glob, numpy as np
P = '/home/pzhou27/project/ML_task'; R = f'{P}/results/dual'
CF = {'stid_clean': 'stid_self_clean_nid', 'stid_self': 'stid_self_nid', 'stid_gate': 'stid_gate_true_nid', 'stid_gate_shuffle': 'stid_gate_shuffle_nid'}
COLS = ['S0|all', 'S2|clean12', 'S2|down<1h', 'S2|down1-24h', 'S2|down>=1d', 'S2|all']
out = {}


def load(prefix, cfg):
    return {s: json.load(open(f'{R}/{prefix}__{CF[cfg]}__s{s}.json'))['res'] for s in range(3)
            if glob.glob(f'{R}/{prefix}__{CF[cfg]}__s{s}.json')}


for prefix in ['PEMS04_dt5', 'PEMS04_dt15', 'PEMS08_dt5', 'PEMS08_dt15', 'h1_c500_dense']:
    rows = {c: load(prefix, c) for c in CF}; rows = {c: d for c, d in rows.items() if d}
    if not rows: continue
    o = {'table': {}, 'diff': {}}
    for c, d in rows.items():
        o['table'][c] = {col: float(np.mean([d[s][col.split('|')[0]].get(col.split('|')[1], np.nan) for s in d])) for col in COLS}
    any_ = next(iter(rows.values())); s0 = next(iter(any_))
    o['table']['profile'] = {col: any_[s0][col.split('|')[0]].get(col.split('|')[1] + '|profile', np.nan) for col in COLS}
    o['counts'] = {col: any_[s0][col.split('|')[0]].get('n|' + col.split('|')[1]) for col in COLS}
    if 'stid_gate' in rows:
        for c in ['stid_self', 'stid_clean', 'stid_gate_shuffle']:
            if c not in rows: continue
            com = sorted(set(rows[c]) & set(rows['stid_gate'])); o['diff'][c] = {}
            for col in COLS:
                sc, st = col.split('|'); x = np.array([rows['stid_gate'][s][sc].get(st, np.nan) - rows[c][s][sc].get(st, np.nan) for s in com])
                base = np.array([rows[c][s][sc].get(st, np.nan) for s in com])
                o['diff'][c][col] = {'gate_minus': float(np.mean(x)), 'rel': float(np.mean(x / base)), 'all_seeds_better': bool((x < 0).all()), 'n_seeds': len(com)}
    out[prefix] = o
    print(f'\n== {prefix}  (n: {o["counts"]})')
    for c, r in o['table'].items(): print(f'{c:18s}', ' '.join(f'{r[col]:8.2f}' for col in COLS))
    for c, d in o['diff'].items(): print(f'gate - {c:16s}', ' '.join(f"{d[col]['gate_minus']:+7.2f}({d[col]['rel']*100:+.0f}%){'*' if d[col]['all_seeds_better'] else ' '}" for col in COLS))
json.dump(out, open(f'{P}/results/113_pems_summary.json', 'w'), indent=1)
