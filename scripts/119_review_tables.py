"""Combine 117 (rules / GBDT) and 118 (gate family) into reviewer tables: MAE per outage state, by horizon, detector bootstrap.
Usage: 119_review_tables.py -> results/119_review_tables.json (+ printed tables)"""
import json, numpy as np
P = '/home/pzhou27/project/ML_task'; a = json.load(open(f'{P}/results/117_simple_baselines.json')); b = json.load(open(f'{P}/results/118_review_analysis.json'))
STR = ['clean12', 'gap12', 'down<1h', 'down1-24h', 'down>=1d']; rng = np.random.default_rng(0); BS = rng.integers(0, 500, (2000, 500))
def node117(m, s): d = a['methods'][m][s]; return np.array(d['node_sum']), np.array(d['node_n'])
def node118(m, s):  # sum over 3 seeds / 3 -> per-node sums on the same 3 donor sets as 117
    S = b['seeds']; return sum(np.array(S[k]['node'][m][s][0]) for k in S) / 3, sum(np.array(S[k]['node'][m][s][1]) for k in S) / 3
M = {'profile (calendar)': (node117, 'profile'), 'rule: own->profile': (node117, 'R_own_prof'), 'rule: own->neighbours': (node117, 'R_own_nbr'),
     'rule: own->raw nbr avg': (node117, 'R_own_nbrraw'), 'GBDT same features': (node117, 'GBDT'),
     'self only (path A model)': (node118, 'self_only'), 'flat fusion': (node118, 'flat'), 'fixed global weight': (node118, 'fixed_global'),
     'fixed per-detector weight': (node118, 'fixed_per_detector'), 'outage-state lookup weight': (node118, 'state_lookup'),
     'dual-path gate (ours)': (node118, 'gate_learned'), 'ours, complete input (same samples)': (node118, 'gate_complete_input')}
out = {'MAE': {}, 'vs_gate': {}, 'MAE_h': {}}
for nm, (f, k) in M.items():
    out['MAE'][nm] = {}; out['vs_gate'][nm] = {}
    for s in STR:
        se, n = f(k, s); ge, gn = node118('gate_learned', s); out['MAE'][nm][s] = float(se.sum() / n.sum())
        d = se[BS].sum(1) / n[BS].sum(1) - ge[BS].sum(1) / gn[BS].sum(1)
        out['vs_gate'][nm][s] = [out['MAE'][nm][s] - float(ge.sum() / gn.sum())] + np.percentile(d, [2.5, 97.5]).tolist()
HZ = [0, 1, 3, 7, 11]
for nm, (f, k) in M.items():
    src = a['methods'][k] if f is node117 else b['mean_h'][k]
    out['MAE_h'][nm] = {s: [(src[s]['MAE_h'] if f is node117 else src[s])[h] for h in HZ] for s in STR}
json.dump(out, open(f'{P}/results/119_review_tables.json', 'w'), indent=1)
print('MAE (veh/h) per state; [diff vs gate, 95% CI by detector bootstrap]')
print(f"{'':38s}" + ''.join(f'{s:>22s}' for s in STR))
for nm in M: print(f'{nm:38s}' + ''.join(f"{out['MAE'][nm][s]:7.1f} [{out['vs_gate'][nm][s][1]:+5.1f},{out['vs_gate'][nm][s][2]:+5.1f}]" for s in STR))
print('\nMAE by horizon 15/30/60/120/180 min')
for s in STR:
    print(s)
    for nm in M:
        if 'raw' in nm: continue
        print(f'  {nm:38s}' + ''.join(f'{v:8.1f}' for v in out['MAE_h'][nm][s]))
