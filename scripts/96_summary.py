"""Summary of the 2026-12-01 follow-ups (run after the SLURM jobs in logs/96_retrain_jobids.txt and logs/98_resid_jobids.txt):
  (a) DCRNN RETRAINED on realistic error graphs (82 GRAPH=err-*) vs trained on the true graph, gomo dt15, 3 seeds
  (b) residual learning (82 RESID=1) vs plain, per dataset x graph setting, with regime strata, next to the linear
      decomposition (97) and the identity->nid / nid->true_nid split of the graph gain
Usage: 96_summary.py -> prints tables, writes results/96_summary.json"""
import json, glob, numpy as np
P = '/home/pzhou27/project/ML_task'; R = f'{P}/results/resolution_v2'; out = {}


def runs(ds, g):
    fs = sorted(glob.glob(f'{R}/{ds}__dt15__{g}__s[0-9].json')); return [json.load(open(f))['test'] for f in fs]


def ms(v, k='MAE_all'):
    x = [r[k] for r in v if k in r]; return (float(np.mean(x)), float(np.std(x)), len(x)) if x else None


print('(a) retrained on error graph (gomo dt15, MAE_all mean±sd, n seeds)')
for g in ['true', 'true_nid', 'identity', 'nid', 'err-nearest', 'err-randmatch_nearest', 'err-opp25', 'err-randmatch_opp25',
          'err-road250', 'err-stale10', 'err-nearest-nid', 'err-opp25-nid']:
    m = ms(runs('gomo', g)); out[f'retrain|{g}'] = m
    if m: print(f'  {g:24s} {m[0]:7.2f} ± {m[1]:.2f} (n={m[2]})')
print('(b) residual learning (MAE_all / normal / abnormal / peak)')
for ds in ['gomo', 'PEMS04', 'PEMS08']:
    lin = json.load(open(f'{P}/results/97_residual_decomp_{ds}_dt15.json'))
    print(f'  {ds}: linear HA_cal {lin["HA_cal"]["MAE_all"]:.2f}  AR_own {lin["AR_own"]["MAE_all"]:.2f} (abn {lin["AR_own"]["MAE_abnormal"]:.2f})')
    for g in ['identity', 'nid', 'true', 'true_nid']:
        for suf in ['', '_resid']:
            v = runs(ds, g + suf); m = ms(v)
            if not m: continue
            st = {k: ms(v, 'MAE_' + k) for k in ['normal', 'abnormal', 'peak']}
            out[f'{ds}|{g}{suf}'] = dict(all=m, **st)
            print(f'    {g + suf:16s} {m[0]:7.2f} ± {m[1]:.2f} (n={m[2]})  ' + '  '.join(f'{k} {s[0]:.2f}' for k, s in st.items() if s))
json.dump(out, open(f'{P}/results/96_summary.json', 'w'), indent=1)
