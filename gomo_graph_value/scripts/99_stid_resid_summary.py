"""Summary of STID residual learning (85 RESID=1) vs plain STID (85) and DCRNN residual (82 RESID=1), dt=15, 3 seeds.
-> results/99_stid_resid_summary.json. Plain STID runs predate the regime strata, so strata are only shown for resid runs
and for DCRNN resid."""
import json, glob, numpy as np
P = '/home/pzhou27/project/ML_task'; out = {}
def load(pat):
    fs = sorted(glob.glob(pat)); return [json.load(open(f))['test'] for f in fs]
def agg(rs, k): v = [r[k] for r in rs if k in r]; return (float(np.mean(v)), float(np.std(v)), len(v)) if v else None
print(f'{"dataset":7s} {"model":6s} {"setting":14s} {"MAE_all":>14s} {"@1":>7s} {"normal":>7s} {"abnorm":>7s} {"peak":>7s} n')
for ds in ['gomo', 'PEMS04', 'PEMS08']:
    for g in ['none', 'nid', 'true', 'true_nid']:
        for tag in ['', '_resid']:
            rs = load(f'{P}/results/zoo/{ds}__dt15__stid__{g}{tag}__s[0-9].json')
            if not rs: continue
            row = {k: agg(rs, k) for k in ['MAE_all', 'MAE@1', 'MAE@60', 'MAE_normal', 'MAE_abnormal', 'MAE_peak', 'MAE_offpeak']}
            out[f'{ds}|stid|{g}{tag}'] = row; f = lambda k: f'{row[k][0]:7.2f}' if row[k] else '      -'
            print(f'{ds:7s} stid   {g + tag:14s} {row["MAE_all"][0]:7.2f}±{row["MAE_all"][1]:5.2f} {f("MAE@1")} {f("MAE_normal")} {f("MAE_abnormal")} {f("MAE_peak")} {row["MAE_all"][2]}')
    for g in ['identity', 'nid', 'true', 'true_nid']:
        rs = load(f'{P}/results/resolution_v2/{ds}__dt15__{g}_resid__s[0-9].json')
        if not rs: continue
        row = {k: agg(rs, k) for k in ['MAE_all', 'MAE@1', 'MAE@60', 'MAE_normal', 'MAE_abnormal', 'MAE_peak', 'MAE_offpeak']}
        out[f'{ds}|dcrnn|{g}_resid'] = row
        print(f'{ds:7s} dcrnn  {g + "_resid":14s} {row["MAE_all"][0]:7.2f}±{row["MAE_all"][1]:5.2f} {row["MAE@1"][0]:7.2f} {row["MAE_normal"][0]:7.2f} {row["MAE_abnormal"][0]:7.2f} {row["MAE_peak"][0]:7.2f} {row["MAE_all"][2]}')
    # paired graph effects within STID-resid (same seeds)
    def per_seed(g): return {json.load(open(f))['seed']: json.load(open(f))['test']['MAE_all'] for f in glob.glob(f'{P}/results/zoo/{ds}__dt15__stid__{g}__s[0-9].json')}
    for a, b in [('nid', 'nid_resid'), ('nid_resid', 'true_nid_resid'), ('none_resid', 'true_resid'), ('none_resid', 'nid_resid'), ('true_resid', 'true_nid_resid')]:
        A, B = per_seed(a), per_seed(b); s = sorted(set(A) & set(B))
        if s:
            d = [B[i] - A[i] for i in s]; out[f'{ds}|delta|{a}->{b}'] = {'mean': float(np.mean(d)), 'per_seed': d, 'rel': float(np.mean(d) / np.mean([A[i] for i in s]))}
            print(f'   Δ {a:>10s} → {b:15s} {np.mean(d):+7.2f} ({100 * np.mean(d) / np.mean([A[i] for i in s]):+5.1f}%)  seeds {["%+.2f" % x for x in d]}')
json.dump(out, open(f'{P}/results/99_stid_resid_summary.json', 'w'), indent=1)
