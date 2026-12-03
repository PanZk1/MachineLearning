"""Closed loop for the label-free HistGB audit (thresholds picked by self-corruption, see gomo_audit): corrupt the true graph -> audit (sees only W_obs + train-period data)
-> repair -> frozen clean-trained DCRNN on the test period (supports recomputed for every graph).
  Gap Recovered = (MAE_corrupt - MAE_repair) / (MAE_corrupt - MAE_true);  oracle repair (= true graph) gives 1.
  Also: detection AUPRC (truth used for evaluation only), edge F1 before/after, number of flips/deletions/additions.
Specs: true (repair must not break a clean graph), del/adddist/addrand/rev:P, mix:P (= del, adddist, rev at P/3 each).
Env: MODES=true,del,adddist,addrand,rev,mix PS=0.05,0.1,0.2,0.3,0.5 SEEDS=0,1,2 GROUPS=geo,struct,data,wave
     NOMAE=0 (1 = skip DCRNN, CPU only) OUT=<name>
Usage: 71_audit_eval.py SLICE_TAG MODEL_SEED [DCRNN_RUN]  -> results/audit/<OUT>.json"""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gomo_corrupt import load_slice, corrupt
import gomo_audit as ga
P = '/home/pzhou27/project/ML_task'; TAG, mseed = sys.argv[1], int(sys.argv[2])
RUN = sys.argv[3] if len(sys.argv) > 3 else f'{TAG}__true__cal__s{mseed}'
env = lambda k, d: type(d)(os.environ.get(k, d))
MODES = env('MODES', 'true,del,adddist,addrand,rev,mix').split(','); PS = [float(x) for x in env('PS', '0.05,0.1,0.2,0.3,0.5').split(',')]
SEEDS = [int(x) for x in env('SEEDS', '0,1,2').split(',')]; GROUPS = tuple(env('GROUPS', 'geo,struct,data,wave').split(','))
NOMAE = env('NOMAE', 0)
OUT = env('OUT', f'{TAG}__{RUN}__{"+".join(GROUPS)}'); os.makedirs(f'{P}/results/audit', exist_ok=True)

g = load_slice(TAG); W_true = g['W'].astype(np.float32)
ctx = ga.Context(g, np.load(f'{P}/data/gomo/slice_{TAG}/wave_bank.npz'))
print(f'{TAG}: candidates {len(ctx.I)} directed pairs, groups {GROUPS}', flush=True)

if not NOMAE:
    import torch
    from dcrnn import DCRNN, supports_from_adj
    from gomo_calendar import build_inputs, slice_meta
    dev = 'cuda'; ref = json.load(open(f'{P}/results/dcrnn/{RUN}.json')); mean, std = ref['mean'], ref['std']
    V = np.load(f'{P}/data/gomo/slice_{TAG}/flow.npy'); T, N = V.shape
    data = build_inputs(V, slice_meta(f'{P}/data/gomo/slice_{TAG}'), ref.get('feat', 'tod'))
    VA = int(T * .8); idx = np.arange(11, T - 12); ite = idx[idx - 11 >= VA]
    X = torch.tensor(data, device=dev); Xn = X.clone(); Xn[..., 0] = torch.where(X[..., 0] > 0, (X[..., 0] - mean) / std, 0.0)
    model = DCRNN(in_dim=data.shape[-1]).to(dev); model.load_state_dict(torch.load(f'{P}/results/dcrnn/{RUN}.pt')); model.eval()
    off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev)

    def mae(W):  # identical to 41_frozen_eval.ev, MAE_all only
        sups = [s.to(dev) for s in supports_from_adj(W)]; num = den = 0.0
        with torch.no_grad():
            for b in range(0, len(ite), 256):
                ix = torch.as_tensor(ite[b:b + 256], device=dev)
                pr = model(Xn[ix[:, None] + off_x], sups) * std + mean; y = X[ix[:, None] + off_y][..., :1]
                m = y != 0; num += (pr - y)[m].abs().sum().item(); den += m.sum().item()
        return num / den
else:
    mae = lambda W: float('nan')


def make(spec, seed):
    if spec == 'true': return W_true.copy()
    mode, p = spec.split(':')
    if mode != 'mix': return corrupt(g, f'{mode}:{p}:{seed}')[0]
    gg = dict(g)
    for k, m in enumerate(['del', 'adddist', 'rev']):  # sequential, each at P/3 of the current graph
        gg['W'] = corrupt(gg, f'{m}:{float(p) / 3}:{seed * 10 + k}')[0]; gg['A'] = gg['W'] > 0
    return gg['W']


m_true = mae(W_true); out = {'true_mae': m_true, 'cfg': dict(groups=GROUPS, grid=ga.GRID, run=RUN)}
print(f'MAE true graph {m_true:.3f}', flush=True)
specs = [m if m == 'true' else f'{m}:{p}' for m in MODES for p in ([0] if m == 'true' else PS)]
for spec in specs:
    rows = []
    for sd in (SEEDS[:1] if spec == 'true' else SEEDS):
        t0 = time.time(); Wc = make(spec, sd)
        thr, f1_self0, f1_self1 = ga.select_thresholds(ctx, g, Wc, GROUPS, seed=sd)  # label-free (W_obs only)
        pu, pd = ga.audit(ctx, Wc > 0, GROUPS, seed=sd)
        Wr, nrep = ga.repair(ctx, Wc, pu, pd, **thr)
        # DIAGNOSTIC ONLY (uses the truth): best grid thresholds in hindsight = headroom of the scores
        import itertools
        best = max(itertools.product(*ga.GRID.values()), key=lambda t: ga.edge_f1(ga.repair(ctx, Wc, pu, pd, *t)[0], W_true))
        Wo = ga.repair(ctx, Wc, pu, pd, *best)[0]
        mc, mr, mo = mae(Wc), mae(Wr), mae(Wo)
        r = dict(seed=sd, mae_corrupt=mc, mae_repair=mr, f1_corrupt=ga.edge_f1(Wc, W_true), f1_repair=ga.edge_f1(Wr, W_true),
                 gap_recovered=(mc - mr) / (mc - m_true) if mc - m_true > 1e-6 else None,
                 diag_hindsight=dict(thr=list(best), f1=ga.edge_f1(Wo, W_true), mae=mo,
                                     gap=(mc - mo) / (mc - m_true) if mc - m_true > 1e-6 else None), **nrep, **thr, self_f1=[f1_self0, f1_self1], **ga.detection(ctx, Wc, W_true, pu, pd))
        rows.append(r)
        print(spec, sd, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, f'{time.time() - t0:.0f}s', flush=True)
    out[spec] = rows
    json.dump(out, open(f'{P}/results/audit/{OUT}.json', 'w'), indent=1)
print('saved', f'results/audit/{OUT}.json')
