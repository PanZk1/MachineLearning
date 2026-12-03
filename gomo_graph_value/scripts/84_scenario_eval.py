"""WHERE does the road graph help forecasting? Scenario-stratified test errors of the 82_resolution checkpoints
(DCRNN true graph vs identity, same data / windows / seeds; results/resolution_v2/*.pt).
Strata (all defined without the model, on the test targets):
  regime     : |y - HA_tow(y)| / sensor mean level  -> 'recurrent' (bottom 50%), 'deviating' (50-90%), 'non-recurrent' (top 10%)
               HA_tow = the sensor's own train-period time-of-week mean (what history alone predicts)
  period     : weekday peak (07-10, 17-20 h) / weekday off-peak / weekend
  horizon    : step 1, 60 min wall clock, last step
  node degree: 0-1 / 2-3 / >=4 undirected neighbours in the dataset graph
Gain(a->b) = (MAE_a - MAE_b) / MAE_a, seed-paired, mean +- std, for every available pair in PAIRS:
  identity->true (graph+identity confounded), identity->nid (node identity only), nid->true_nid (graph BEYOND identity).
Data preparation = 82_resolution.py (shared stdata.load: aggregation, split, windows; same normalisation).
Usage: 84_scenario_eval.py [DATASET ...] -> results/84_scenario_eval.json"""
import sys, os, glob, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dcrnn import DCRNN, supports_from_adj
from stdata import P, load
RD = f'{P}/results/resolution_v2'; dev = 'cuda'
DSS = sys.argv[1:] or ['PEMS04', 'PEMS08', 'gomo']
SEEDS = [0, 1, 2]; PAIRS = [('identity', 'true'), ('identity', 'nid'), ('nid', 'true_nid'), ('true', 'true_nid')]


def prep(DS, DT):  # data protocol shared with 82 via stdata.load
    D = load(DS, DT); V, W, data, TR, ite, T, SPD, N = D.V, D.W, D.data, D.TR, D.ite, D.T, D.SPD, D.N
    x_tr = V[:TR][V[:TR] > 0]; mean, std = float(x_tr.mean()), float(x_tr.std())
    # train-period time-of-week mean per sensor. PEMS04 starts Mon 2018-01-01, PEMS08 Fri 2016-07-01, GO-MO Mon 2024-01-01
    dow0 = {'PEMS04': 0, 'PEMS08': 4}.get(DS, 0); SPW = 7 * SPD; tow = (np.arange(T) + dow0 * SPD) % SPW
    obs = V > 0; HA = np.zeros((SPW, N), np.float32)
    for s in range(SPW):
        m = tow[:TR] == s; HA[s] = (V[:TR][m] * obs[:TR][m]).sum(0) / np.maximum(obs[:TR][m].sum(0), 1)
    return V, W, data, ite, mean, std, HA, tow, SPD


out = {}
for DS in DSS:
    for DT in [5, 15, 30, 60]:
        done = lambda g, s: os.path.exists(f'{RD}/{DS}__dt{DT}__{g}__s{s}.json') and os.path.exists(f'{RD}/{DS}__dt{DT}__{g}__s{s}.pt')
        pairs = [(a, b) for a, b in PAIRS if all(done(a, s) and done(b, s) for s in SEEDS)]  # only pairs complete for all seeds
        if not pairs: continue
        seeds = SEEDS; GR = sorted({g for pr in pairs for g in pr})
        V, W, data, ite, mean, std, HA, tow, SPD = prep(DS, DT); N = V.shape[1]
        X = torch.tensor(data, device=dev); Xn = X.clone(); Xn[..., 0] = torch.where(X[..., 0] > 0, (X[..., 0] - mean) / std, 0.0)
        off_x = torch.arange(-11, 1, device=dev); off_y = torch.arange(1, 13, device=dev)
        tix = ite[:, None] + np.arange(1, 13)[None]; Y = V[tix]; ok = Y > 0  # (W, 12, N)
        ha = HA[tow[tix]]; lvl = np.array([c[c > 0].mean() if (c > 0).any() else 1.0 for c in V.T])  # sensor mean level
        dev_rel = np.abs(Y - ha) / lvl[None, None]  # scaled by the sensor's level, not by HA (night HA ~ 0 would dominate)
        q50, q90 = np.quantile(dev_rel[ok], [.5, .9])
        hour = (tix % SPD) * 24 / SPD; dow = (tow[tix] // SPD); wkend = dow >= 5
        peak = (~wkend) & (((hour >= 7) & (hour < 10)) | ((hour >= 17) & (hour < 20)))
        peak, wkend = peak[..., None], wkend[..., None]  # (W,12) -> (W,12,1) to broadcast against ok (W,12,N)
        U = (W > 0) | (W > 0).T; deg = U.sum(1)
        H60 = 60 // DT - 1 if DT <= 60 else 0
        strata = {'all': ok, 'recurrent': ok & (dev_rel <= q50), 'deviating': ok & (dev_rel > q50) & (dev_rel <= q90),
                  'non-recurrent (top10%)': ok & (dev_rel > q90), 'wkday peak': ok & peak, 'wkday off-peak': ok & ~peak & ~wkend,
                  'weekend': ok & wkend, 'deg 0-1': ok & (deg <= 1)[None, None], 'deg 2-3': ok & ((deg >= 2) & (deg <= 3))[None, None],
                  'deg >=4': ok & (deg >= 4)[None, None]}
        for h, nm in [(0, 'step 1'), (H60, '60 min'), (11, 'step 12')]:
            m = np.zeros_like(ok); m[:, h] = True; strata[f'h: {nm}'] = ok & m
        err = {}
        for g in GR:
            for s in seeds:
                model = DCRNN(in_dim=2, n_nodes=N, emb_dim=json.load(open(f'{RD}/{DS}__dt{DT}__{g}__s{s}.json')).get('emb', 0)).to(dev); model.load_state_dict(torch.load(f'{RD}/{DS}__dt{DT}__{g}__s{s}.pt')); model.eval()
                sups = [t.to(dev) for t in supports_from_adj(W if g.startswith('true') else np.zeros_like(W))]; Pr = []
                with torch.no_grad():
                    for b in range(0, len(ite), 256):
                        ix = torch.as_tensor(ite[b:b + 256], device=dev); Pr.append((model(Xn[ix[:, None] + off_x], sups) * std + mean)[..., 0].cpu().numpy())
                err[(g, s)] = np.abs(np.concatenate(Pr) - Y)
        res = {}
        for nm, m in strata.items():
            if m.sum() == 0: continue
            mae = {g: [float(err[(g, s)][m].mean()) for s in seeds] for g in GR}
            r = dict(n=int(m.sum()), mae={g: float(np.mean(v)) for g, v in mae.items()})
            for a, b in pairs:
                gg = [(x - y) / x for x, y in zip(mae[a], mae[b])]; r[f'gain {a}->{b}'] = (float(np.mean(gg)), float(np.std(gg)))
            res[nm] = r
        out[f'{DS}|{DT}'] = {'seeds': seeds, 'pairs': pairs, 'strata': res}
        print(f'\n[{DS} dt={DT} min] seeds {seeds}  MAE: ' + ' / '.join(GR))
        for nm, r in res.items():
            print(f'  {nm:24s} n={r["n"]:9d}  ' + ' '.join(f'{r["mae"][g]:7.2f}' for g in GR) + '  |  ' +
                  '  '.join(f'{k[5:]} {100 * v[0]:6.2f}%+-{100 * v[1]:4.2f}' for k, v in r.items() if k.startswith('gain')))
json.dump(out, open(os.environ.get('OUTFILE', f'{P}/results/84_scenario_eval.json'), 'w'), indent=1)
