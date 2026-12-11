"""Placebo test for the 101 event catalogue: is 'nearby compensating rise' more frequent during a sensor's drop than in
a random same-length window of the same sensor where it is NOT dropping?  Same criteria as 101 (RISE, 50 % of valid days,
pre-28-day median <= 1.1, RADIUS).  Reports compensation rate, mean #comp sensors, by duration bucket.
Usage: 102_events_placebo.py YEAR [YEAR ...] -> results/102_events_placebo.json"""
import sys, json, numpy as np, pandas as pd
import os
P = '/home/pzhou27/project/ML_task'; RISE, NPL = 1.3, 5; RADIUS = float(os.environ.get('RADIUS', 1500))
meta = pd.read_csv(f'{P}/data/gomo/raw/traffic_sensors.csv'); xy = meta[['utm_x', 'utm_y']].values
Dm = np.linalg.norm(xy[:, None] - xy[None], axis=-1); col = {s: k for k, s in enumerate(meta.id.values)}
def ncomp(R, j, days, near):
    vd = days[~np.isnan(R[days, j])]
    if len(vd) < 3: return None
    pre = np.arange(max(0, days[0] - 28), days[0]); n = 0
    for k in near:
        rk = R[vd, k]; m = ~np.isnan(rk)
        if m.sum() < .5 * len(vd) or (rk[m] > RISE).sum() < .5 * len(vd): continue
        if len(pre) and np.nanmedian(R[pre, k]) > 1.1: continue
        n += 1
    return n
out = {}
for Y in sys.argv[1:]:
    R = np.load(f'{P}/results/101_ratio_{Y}.npz')['R'].astype(float); ND = len(R); ev = json.load(open(f'{P}/results/101_events_{Y}.json'))
    rng = np.random.default_rng(0); rows = []
    for e in ev:
        j = col[e['id']]; st = (pd.Timestamp(e['start']) - pd.Timestamp(f'{Y}-01-01')).days; en = (pd.Timestamp(e['end']) - pd.Timestamp(f'{Y}-01-01')).days
        if st < 28: continue  # no pre-period -> excluded from both arms
        L = en - st + 1; near = np.nonzero((Dm[j] < RADIUS) & (np.arange(len(Dm)) != j))[0]
        a = ncomp(R, j, np.arange(st, en + 1), near); pl = []
        for _ in range(NPL * 4):
            s2 = int(rng.integers(28, ND - L));
            if s2 + L >= st - 7 and s2 <= en + 7: continue
            if np.nanmedian(R[s2:s2 + L, j]) < 0.8: continue
            b = ncomp(R, j, np.arange(s2, s2 + L), near)
            if b is not None: pl.append(b)
            if len(pl) >= NPL: break
        if a is None or not pl: continue
        rows.append(dict(L=L, a=a, p=float(np.mean([x > 0 for x in pl])), pn=float(np.mean(pl)), nz=e['near_zero']))
    d = pd.DataFrame(rows); d['bucket'] = pd.cut(d.L, [0, 6, 13, 400], labels=['3-6d', '7-13d', '>=14d']); res = {}
    print(f'{Y}: events tested {len(d)}')
    for b, g in d.groupby('bucket', observed=True):
        r = dict(n=len(g), comp_rate_event=float((g.a > 0).mean()), comp_rate_placebo=float(g.p.mean()),
                 mean_comp_event=float(g.a.mean()), mean_comp_placebo=float(g.pn.mean()))
        res[str(b)] = r; print(f'  {b:6s} n={r["n"]:4d}  P(comp>0) event {r["comp_rate_event"]:.2f} vs placebo {r["comp_rate_placebo"]:.2f}   mean#comp {r["mean_comp_event"]:.2f} vs {r["mean_comp_placebo"]:.2f}')
    out[Y] = res
out = {f'{k}|r{int(RADIUS)}': v for k, v in out.items()}
try: old = json.load(open(f'{P}/results/102_events_placebo.json'))
except Exception: old = {}
old.update(out); json.dump(old, open(f'{P}/results/102_events_placebo.json', 'w'), indent=1)
