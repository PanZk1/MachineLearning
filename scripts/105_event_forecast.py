"""Lean forecasting test on REAL closure / diversion events (clean events of 103: >= 14 d, shape-preserving, not near-zero).
Daily resolution, CPU only.  For event e (dropped sensor j, days st..en) the evaluation set is ALL sensors within EVR m of j
(straight line; NOT the outcome-selected comp sensors -> no selection bias), evaluated on event days after the first
ADAPT days.  Pre-event baseline b_k(d) = same-weekday median over the 8 weeks before st.  The drop is observed in real
time: loss_j(d) = b_j(d) - F_j(d) (nowcast setting: we know the closure and how much flow it removed today).
  M0 calendar     b_k(d)                                    (= node identity + calendar; what C1 says suffices normally)
  M1 redistrib    b_k + w_k loss_j, w_k ∝ 1/dist over the eval set, sum w = 1          (graph-free, no training)
  M1g redistrib   same, weights only on ROAD-NETWORK neighbours (directed OSM distance <= NETCUT, either way)  (graph)
  M2 interv.      b_k + beta(bin(dist), net) * loss_j, beta pooled over OTHER events (leave-one-event-out LS)
  M3 adapt        b_k + beta_k * loss_j, beta_k fitted on the first ADAPT event days of this event (clipped to [-1, 1])
  M3o control     b_k + mean(F_k - b_k) over the first ADAPT days (recent level only, NO closure information)
Metrics: MAE (veh/h, daily mean flow) and relative MAE over neighbour-days; per-event differences vs M0, bootstrap CI over
events; also on the comp subset (outcome-selected, reported for reference only).
Usage: 105_event_forecast.py [YEARS] -> results/105_event_forecast.json"""
import sys, json, heapq, collections, numpy as np, pandas as pd, pyarrow.parquet as pq
from gomo_common import load_rng, P
YEARS = [int(y) for y in sys.argv[1:]] or [2019, 2022, 2023, 2024]; EVR, NETCUT, ADAPT, PREW = 300.0, 800.0, 3, 56
meta = pd.read_csv(f'{P}/data/gomo/raw/traffic_sensors.csv'); M = np.load(f'{P}/data/gomo/match.npz', allow_pickle=True)
keep = np.where(M['main'] & np.isin(M['how'], ['oneway', 'token', 'righthand']))[0]; ids = M['ids'][keep]; n = len(keep)
col = {s: a for a, s in enumerate(ids)}; xy = meta.set_index('id').reindex(ids)[['utm_x', 'utm_y']].values
De = np.linalg.norm(xy[:, None] - xy[None], axis=-1); np.fill_diagonal(De, np.inf)
# directed OSM network distance (all hits), identical construction to 103
R, E, geom = load_rng(); L = E.length.values; u_, v_ = E.u.values, E.v.values; out_e = collections.defaultdict(list)
for e in np.where(E.main.values)[0]: out_e[u_[e]].append(e)
on_edge = collections.defaultdict(list); pos = np.zeros(n)
for a, p in enumerate(keep):
    e = M['snap_e'][p]; pos[a] = M['snap_s'][p] / max(geom[e].length, 1e-6) * L[e]; on_edge[e].append((pos[a], a))
Dn = np.full((n, n), np.inf)
for a, p in enumerate(keep):
    e0 = M['snap_e'][p]; s0 = pos[a]
    for s, b in on_edge[e0]:
        if b != a and s >= s0: Dn[a, b] = min(Dn[a, b], s - s0)
    pq_ = [(L[e0] - s0, f) for f in out_e[v_[e0]] if not (u_[f] == v_[e0] and v_[f] == u_[e0] and len(out_e[v_[e0]]) > 1)]
    heapq.heapify(pq_); seen = set()
    while pq_:
        d, f = heapq.heappop(pq_)
        if f in seen or d > NETCUT: continue
        seen.add(f)
        for s, b in on_edge.get(f, []):
            if b != a and d + s <= NETCUT: Dn[a, b] = min(Dn[a, b], d + s)
        nxt = out_e[v_[f]]
        for g in nxt:
            if u_[g] == v_[f] and v_[g] == u_[f] and len(nxt) > 1: continue
            if g not in seen: heapq.heappush(pq_, (d + L[f], g))
Dn = np.minimum(Dn, Dn.T)


def daily(Y):
    ND = (pd.Timestamp(f'{Y + 1}-01-01') - pd.Timestamp(f'{Y}-01-01')).days; S = np.zeros((ND, n)); C = np.zeros((ND, n))
    for rb in pq.ParquetFile(f'{P}/data/gomo/traffic_{Y}.parquet').iter_batches(batch_size=20_000_000, columns=['sensor', 't', 'flow', 'err', 'interp']):
        d = rb.to_pandas(); s = d.sensor.map(col).fillna(-1).astype(int).values; day = d.t.values // 96
        ok = (s >= 0) & (day >= 0) & (day < ND) & (d.err.values == 0) & ((d.interp.values & 4) == 0) & (d.flow.values >= 0)
        np.add.at(S, (day[ok], s[ok]), d.flow.values[ok]); np.add.at(C, (day[ok], s[ok]), 1)
    return np.where(C >= 0.8 * 96, S / np.maximum(C, 1), np.nan), (pd.Timestamp(f'{Y}-01-01').day_of_week + np.arange(ND)) % 7


def base(F, wd, k, st, days):
    pre = np.arange(max(0, st - PREW), st); b = np.full(7, np.nan)
    for w in range(7):
        x = F[pre[wd[pre] == w], k]; x = x[~np.isnan(x)]
        if len(x) >= 3: b[w] = np.median(x)
    return b[wd[days]]


BINS = [0, 100, 200, 300.1]
EV = []  # per event: arrays for neighbours
for Y in YEARS:
    F, wd = daily(Y); J = json.load(open(f'{P}/results/103_events_v2_{Y}_n800_e300.json'))['events']
    for e in J:
        if e['near_zero'] or not (e['ev']['shape_corr'] is None or np.isnan(e['ev']['shape_corr']) or e['ev']['shape_corr'] >= 0.8): continue
        j = col[e['id']]; t0 = pd.Timestamp(f'{Y}-01-01'); st = (pd.Timestamp(e['start']) - t0).days; en = (pd.Timestamp(e['end']) - t0).days
        days = np.arange(st, en + 1); bj = base(F, wd, j, st, days); loss = bj - F[days, j]
        K = np.nonzero(De[j] <= EVR)[0]
        if len(K) == 0: continue
        Bk = np.stack([base(F, wd, k, st, days) for k in K], 1); Fk = F[days][:, K]
        comp = set(e['ev']['euc']['comp']) if 'euc' in e['ev'] else set()
        EV.append(dict(key=f'{Y}:{e["id"]}:{e["start"]}', name=e['name'], loss=loss, B=Bk, Fk=Fk, dist=De[j, K], net=np.isfinite(Dn[j, K]) & (Dn[j, K] <= NETCUT),
                       comp=np.array([int(ids[k]) in comp for k in K]), ndays=len(days)))
print(f'events {len(EV)}, neighbour-sensors {sum(len(e["dist"]) for e in EV)}', flush=True)


def design(e):  # pooled regressors for M2: loss * 1[dist bin] for net / non-net neighbours -> (days, K, 6)
    b = np.digitize(e['dist'], BINS) - 1; X = np.zeros(e['B'].shape + (6,))
    for k in range(len(e['dist'])): X[:, k, b[k] + 3 * int(e['net'][k])] = e['loss']
    return X


def predict(e, others):
    B, Fk, loss = e['B'], e['Fk'], e['loss'][:, None]; P_ = {'M0': B}
    w = 1 / np.maximum(e['dist'], 10); P_['M1'] = B + loss * (w / w.sum())
    wg = np.where(e['net'], w, 0); P_['M1g'] = B + loss * (wg / wg.sum()) if wg.sum() > 0 else B
    Xs, ys = [], []
    for o in others:
        X = design(o); y = o['Fk'] - o['B']; m = ~np.isnan(y) & ~np.isnan(X).any(-1); Xs.append(X[m]); ys.append(y[m])
    X = np.concatenate(Xs); y = np.concatenate(ys); beta = np.linalg.lstsq(X.T @ X + 1e-3 * np.eye(6) * np.trace(X.T @ X) / 6, X.T @ y, rcond=None)[0]
    P_['M2'] = B + design(e) @ beta
    a = slice(0, ADAPT); bk = []
    for k in range(B.shape[1]):
        x = e['loss'][a]; y = Fk[a, k] - B[a, k]; m = ~np.isnan(x) & ~np.isnan(y)
        bk.append(np.clip((x[m] @ y[m]) / max(x[m] @ x[m], 1e-6), -1, 1) if m.sum() >= 2 else 0.0)
    P_['M3'] = B + loss * np.array(bk)[None]
    off = [np.nanmean(Fk[a, k] - B[a, k]) if (~np.isnan(Fk[a, k] - B[a, k])).sum() >= 2 else 0.0 for k in range(B.shape[1])]
    P_['M3o'] = B + np.array(off)[None]  # control: recent-level offset only, no closure information
    return P_, beta


rows = []; betas = []
for i, e in enumerate(EV):
    P_, beta = predict(e, EV[:i] + EV[i + 1:]); betas.append(beta)
    ev = slice(ADAPT, None); Y = e['Fk'][ev]; m = ~np.isnan(Y) & ~np.isnan(e['B'][ev]) & ~np.isnan(e['loss'][ev])[:, None]
    if m.sum() == 0: continue
    r = dict(key=e['key'], n=int(m.sum()), level=float(np.nanmean(Y[m])))
    for k, Pm in P_.items():
        err = np.abs(Pm[ev] - Y); r[k] = float(err[m].mean())
        mc = m & e['comp'][None]; r[k + '_comp'] = float(err[mc].mean()) if mc.any() else np.nan
        mn = m & e['net'][None]; r[k + '_net'] = float(err[mn].mean()) if mn.any() else np.nan
    rows.append(r)
d = pd.DataFrame(rows); bs = np.random.default_rng(0); out = dict(n_events=len(d), n_neighbour_days=int(d.n.sum()), methods={}, beta_mean=np.mean(betas, 0).tolist())
print(f'evaluated events {len(d)}, neighbour-days {d.n.sum()}')
for sub in ['', '_net', '_comp']:
    for k in ['M0', 'M1', 'M1g', 'M2', 'M3', 'M3o']:
        c = k + sub; x = d[c].values; w = d.n.values; ok = ~np.isnan(x)
        dd = (d[c] - d['M0' + sub]).values[ok]; boot = [dd[bs.integers(0, len(dd), len(dd))].mean() for _ in range(4000)] if len(dd) else [np.nan]
        out['methods'][c] = dict(mae=float(np.average(x[ok], weights=w[ok])), rel=float(np.average(x[ok] / d.level.values[ok], weights=w[ok])),
                                 diff_vs_M0=float(np.mean(dd)) if len(dd) else None, ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                 frac_events_better=float((dd < 0).mean()) if len(dd) else None, n_events=int(ok.sum()))
        o = out['methods'][c]
        print(f'  {c:9s} MAE {o["mae"]:7.1f} rel {o["rel"]:.3f}  vs M0 {o["diff_vs_M0"] if o["diff_vs_M0"] is not None else float("nan"):+6.2f} '
              f'CI [{o["ci"][0]:+.2f},{o["ci"][1]:+.2f}]  events better {o["frac_events_better"]}  (n={o["n_events"]})')
out['per_event'] = rows
json.dump(out, open(f'{P}/results/105_event_forecast.json', 'w'), indent=1, default=float)
