"""Event catalogue v2 (closure / diversion candidates) with a built-in placebo arm.  Improvements over 101/102:
  (a) compensation candidates = sensors within NETCUT m of ROAD-NETWORK distance (directed OSM arterial routes, either
      direction, all hits — not only first hit), compared with straight-line <= EUCUT m as before;
  (b) baselines = same-weekday median over the PRE-event 8 weeks (not the annual median), day factor per DISTRICT;
  (c) fault screening from speed / occupancy / intra-day shape: a closure keeps the daily profile shape (corr with
      pre-event mean profile) while faults usually flatten it; 'stuck' days (intra-day flow std ~0) are invalid;
  (d) flow conservation: gain of ALL network neighbours (signed, no selection) and of the selected comp set vs the loss;
  (e) placebo: same sensor, random same-length window with no drop, identical pipeline.
Only drops lasting >= MINDAYS valid days (102 showed shorter ones are indistinguishable from placebo).
Sensors: matched arterial sensors with a known direction (match.npz main & how in oneway/token/righthand).
Usage: [NETCUT=m EUCUT=m] 103_events_v2.py YEAR -> results/103_events_v2_YEAR_n{NETCUT}_e{EUCUT}.json"""
import sys, json, heapq, collections, numpy as np, pandas as pd, pyarrow.parquet as pq
from gomo_common import load_rng, P

import os
YEAR = int(sys.argv[1]); DROP, RISE, MINDAYS, PREW, NPL = 0.6, 1.3, 14, 56, 5
NETCUT, EUCUT = float(os.environ.get('NETCUT', 1500)), float(os.environ.get('EUCUT', 600))
meta = pd.read_csv(f'{P}/data/gomo/raw/traffic_sensors.csv'); M = np.load(f'{P}/data/gomo/match.npz', allow_pickle=True)
keep = np.array([k for k in np.where(M['main'] & np.isin(M['how'], ['oneway', 'token', 'righthand']))[0]])
ids = M['ids'][keep]; n = len(keep); col = {s: a for a, s in enumerate(ids)}
mrow = meta.set_index('id').reindex(ids); dist_ = mrow.district.fillna(-1).values; names = mrow.name.astype(str).values
xy = mrow[['utm_x', 'utm_y']].values

# ---------- (a) all-hit directed network distance between kept sensors (arterial roads, no U-turns), cut NETCUT
R, E, geom = load_rng(); L = E.length.values; u_, v_ = E.u.values, E.v.values
out_e = collections.defaultdict(list)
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
Dn = np.minimum(Dn, Dn.T); np.fill_diagonal(Dn, np.inf)
De = np.linalg.norm(xy[:, None] - xy[None], axis=-1); np.fill_diagonal(De, np.inf)
NBn = [np.nonzero(Dn[a] <= NETCUT)[0] for a in range(n)]; NBe = [np.nonzero(De[a] <= EUCUT)[0] for a in range(n)]
print(f'{YEAR}: sensors {n}; mean #net-nbrs (<= {NETCUT:.0f} m) {np.mean([len(x) for x in NBn]):.1f}; '
      f'mean #euclid-nbrs (<= {EUCUT:.0f} m) {np.mean([len(x) for x in NBe]):.1f}', flush=True)

# ---------- daily aggregates: flow mean, flow intra-day std, occ, speed, hourly profile (24) ; valid if >=80 % good steps
ND = (pd.Timestamp(f'{YEAR + 1}-01-01') - pd.Timestamp(f'{YEAR}-01-01')).days
Sf, Sf2, So, Ss, Cs, C = (np.zeros((ND, n)) for _ in range(6)); H = np.zeros((ND, n, 24), np.float32)
for rb in pq.ParquetFile(f'{P}/data/gomo/traffic_{YEAR}.parquet').iter_batches(batch_size=20_000_000):
    d = rb.to_pandas(); s = d.sensor.map(col).fillna(-1).astype(int).values; day = d.t.values // 96
    ok = (s >= 0) & (day >= 0) & (day < ND) & (d.err.values == 0) & ((d.interp.values & 4) == 0) & (d.flow.values >= 0)
    s, day, dd = s[ok], day[ok], d[ok]; f = dd.flow.values.astype(float)
    np.add.at(Sf, (day, s), f); np.add.at(Sf2, (day, s), f * f); np.add.at(C, (day, s), 1)
    np.add.at(So, (day, s), np.maximum(dd.occ.values, 0)); sp = dd.speed.values > 0
    np.add.at(Ss, (day[sp], s[sp]), dd.speed.values[sp]); np.add.at(Cs, (day[sp], s[sp]), 1)
    np.add.at(H, (day, s, (dd.t.values % 96) // 4), f / 4)
valid = C >= 0.8 * 96; F = np.where(valid, Sf / np.maximum(C, 1), np.nan)
Fsd = np.sqrt(np.maximum(Sf2 / np.maximum(C, 1) - (Sf / np.maximum(C, 1)) ** 2, 0))
valid &= ~(Fsd < 1.0) | (F < 1)  # stuck sensor (constant non-zero flow all day) -> invalid
F = np.where(valid, F, np.nan); O = np.where(valid, So / np.maximum(C, 1), np.nan); Sp = np.where(Cs > 0.5 * 96, Ss / np.maximum(Cs, 1), np.nan)
wd = (pd.Timestamp(f'{YEAR}-01-01').day_of_week + np.arange(ND)) % 7

# ---------- (b) detection ratio: annual same-weekday median, day factor per district; then PRE-window baselines per event
med = np.full((7, n), np.nan)
for k in range(7): med[k] = np.nanmedian(F[wd == k], 0)
R0 = F / np.where(med[wd] > 1, med[wd], np.nan)
dfac = np.ones((ND, n))
for dct in np.unique(dist_):
    m = dist_ == dct; dfac[:, m] = np.nanmedian(R0[:, m], 1)[:, None]
dfac = np.where(np.isfinite(dfac) & (dfac > 0.2), dfac, np.nanmedian(R0, 1)[:, None])
Rd = R0 / dfac


def pre_base(k, st):
    pre = np.arange(max(0, st - PREW), st); b = np.full(7, np.nan)
    for w in range(7):
        x = F[pre[wd[pre] == w], k] / dfac[pre[wd[pre] == w], k]; x = x[~np.isnan(x)]
        if len(x) >= 3: b[w] = np.median(x)
    return b


def window_stats(j, st, en, sets):
    """Everything for sensor j over days [st, en] with pre-window baselines. Returns None if unusable."""
    days = np.arange(st, en + 1); bj = pre_base(j, st)
    if np.isnan(bj).sum() > 1 or np.nanmin(bj) < 5: return None
    vd = days[~np.isnan(F[days, j]) & ~np.isnan(bj[wd[days]])]
    if len(vd) < MINDAYS: return None
    adj = lambda k, b: F[vd, k] / dfac[vd, k] - b[wd[vd]]
    rj = (F[vd, j] / dfac[vd, j]) / bj[wd[vd]]; loss = -np.nansum(adj(j, bj))
    pre = np.arange(max(0, st - PREW), st); pre = pre[valid[pre, j]]
    prof_pre = np.nanmean(H[pre, j], 0) if len(pre) else np.full(24, np.nan); prof_ev = np.nanmean(H[vd, j], 0)
    shape = float(np.corrcoef(prof_pre, prof_ev)[0, 1]) if np.nanstd(prof_ev) > 1e-6 and np.nanstd(prof_pre) > 1e-6 else np.nan
    o_r = np.nanmedian(O[vd, j]) / max(np.nanmedian(O[pre, j]), 1e-6) if len(pre) else np.nan
    s_r = np.nanmedian(Sp[vd, j]) / max(np.nanmedian(Sp[pre, j]), 1e-6) if len(pre) and not np.isnan(Sp[pre, j]).all() else np.nan
    res = dict(days=int(len(vd)), r_med=float(np.nanmedian(rj)), loss=float(loss), shape_corr=shape, occ_ratio=float(o_r), speed_ratio=float(s_r))
    for nm, NB in sets.items():
        comp, gain_all, gain_comp, tested = [], 0.0, 0.0, 0
        for k in NB[j]:
            bk = pre_base(k, st)
            if np.isnan(bk).sum() > 1: continue
            x = (F[vd, k] / dfac[vd, k]) / bk[wd[vd]]; m = ~np.isnan(x)
            if m.sum() < .5 * len(vd): continue
            tested += 1; g = np.nansum(adj(k, bk)); gain_all += g
            if (x[m] > RISE).sum() >= .5 * len(vd): comp.append(int(ids[k])); gain_comp += g
        res[nm] = dict(n_tested=tested, n_comp=len(comp), comp=comp, gain_all=float(gain_all), gain_comp=float(gain_comp))
    return res


sets = {'net': NBn, 'euc': NBe}; rng = np.random.default_rng(0); events = []
for j in range(n):
    low = Rd[:, j] < DROP; d = 0
    while d < ND:
        if not low[d]: d += 1; continue
        st = en = d; gap = 0; d += 1
        while d < ND and gap <= 1:
            if low[d]: en = d; gap = 0
            elif np.isnan(Rd[d, j]): gap += 1
            else: break
            d += 1
        if st < 28 or (~np.isnan(Rd[st:en + 1, j])).sum() < MINDAYS: continue
        ev = window_stats(j, st, en, sets)
        if ev is None or ev['r_med'] >= DROP: continue
        Lw = en - st + 1; pl = []
        for _ in range(NPL * 6):
            s2 = int(rng.integers(28, ND - Lw))
            if s2 + Lw >= st - 14 and s2 <= en + 14: continue
            if np.nanmedian(Rd[s2:s2 + Lw, j]) < 0.8: continue
            w = window_stats(j, s2, s2 + Lw - 1, sets)
            if w is not None: pl.append(w)
            if len(pl) >= NPL: break
        t0 = pd.Timestamp(f'{YEAR}-01-01')
        events.append(dict(id=int(ids[j]), name=names[j], district=float(dist_[j]),
                           start=str(t0 + pd.Timedelta(days=st))[:10], end=str(t0 + pd.Timedelta(days=en))[:10],
                           near_zero=ev['r_med'] < 0.05, ev=ev, placebo=pl))

# ---------- summary: event vs placebo, network vs euclid, conservation, fault screen
def summ(evs, tag):
    rows = []
    for e in evs:
        if not e['placebo']: continue
        for nm in sets:
            a = e['ev'][nm]; p = e['placebo']
            rows.append(dict(set=nm, comp_ev=a['n_comp'] > 0, comp_pl=np.mean([x[nm]['n_comp'] > 0 for x in p]),
                             ncomp_ev=a['n_comp'], ncomp_pl=np.mean([x[nm]['n_comp'] for x in p]),
                             cons_all=a['gain_all'] / max(e['ev']['loss'], 1e-6), cons_comp=a['gain_comp'] / max(e['ev']['loss'], 1e-6),
                             gain_all_pl=np.mean([x[nm]['gain_all'] for x in p]) / max(e['ev']['loss'], 1e-6)))
    d = pd.DataFrame(rows); out = {}
    if not len(d): return out
    print(f'  [{tag}] events with placebo: {len(d) // len(sets)}')
    for nm, g in d.groupby('set'):
        o = dict(n=len(g), P_comp_event=float(g.comp_ev.mean()), P_comp_placebo=float(g.comp_pl.mean()),
                 ncomp_event=float(g.ncomp_ev.mean()), ncomp_placebo=float(g.ncomp_pl.mean()),
                 conservation_all_median=float(g.cons_all.median()), conservation_all_placebo_median=float(g.gain_all_pl.median()),
                 conservation_comp_median=float(g.cons_comp[g.comp_ev].median()) if g.comp_ev.any() else None)
        out[nm] = o
        print(f'    {nm}: P(comp) event {o["P_comp_event"]:.2f} vs placebo {o["P_comp_placebo"]:.2f} | #comp {o["ncomp_event"]:.2f} vs {o["ncomp_placebo"]:.2f}'
              f' | gain_all/loss median {o["conservation_all_median"]:+.2f} (placebo {o["conservation_all_placebo_median"]:+.2f})'
              f' | gain_comp/loss {o["conservation_comp_median"]}')
    return out


clean = [e for e in events if not e['near_zero'] and (np.isnan(e['ev']['shape_corr']) or e['ev']['shape_corr'] >= 0.8)]
print(f'{YEAR}: drop events >= {MINDAYS} d: {len(events)}  (near_zero {sum(e["near_zero"] for e in events)}, '
      f'shape-preserving & not near-zero: {len(clean)})')
S = dict(all=summ(events, 'all'), clean=summ(clean, 'clean (shape>=0.8, not near-zero)'),
         near_zero=summ([e for e in events if e['near_zero']], 'near-zero'))
top = sorted([e for e in clean if e['ev']['net']['n_comp'] > 0], key=lambda e: -e['ev']['days'])[:20]
for e in top: print(f"    {e['id']:6d} {e['name'][:55]:55s} {e['start']}..{e['end']} r {e['ev']['r_med']:.2f} shape {e['ev']['shape_corr']:.2f}"
                    f" occ {e['ev']['occ_ratio']:.2f} spd {e['ev']['speed_ratio']:.2f} comp {e['ev']['net']['n_comp']} cons {e['ev']['net']['gain_comp'] / max(e['ev']['loss'], 1):+.2f}")
json.dump(dict(params=dict(DROP=DROP, RISE=RISE, MINDAYS=MINDAYS, NETCUT=NETCUT, EUCUT=EUCUT, PREW=PREW, NPL=NPL), n_sensors=n,
               summary=S, events=events), open(f'{P}/results/103_events_v2_{YEAR}_n{int(NETCUT)}_e{int(EUCUT)}.json', 'w'), default=float)
