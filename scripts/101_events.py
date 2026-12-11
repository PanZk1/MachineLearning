"""City-wide catalogue of candidate topology-change events (closures / diversions) for one GO-MO year.
Input: data/gomo/traffic_YEAR.parquet (from 30_gomo_ingest.py).  All sensors, not only a slice.
1. Daily mean flow per sensor from GOOD readings (err==0, flow not interpolated, flow>=0); day kept if >=80 % good steps.
2. Ratio r[d,j] = flow / median of the same weekday over the year for sensor j, divided by the city-wide median ratio
   of day d (removes holidays, August, weather that hit the whole city).
3. DROP event: >= MINDAYS consecutive valid days with r < DROP (gaps of invalid days <= 1 allowed inside a run).
   r < 0.05 is flagged 'near_zero' (full closure OR sensor fault — not separable from flow alone).
4. Compensation: sensors within RADIUS m whose r > RISE on >= 50 % of the event's valid days (and r <= 1.1 in the
   28 days before) -> diversion candidates.  Event classes: 'diversion' (>=1 comp sensor), 'isolated'.
Output: results/101_events_YEAR.json (+ daily ratio matrix results/101_ratio_YEAR.npz for later use).
Usage: 101_events.py YEAR"""
import sys, json, numpy as np, pandas as pd, pyarrow.parquet as pq
P = '/home/pzhou27/project/ML_task'; YEAR = int(sys.argv[1])
DROP, RISE, MINDAYS, RADIUS = 0.6, 1.3, 3, 1500.0
meta = pd.read_csv(f'{P}/data/gomo/raw/traffic_sensors.csv'); ids = meta.id.values; col = {s: k for k, s in enumerate(ids)}; N = len(ids)
ND = (pd.Timestamp(f'{YEAR + 1}-01-01') - pd.Timestamp(f'{YEAR}-01-01')).days
S = np.zeros((ND, N)); C = np.zeros((ND, N))
for rb in pq.ParquetFile(f'{P}/data/gomo/traffic_{YEAR}.parquet').iter_batches(batch_size=20_000_000, columns=['sensor', 't', 'flow', 'err', 'interp']):
    d = rb.to_pandas(); ok = (d.err.values == 0) & ((d.interp.values & 4) == 0) & (d.flow.values >= 0)
    s = d.sensor.map(col).fillna(-1).astype(int).values; day = d.t.values // 96; ok &= (s >= 0) & (day >= 0) & (day < ND)
    np.add.at(S, (day[ok], s[ok]), d.flow.values[ok]); np.add.at(C, (day[ok], s[ok]), 1)
valid = C >= 0.8 * 96; F = np.where(valid, S / np.maximum(C, 1), np.nan)
wd = (pd.Timestamp(f'{YEAR}-01-01').dayofweek + np.arange(ND)) % 7
med = np.full((7, N), np.nan)
for k in range(7): med[k] = np.nanmedian(F[wd == k], 0)
R = F / np.where(med[wd] > 1, med[wd], np.nan)
city = np.nanmedian(R, 1); R = R / city[:, None]
np.savez_compressed(f'{P}/results/101_ratio_{YEAR}.npz', ids=ids, R=R.astype(np.float32), city=city, valid=valid)

xy = meta[['utm_x', 'utm_y']].values; Dm = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
events = []
for j in range(N):
    r = R[:, j]; low = r < DROP; d = 0
    while d < ND:
        if not low[d]: d += 1; continue
        st = d; en = d; gap = 0; d += 1
        while d < ND and gap <= 1:
            if low[d]: en = d; gap = 0
            elif np.isnan(r[d]): gap += 1
            else: break
            d += 1
        days = np.arange(st, en + 1); vd = days[~np.isnan(r[days])]
        if len(vd) < MINDAYS: continue
        near = np.nonzero((Dm[j] < RADIUS) & (np.arange(N) != j))[0]
        pre = np.arange(max(0, st - 28), st)
        comp = []
        for k in near:
            rk = R[vd, k]; m = ~np.isnan(rk)
            if m.sum() < 0.5 * len(vd) or (rk[m] > RISE).sum() < 0.5 * len(vd): continue
            if len(pre) and np.nanmedian(R[pre, k]) > 1.1: continue
            comp.append(dict(id=int(ids[k]), dist=float(Dm[j, k]), r=float(np.nanmedian(rk)), name=str(meta.name.iloc[k])))
        events.append(dict(id=int(ids[j]), name=str(meta.name.iloc[j]), type=str(meta.element_type.iloc[j]),
                           start=str(pd.Timestamp(f'{YEAR}-01-01') + pd.Timedelta(days=int(st)))[:10],
                           end=str(pd.Timestamp(f'{YEAR}-01-01') + pd.Timedelta(days=int(en)))[:10],
                           days=int(len(vd)), r_med=float(np.nanmedian(r[vd])), near_zero=bool(np.nanmedian(r[vd]) < 0.05),
                           n_near=int(len(near)), comp=sorted(comp, key=lambda c: -c['r']),
                           cls='diversion' if comp else 'isolated'))
ev = pd.DataFrame(events)
print(f'{YEAR}: sensors with valid data {int((valid.sum(0) > 30).sum())}, drop events {len(ev)}')
if len(ev):
    for c_, g in ev.groupby('cls'): print(f'  {c_:9s} {len(g):5d}  near_zero {g.near_zero.mean():.2f}  median days {g.days.median():.0f}')
    dv = ev[(ev.cls == 'diversion') & ~ev.near_zero].sort_values('days', ascending=False)
    print(dv[['id', 'name', 'start', 'end', 'days', 'r_med']].head(25).to_string())
json.dump(events, open(f'{P}/results/101_events_{YEAR}.json', 'w'), indent=1)
