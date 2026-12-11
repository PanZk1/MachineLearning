"""External ground truth for road-closure interventions: Madrid "Tráfico Calle 30. Histórico de trabajos planificados"
(datos.madrid.es dataset 300202, 2016–2025, CSVs in data/madrid_works/) joined to GO-MO sensors and validated on the
traffic data.

Join.  A works record gives a carriageway code and a PK range, e.g. 12RH00–12RH98 = carriageway RH, km 12.00–12.98.
GO-MO sensors of element_type 'other' carry the same code in internal_code (05FT10PM01 = carriageway FT, km 5.10), so
a record hits a sensor iff same carriageway and min(pk0, pk1) <= pk <= max(pk0, pk1).  (The 327 'M30' sensors use a
different code, PMxxxxx, and are not joined here.)

Validation.  Planned windows (mostly 07:00 -> 07:00 next day) are permits, not actual closures.  For every
(sensor, full-section closure, day) we compare each hour of the window with the same hour on the same weekday over the
previous 4 weeks without any planned closure at that sensor (median baseline).  The closure is CONFIRMED when at least
MINH consecutive hours carry < DROP x baseline flow (baseline >= MINBASE veh/h so that near-empty night hours do not
count), FAULT when the sensor reports nothing usable that day, otherwise NOT_OBSERVED.  Placebo: the same test on a
random non-closure day of the same sensor and weekday.

Usage: 106_calle30_truth.py YEAR [YEAR ...]  ->  results/106_calle30_truth_YEAR.json + data/madrid_works/closures_YEAR.csv
"""
import sys, io, re, glob, json, numpy as np, pandas as pd, pyarrow.parquet as pq

P = '/home/pzhou27/project/ML_task'
DROP, MINH, MINBASE, NBASE = 0.2, 2, 30.0, 4
DROPS = (0.05, 0.1, 0.2)            # v2: longest low run recorded for each threshold -> criterion chosen against placebo
RX = r'^(\d{2})([A-Z]{2})(\d{2})'


def load_works():
    dfs = []
    for f in sorted(glob.glob(f'{P}/data/madrid_works/300202-*.csv')):
        raw = open(f, 'rb').read()
        for enc in ('utf-8-sig', 'latin1'):
            try:
                txt = raw.decode(enc); break
            except UnicodeDecodeError:
                pass
        dfs.append(pd.read_csv(io.StringIO(txt), sep=';', dtype=str))
    w = pd.concat(dfs, ignore_index=True)
    w.columns = ['calzada', 'pk0', 'pk1', 'sistema', 'tipo', 't0', 't1']
    w = w.drop_duplicates()
    w['t0'] = pd.to_datetime(w.t0, dayfirst=True, errors='coerce'); w['t1'] = pd.to_datetime(w.t1, dayfirst=True, errors='coerce')
    a = w.pk0.astype(str).str.extract(RX + '$'); b = w.pk1.astype(str).str.extract(RX + '$')
    w['cz'] = a[1]; w['p0'] = a[0].astype(float) + a[2].astype(float) / 100; w['p1'] = b[0].astype(float) + b[2].astype(float) / 100
    ok = w.cz.notna() & (a[1] == b[1]) & w.t0.notna() & w.t1.notna() & (w.t1 > w.t0)
    return w[ok].reset_index(drop=True)


def load_sensors():
    m = pd.read_csv(f'{P}/data/gomo/raw/traffic_sensors.csv')
    o = m[m.element_type == 'other'].copy()
    s = o.internal_code.astype(str).str.extract(RX)
    o['cz'] = s[1]; o['p'] = s[0].astype(float) + s[2].astype(float) / 100
    return o[o.cz.notna()].reset_index(drop=True)


def join(w, o):
    rows = []
    for _, r in o.iterrows():
        x = w[(w.cz == r.cz) & (np.minimum(w.p0, w.p1) <= r.p) & (np.maximum(w.p0, w.p1) >= r.p)]
        for _, y in x.iterrows():
            rows.append((int(r.id), r.cz, r.p, y.tipo, y.sistema, y.t0, y.t1))
    return pd.DataFrame(rows, columns=['sensor', 'cz', 'pk', 'tipo', 'sistema', 't0', 't1'])


def hourly(year, sensors):
    """sensor -> hourly flow (veh/h, NaN if any 15-min step missing / error / interpolated), index = hour of year."""
    t0 = pd.Timestamp(f'{year}-01-01'); nh = int((pd.Timestamp(f'{year + 1}-01-01') - t0) / pd.Timedelta('1h'))
    tb = pq.read_table(f'{P}/data/gomo/traffic_{year}.parquet', filters=[('sensor', 'in', list(map(int, sensors)))],
                       columns=['sensor', 't', 'flow', 'err', 'interp']).to_pandas()
    good = (tb.err == 0) & ((tb.interp & 4) == 0) & (tb.flow >= 0)
    tb = tb[good]; tb['h'] = tb.t // 4
    g = tb.groupby(['sensor', 'h']).flow.agg(['sum', 'count'])
    g = g[g['count'] == 4]['sum']                                     # complete hours only
    out = {}
    for s, x in g.groupby(level=0):
        v = np.full(nh, np.nan); hh = x.index.get_level_values(1).values; hh = hh[hh < nh]
        v[hh] = x.values[:len(hh)]; out[int(s)] = v
    return out, t0, nh


def test_day(v, h0, closed_h, rng_hours):
    """v hourly series; h0 = first hour of the 24 h window. Returns status, n_low_consecutive, baseline-sum."""
    win = v[h0:h0 + 24]
    if np.isnan(win).mean() > 0.5:
        return 'FAULT', 0, np.nan
    base = []
    for k in range(1, 12):                                           # previous same weekdays, skip planned closures
        hb = h0 - 168 * k
        if hb < 0 or len(base) == NBASE: break
        if closed_h[hb:hb + 24].any(): continue
        base.append(v[hb:hb + 24])
    if len(base) < 2:
        return 'NO_BASE', 0, np.nan
    b = np.nanmedian(np.array(base), 0)
    runs = {}
    for d in DROPS:
        low = (b >= MINBASE) & (win < d * b)
        run = best = 0
        for x in low:
            run = run + 1 if x else 0; best = max(best, run)
        runs[d] = best
    best = runs[DROP]
    return ('CONFIRMED' if best >= MINH else 'NOT_OBSERVED'), runs, float(np.nansum(b))


def main(year, w, o, rng):
    h = join(w, o)
    c = h[(h.tipo == 'Cierre de tramo') & (h.t0.dt.year == year)].copy()
    V, t0, nh = hourly(year, c.sensor.unique())
    res, plc = [], []
    for s, cs in c.groupby('sensor'):
        if s not in V: continue
        v = V[s]
        closed_h = np.zeros(nh + 24, bool)
        for _, r in cs.iterrows():
            a = int((r.t0 - t0) / pd.Timedelta('1h')); b = int((r.t1 - t0) / pd.Timedelta('1h'))
            closed_h[max(a, 0):max(min(b, nh), 0)] = True
        days = set()
        for _, r in cs.iterrows():                                   # one test per planned day (window split in 24 h)
            a = int((r.t0 - t0) / pd.Timedelta('1h')); b = int((r.t1 - t0) / pd.Timedelta('1h'))
            for h0 in range(a, min(b, nh - 24) + 1, 24):
                if h0 < 0 or h0 in days: continue
                days.add(h0)
                st, nlow, bs = test_day(v, h0, closed_h, None)
                res.append(dict(sensor=int(s), cz=cs.cz.iloc[0], h0=h0, date=str((t0 + pd.Timedelta(hours=h0)).date()),
                                plan_days=float((r.t1 - r.t0) / pd.Timedelta('1D')), status=st, base=bs,
                                **({f'run{d}': (nlow[d] if isinstance(nlow, dict) else 0) for d in DROPS})))
        # placebo: same number of random open days, same weekday hour-of-day alignment (07:00)
        free = [h0 for h0 in range(24 * 7 * 5 + 7, nh - 24, 24) if not closed_h[h0:h0 + 24].any()]
        for h0 in rng.choice(free, size=min(len(days), len(free)), replace=False) if free else []:
            st, nlow, bs = test_day(v, int(h0), closed_h, None)
            plc.append(dict(sensor=int(s), cz=cs.cz.iloc[0], h0=int(h0), status=st,
                            **({f'run{d}': (nlow[d] if isinstance(nlow, dict) else 0) for d in DROPS})))
    R, Q = pd.DataFrame(res), pd.DataFrame(plc)
    R.to_csv(f'{P}/data/madrid_works/closures_{year}.csv', index=False)
    Q.to_csv(f'{P}/data/madrid_works/placebo_{year}.csv', index=False)
    # v2 grid: threshold x min hours x co-location (another tested sensor on the same carriageway low the same day)
    grid = []
    for D_ in (R, Q):
        D_['valid'] = D_.status.isin(['CONFIRMED', 'NOT_OBSERVED'])
    for d in DROPS:
        for mh in (2, 3, 4, 6):
            for co in (False, True):
                out = {}
                for nm, D_ in (('plan', R), ('placebo', Q)):
                    V_ = D_[D_.valid].copy(); hit = V_[f'run{d}'] >= mh
                    if co:
                        V_['hit'] = hit
                        k = V_[V_.hit].groupby(['cz', 'h0']).sensor.nunique()
                        multi = set(k[k >= 2].index)
                        hit = hit & pd.Series([(c, h) in multi for c, h in zip(V_.cz, V_.h0)], index=V_.index)
                    out[nm] = (float(hit.mean()) if len(V_) else float('nan'), int(hit.sum()), int(len(V_)))
                grid.append(dict(drop=d, min_h=mh, coloc=co, plan_rate=out['plan'][0], plan_hits=out['plan'][1],
                                 n_plan=out['plan'][2], placebo_rate=out['placebo'][0], placebo_hits=out['placebo'][1],
                                 n_placebo=out['placebo'][2]))
    def rate(D):
        D = D[D.status.isin(['CONFIRMED', 'NOT_OBSERVED'])]
        return float((D.status == 'CONFIRMED').mean()) if len(D) else float('nan'), int(len(D))
    rc, nc = rate(R); rp, npl = rate(Q)
    R['long'] = R.plan_days >= 7
    summ = dict(year=year, n_sensors=int(R.sensor.nunique()), n_tests=int(len(R)),
                status_counts=R.status.value_counts().to_dict(),
                confirm_rate=rc, n_valid=nc, placebo_confirm_rate=rp, placebo_n=npl,
                confirm_rate_long_plans=rate(R[R.long])[0], n_long=int(R.long.sum()),
                confirmed_per_sensor=R[R.status == 'CONFIRMED'].groupby('sensor').size().describe().to_dict(),
                params=dict(DROP=DROP, MINH=MINH, MINBASE=MINBASE, NBASE=NBASE), grid=grid)
    json.dump(summ, open(f'{P}/results/106_calle30_truth_{year}.json', 'w'), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str), flush=True)


if __name__ == '__main__':
    w, o = load_works(), load_sensors(); rng = np.random.default_rng(0)
    for y in map(int, sys.argv[1:]):
        main(y, w, o, rng)
