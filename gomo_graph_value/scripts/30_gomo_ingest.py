"""Stream one GO-MO yearly CSV (sorted by sensor, then time) into a compact Parquet file, 5M rows at a time,
then write a per-sensor x per-month quality table.
t = 15-min step index since Jan 1 of YEAR; is_interpolated -> 3-bit mask (intensity=4, occupancy=2, speed=1);
read_error N/E/S -> 0/1/2 (3 = other).
Usage: 30_gomo_ingest.py YEAR CSV  ->  data/gomo/traffic_YEAR.parquet, results/30_quality_YEAR.npz"""
import sys, time, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
P = '/home/pzhou27/project/ML_task'
YEAR, src = int(sys.argv[1]), sys.argv[2]
t0 = pd.Timestamp(f'{YEAR}-01-01'); out = f'{P}/data/gomo/traffic_{YEAR}.parquet'
schema = pa.schema([('sensor', pa.int32()), ('t', pa.int32()), ('flow', pa.int32()), ('occ', pa.int16()),
                    ('speed', pa.int16()), ('err', pa.int8()), ('interp', pa.int8())])
w = pq.ParquetWriter(out, schema, compression='zstd'); n = 0; tic = time.time()
for c in pd.read_csv(src, chunksize=5_000_000, dtype={'sensor_id': 'int64', 'read_error': str, 'is_interpolated': str}):
    t = ((pd.to_datetime(c.entry_date) - t0) // pd.Timedelta('15min')).astype('int32').to_numpy()
    ip = c.is_interpolated.fillna('0').astype(str).str.zfill(3)
    mask = sum((ip.str[k] == '1').to_numpy(bool).astype(np.int8) * (4 >> k) for k in range(3)).astype(np.int8)
    err = c.read_error.map({'N': 0, 'E': 1, 'S': 2}).fillna(3).astype('int8').to_numpy()
    tb = pa.table({'sensor': c.sensor_id.astype('int32').to_numpy(), 't': t,
                   'flow': c.traffic_intensity.fillna(-1).astype('int32').to_numpy(),
                   'occ': c.sensor_occupancy.fillna(-1).astype('int16').to_numpy(),
                   'speed': c.avg_speed.fillna(-1).astype('int16').to_numpy(), 'err': err, 'interp': mask}, schema=schema)
    w.write_table(tb); n += len(c)
    print(f'{n/1e6:.0f}M rows  sensor {c.sensor_id.iloc[-1]}  {time.time()-tic:.0f}s', flush=True)
w.close(); print('ingest done', n, out, flush=True)

# ---- quality: fraction of 15-min steps per month with a good flow reading (present, no error, not interpolated)
ids = pd.read_csv(f'{P}/data/gomo/raw/traffic_sensors.csv').id.values; col = {s: k for k, s in enumerate(ids)}
mstart = np.array([(pd.Timestamp(f'{YEAR}-{m:02d}-01') - t0) // pd.Timedelta('15min') for m in range(1, 13)]
                  + [(pd.Timestamp(f'{YEAR + 1}-01-01') - t0) // pd.Timedelta('15min')])
steps = np.diff(mstart); N = len(ids)
present, good, spd = (np.zeros((N, 12)) for _ in range(3))
for rb in pq.ParquetFile(out).iter_batches(batch_size=10_000_000):
    d = rb.to_pandas(); s = d.sensor.map(col).fillna(-1).astype(int).values
    m = np.searchsorted(mstart, d.t.values, side='right') - 1
    ok = (s >= 0) & (m >= 0) & (m < 12); s, m, d = s[ok], m[ok], d[ok]
    np.add.at(present, (s, m), 1)
    np.add.at(good, (s, m), (d.err.values == 0) & ((d.interp.values & 4) == 0) & (d.flow.values >= 0))
    np.add.at(spd, (s, m), d.speed.values > 0)
present, good, spd = (x / steps for x in (present, good, spd))
print('month  present>=.95  good>=.95  speed>=.5')
for m in range(12): print(f'{m+1:5d}  {(present[:, m] >= .95).sum():12d}  {(good[:, m] >= .95).sum():9d}  {(spd[:, m] >= .5).sum():9d}')
for a in range(10):
    if a <= 7 < a + 3: continue  # skip windows containing August
    print(f'  months {a+1:2d}-{a+3:2d}: sensors good>=.95 in all three = {int((good[:, a:a+3].min(1) >= .95).sum())}')
np.savez(f'{P}/results/30_quality_{YEAR}.npz', ids=ids, present=present, good=good, spd=spd)
