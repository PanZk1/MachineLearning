"""Calendar features for GO-MO slices (Madrid city, 15-min steps).
FEAT=tod : [value, time-of-day]                                     (original DCRNN inputs, in_dim=2)
FEAT=cal : [value, time-of-day, day-of-week one-hot (7), public holiday, school break]  (in_dim=11)
Public holidays = national + Comunidad de Madrid + Madrid city (San Isidro 15 May, Almudena 9 Nov).
School break / reduced-activity = Comunidad de Madrid school calendar (Christmas, Semana Santa) plus bridge days
(puentes, e.g. Fri 3 May 2024 between the 1-2 May holidays and the weekend: flow 0.80 of normal); summer not marked.
All features are known in advance (calendar only, never traffic), so they cannot leak test information."""
import json, os, numpy as np, pandas as pd

HOLIDAYS = {2024: ['2024-01-01', '2024-01-06', '2024-03-28', '2024-03-29', '2024-05-01', '2024-05-02', '2024-05-15',
                   '2024-07-25', '2024-08-15', '2024-10-12', '2024-11-01', '2024-11-09', '2024-12-06', '2024-12-25']}
BREAKS = {2024: [('2024-01-01', '2024-01-07'), ('2024-03-22', '2024-04-01'), ('2024-05-03', '2024-05-03'),  # 3 May = puente
                 ('2024-12-21', '2024-12-31')]}
SPD = 96


def slice_meta(slice_dir):
    f = f'{slice_dir}/meta.json'
    return json.load(open(f)) if os.path.exists(f) else {'year': 2024, 'm0': 3, 'm1': 5}  # pre-meta slices were Mar-May


def step_dates(meta, T):
    return pd.Timestamp(f"{meta['year']}-{meta['m0']:02d}-01") + pd.to_timedelta(np.arange(T) * 15, 'min')


def build_inputs(V, meta, feat='tod'):
    """V: (T, N) raw values -> (T, N, F) float32, channel 0 = raw value (normalised later by the caller)."""
    T, N = V.shape; ts = step_dates(meta, T)
    cols = [(np.arange(T) % SPD) / SPD]
    if feat == 'cal':
        dow = ts.dayofweek.values; cols += [(dow == k).astype(float) for k in range(7)]
        day = ts.normalize()
        hol = np.asarray(day.isin(pd.to_datetime(HOLIDAYS[meta["year"]])), float)
        brk = np.zeros(T, bool)
        for a, b in BREAKS[meta['year']]: brk |= np.asarray((day >= a) & (day <= b))
        cols += [hol, brk.astype(float)]
    elif feat != 'tod':
        raise ValueError(feat)
    C = np.stack(cols, -1).astype(np.float32)  # (T, F-1)
    return np.concatenate([V[..., None].astype(np.float32), np.broadcast_to(C[:, None], (T, N, C.shape[1]))], -1)
