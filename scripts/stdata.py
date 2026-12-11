"""Shared data protocol of the forecasting experiments (82 DCRNN, 84 scenario eval, 85 model zoo, 95 frozen real-error eval).
One place for: dataset loading, temporal aggregation, chronological split, 12->12 windows, calendar profile.

Datasets
  PEMS04 / PEMS08  ASTGCN release, flow channel, 5-min base, 307 / 170 freeway detectors; graph = distance.csv rows
                   (directed pairs); split 60/20/20.  PEMS04 starts Mon 2018-01-01, PEMS08 Fri 2016-07-01.
  gomo             GO-MO Madrid main slice data/gomo/slice_h1_c500_dense (Jan-Jun 2024, 500 sensors, 15-min base,
                   true directed OSM graph from 33_gomo_slice.py); split 70/10/20.  Starts Mon 2024-01-01.
  gomo_TAG         another slice data/gomo/slice_TAG (start date from its meta.json).
Aggregation to DT: mean over the non-missing (non-zero) base steps of each block; an empty block = 0 = missing.
Windows: origin t uses inputs t-11..t and targets t+1..t+12; a window belongs to a split only if all 24 steps do.
Calendar profile (RESID=1 and the regime strata): train-period mean per node x calendar class (day of week; public
holiday -> Sunday class; school break / bridge weekday -> Saturday class) x time of day; fallbacks node x tod, node mean.
Bit-identical to the inline code the scripts had before 2026-12-02 (scripts/check_stdata.py)."""
import json, numpy as np, pandas as pd
from types import SimpleNamespace

P = '/home/pzhou27/project/ML_task'
MAIN_SLICE = 'h1_c500_dense'
START = {'PEMS04': '2018-01-01', 'PEMS08': '2016-07-01', 'gomo': '2024-01-01'}
HOL = {'PEMS04': ['2018-01-01', '2018-01-15', '2018-02-19'], 'PEMS08': ['2016-07-04'],
       'gomo': ['2024-01-01', '2024-01-06', '2024-03-28', '2024-03-29', '2024-05-01', '2024-05-02', '2024-05-15']}
BRK = {'gomo': [('2024-01-01', '2024-01-07'), ('2024-03-22', '2024-04-01'), ('2024-05-03', '2024-05-03')]}


def slice_dir(DS):
    return f'{P}/data/gomo/slice_' + (DS[5:] if DS.startswith('gomo_') else MAIN_SLICE)


def load_raw(DS):
    """Base-resolution data. Returns V (T0, N) float32 with 0 = missing, binary directed W (N, N), BASE minutes,
    SPLIT (train end, val end) fractions, S slice dir (None for PEMS)."""
    if DS.startswith('PEMS'):
        V = np.load(f'{P}/data/pems_raw/astgcn/data/{DS}/pems{DS[-2:]}.npz')['data'][..., 0].astype(np.float32)
        N = V.shape[1]; E = pd.read_csv(f'{P}/data/pems_raw/astgcn/data/{DS}/distance.csv')
        W = np.zeros((N, N), np.float32); W[E['from'].values, E['to'].values] = 1.0
        return V, W, 5, (.6, .8), None
    S = slice_dir(DS); V = np.load(f'{S}/flow.npy').astype(np.float32)
    W = (np.load(f'{S}/graph.npz')['W'] > 0).astype(np.float32)
    return V, W, 15, (.7, .8), S


def aggregate(V, BASE, DT):
    assert DT % BASE == 0, (DT, BASE); k = DT // BASE; N = V.shape[1]; T0 = (len(V) // k) * k
    B = V[:T0].reshape(-1, k, N); cnt = (B > 0).sum(1)
    return np.where(cnt > 0, B.sum(1) / np.maximum(cnt, 1), 0.0).astype(np.float32)


def load(DS, DT):
    """Everything the forecasting scripts share. Fields: V W N T DT SPD tod data TR VA idx itr iva ite S BASE SPLIT."""
    V0, W, BASE, SPLIT, S = load_raw(DS); V = aggregate(V0, BASE, DT); T, N = V.shape; SPD = 1440 // DT
    tod = (np.arange(T) % SPD) / SPD
    data = np.stack([V, np.broadcast_to(tod[:, None], V.shape)], -1).astype(np.float32)  # model input [value, time-of-day]
    TR, VA = int(T * SPLIT[0]), int(T * SPLIT[1])
    idx = np.arange(11, T - 12); itr = idx[idx + 12 < TR]; iva = idx[(idx - 11 >= TR) & (idx + 12 < VA)]; ite = idx[idx - 11 >= VA]
    return SimpleNamespace(V=V, W=W, N=N, T=T, DT=DT, SPD=SPD, tod=tod, data=data, TR=TR, VA=VA, idx=idx, itr=itr, iva=iva,
                           ite=ite, S=S, BASE=BASE, SPLIT=SPLIT)


def timestamps(DS, T, DT, S=None):
    if DS.startswith('gomo_'):
        m = json.load(open(f'{S or slice_dir(DS)}/meta.json')); t0 = pd.Timestamp(m['year'], m['m0'], 1)
    else:
        t0 = pd.Timestamp(START['gomo' if DS.startswith('gomo') else DS])
    return t0 + pd.to_timedelta(np.arange(T) * DT, 'min')


def calendar_profile(DS, V, DT, TR, S=None):
    """V (T, N) aggregated values, 0 = missing. Returns PROF (T, N) float32, Rres = V - PROF on observed (0 elsewhere),
    rsd (N,) train residual sd per node, PEAK (T,) bool weekday 07-10 / 17-20 h (not holidays), dow (T,)."""
    T, N = V.shape; SPD = 1440 // DT; dkey = DS if DS.startswith('PEMS') else 'gomo'
    ts = timestamps(DS, T, DT, S); day = ts.normalize(); dow = ts.dayofweek.values; tix = np.arange(T) % SPD
    hol = np.asarray(day.isin(pd.to_datetime(HOL.get(dkey, [])))); brk = np.zeros(T, bool)
    for a_, b_ in BRK.get(dkey, []): brk |= np.asarray((day >= a_) & (day <= b_))
    ccls = np.where(hol, 6, np.where(brk & (dow < 5), 5, dow)); key = ccls * SPD + tix; OBS = V > 0
    s_ = np.zeros((7 * SPD, N)); n_ = np.zeros((7 * SPD, N)); np.add.at(s_, key[:TR], np.where(OBS[:TR], V[:TR], 0)); np.add.at(n_, key[:TR], OBS[:TR])
    st_ = np.zeros((SPD, N)); nt_ = np.zeros((SPD, N)); np.add.at(st_, tix[:TR], np.where(OBS[:TR], V[:TR], 0)); np.add.at(nt_, tix[:TR], OBS[:TR])
    ft_ = np.where(nt_ > 0, st_ / np.maximum(nt_, 1), (V[:TR] * OBS[:TR]).sum(0) / np.maximum(OBS[:TR].sum(0), 1))
    PROF = np.where(n_ > 0, s_ / np.maximum(n_, 1), ft_[np.arange(7 * SPD) % SPD])[key].astype(np.float32)
    Rres = np.where(OBS, V - PROF, 0.0).astype(np.float32)
    rsd = np.array([Rres[:TR, n][OBS[:TR, n]].std() + 1e-6 if OBS[:TR, n].any() else 1.0 for n in range(N)], np.float32)
    hr = tix * DT / 60; PEAK = (dow < 5) & ~hol & (((hr >= 7) & (hr < 10)) | ((hr >= 17) & (hr < 20)))
    return PROF, Rres, rsd, PEAK, dow

