"""Shared utilities: data split, graph corruption, detection metrics."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

N = 207
T = 34272
TR, VA = int(T * 0.7), int(T * 0.8)   # chronological 70/10/20


def load():
    A = np.load('data/adj_ref.npy'); V = np.load('data/speed.npy'); D = np.load('data/road_dist.npy')
    loc = pd.read_csv('ext/DCRNN/data/sensor_graph/graph_sensor_locations.csv')
    lat, lon = np.radians(loc.latitude.values), np.radians(loc.longitude.values)
    dlat = lat[:, None] - lat[None]; dlon = lon[:, None] - lon[None]
    h = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin(dlon / 2) ** 2
    E = 2 * 6371 * np.arcsin(np.sqrt(h))  # km
    return A, V, D, E


OFF = ~np.eye(N, dtype=bool)


def corrupt(A, mode, p, seed, sampling='random', E=None):
    """mode: 'delete' or 'add'. Returns (A_corrupt, label_mask) where label_mask marks
    corrupted entries among the *candidate set* used for detection.
    delete -> candidates = non-edges of A_c (off-diag); positives = deleted edges
    add    -> candidates = edges of A_c (off-diag);     positives = added edges"""
    rng = np.random.default_rng(seed)
    Ac = A.copy(); edges = np.argwhere((A > 0) & OFF); k = int(round(p * len(edges)))
    lab = np.zeros_like(A, dtype=bool)
    if mode == 'delete':
        if sampling == 'random':
            sel = edges[rng.choice(len(edges), k, replace=False)]
        else:  # distance-matched: delete preferentially SHORT-euclid edges? keep uniform -> same as random
            sel = edges[rng.choice(len(edges), k, replace=False)]
        Ac[sel[:, 0], sel[:, 1]] = 0; lab[sel[:, 0], sel[:, 1]] = True
        cand = (Ac == 0) & OFF
    else:
        non = np.argwhere((A == 0) & OFF)
        if sampling == 'random':
            sel = non[rng.choice(len(non), k, replace=False)]
        else:  # match Euclidean distance histogram of true edges
            de = E[edges[:, 0], edges[:, 1]]; dn = E[non[:, 0], non[:, 1]]
            bins = np.quantile(de, np.linspace(0, 1, 11)); bins[-1] += 1e-9
            sel = []
            per = np.diff(np.linspace(0, k, 11).round().astype(int))
            for b in range(10):
                pool = np.where((dn >= bins[b]) & (dn < bins[b + 1]))[0]
                sel += list(rng.choice(pool, min(per[b], len(pool)), replace=False))
            sel = non[np.array(sel)]
        w = A[(A > 0) & OFF]
        Ac[sel[:, 0], sel[:, 1]] = rng.choice(w, len(sel)); lab[sel[:, 0], sel[:, 1]] = True
        cand = (Ac > 0) & OFF
    return Ac, lab, cand


def detect_metrics(score, lab, cand, mode, Ks=(None,)):
    """score: higher = more likely a TRUE edge. For 'add' we flag low scores; for 'delete' high."""
    s = score[cand]; y = lab[cand]
    s = -s if mode == 'add' else s
    s = s + 1e-9 * np.random.default_rng(0).standard_normal(len(s))  # tie-break
    out = {'AUPRC': average_precision_score(y, s), 'base_rate': y.mean()}
    k = int(y.sum()); top = np.argsort(-s)[:k]; out['P@K'] = y[top].mean()
    return out
