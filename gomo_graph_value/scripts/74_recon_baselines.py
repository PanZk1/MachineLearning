"""Non-learned baselines for broken-sensor reconstruction (same windows + same node masks as 72 TARGET=recon).
Target: the masked sensor's flow over the current 12 steps (t-11..t). Error only on masked, non-missing entries.
  HA           : the sensor's own time-of-week mean (train period)              -> needs its past history
  nbr_graph    : mean of currently observed true-graph neighbours (in + out), raw   -> no own history
  nbr_graph_sc : same, scaled by HA_i / HA_neighbours (level transfer)              -> needs own history
  knn_euclid   : mean of the K nearest observed sensors by straight-line distance, raw / scaled (no road graph)
  global_tow   : network-wide time-of-week mean (no spatial info, no own history) -> lower bound
Usage: 74_recon_baselines.py TAG [rates=0.1,0.3,0.5] [mseeds=0,1,2] -> results/cpiri_graph/<TAG>__recon_baselines.json"""
import sys, json, numpy as np
P = '/home/pzhou27/project/ML_task'; TAG = sys.argv[1]
RATES = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '0.1,0.3,0.5').split(',')]
MSEEDS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '0,1,2').split(',')]
S = f'{P}/data/gomo/slice_{TAG}'; K = 4; H = 12
V = np.load(f'{S}/flow.npy').astype(np.float64); T, N = V.shape; TR, VA = int(T * .7), int(T * .8)
tt = np.load(f'{S}/sundial_L336_s4_t.npy'); tt = tt[tt + H < T]; wte = np.nonzero(tt - 11 >= VA)[0]
g = np.load(f'{S}/graph.npz'); A = g['A']; U = A | A.T; xy = g['xy']
Eu = np.linalg.norm(xy[:, None] - xy[None], axis=-1); np.fill_diagonal(Eu, np.inf); order = np.argsort(Eu, 1)
tow = np.arange(T) % (96 * 7); obs = V > 0
HA = np.zeros((96 * 7, N));
for k in range(96 * 7):
    m = tow[:TR] == k; HA[k] = (V[:TR][m] * obs[:TR][m]).sum(0) / np.maximum(obs[:TR][m].sum(0), 1)
G = (HA * 1.0).mean(1)  # network-wide tow profile
idx = tt[wte][:, None] + np.arange(-11, 1)[None]  # (W, 12) time indices
Y = V[idx]  # (W, 12, N)
hav = HA[tow[idx]]  # (W, 12, N)


def nbr_est(avail, nbrs, scale):
    """avail (W, N) bool observed sensors; nbrs: list of neighbour index arrays per node."""
    out = np.full(Y.shape, np.nan)
    for i in range(N):
        nb = nbrs[i]
        if len(nb) == 0: continue
        w = avail[:, nb][:, None, :] & (Y[:, :, nb] > 0)  # (W, 12, k)
        val = Y[:, :, nb]
        if scale: val = val * (hav[:, :, [i]] / np.maximum(hav[:, :, nb], 1.0))
        s, c = (val * w).sum(-1), w.sum(-1); out[:, :, i] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return out


res = {}
gnb = [np.nonzero(U[i])[0] for i in range(N)]
for rate in RATES:
    acc = {}
    for ms in MSEEDS:
        Mk = np.random.default_rng([ms, int(round(rate * 1000))]).random((len(wte), N)) < rate  # == 72's node_mask
        avail = ~Mk; ev = Mk[:, None, :] & (Y > 0)
        knb = [order[i][:K] for i in range(N)]  # K nearest regardless of mask; estimator skips masked ones
        knb_dyn = [order[i][:3 * K] for i in range(N)]
        ests = {'global_tow': np.broadcast_to(G[tow[idx]][..., None], Y.shape), 'HA': hav,
                'nbr_graph': nbr_est(avail, gnb, False), 'nbr_graph_sc': nbr_est(avail, gnb, True),
                'knn_euclid': nbr_est(avail, knb_dyn, False), 'knn_euclid_sc': nbr_est(avail, knb_dyn, True)}
        for k, E in ests.items():
            fb = ests['HA'] if k.endswith('_sc') else ests['global_tow']  # fallback when no neighbour observed
            Ef = np.where(np.isnan(E), fb, E); acc.setdefault(k, []).append(float(np.abs(Ef - Y)[ev].mean()))
            acc.setdefault(k + ':fallback_frac', []).append(float(np.isnan(E)[ev].mean()))
    res[str(rate)] = {k: round(float(np.mean(v)), 3) for k, v in acc.items()}
    print(rate, res[str(rate)], flush=True)
json.dump(res, open(f'{P}/results/cpiri_graph/{TAG}__recon_baselines.json', 'w'), indent=1)
