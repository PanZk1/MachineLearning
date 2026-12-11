"""Graph corruptions on a GO-MO slice. spec strings:
  true | identity | routes                         clean true graph / no edges / GO-MO distance-kernel routes graph
  del:P:SEED       delete P (fraction) of true edges uniformly                     (missing roads)
  adddist:P:SEED   add P*|E| false edges, Euclidean-distance matched to true edges in 20 quantile bins (hard negatives)
  addrand:P:SEED   add P*|E| uniformly random false edges                          (easy, far-away negatives)
  rev:P:SEED       flip direction of P of the one-way true edges                   (one-way direction recorded wrong)
Returns (W_corrupt, label dict) -- labels are only for evaluating detectors, never for repair."""
import numpy as np


def load_slice(tag, P='/home/pzhou27/project/ML_task'):
    return dict(np.load(f'{P}/data/gomo/slice_{tag}/graph.npz', allow_pickle=True))


def corrupt(g, spec):
    W = g['W'].astype(np.float32); A = W > 0; N = len(W); off = ~np.eye(N, dtype=bool)
    if spec == 'true': return W.copy(), {}
    if spec == 'identity': return np.zeros_like(W), {}
    if spec == 'routes': return g['W_routes'].astype(np.float32), {}
    mode, p, seed = spec.split(':'); p = float(p); rng = np.random.default_rng(int(seed))
    edges = np.argwhere(A); k = int(round(p * len(edges))); Wc = W.copy(); w_true = W[A]
    if mode == 'del':
        sel = edges[rng.choice(len(edges), k, replace=False)]; Wc[sel[:, 0], sel[:, 1]] = 0
    elif mode in ('adddist', 'addrand'):
        non = np.argwhere(~A & off)
        if mode == 'addrand':
            sel = non[rng.choice(len(non), k, replace=False)]
        else:
            xy = g['xy']; Eu = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
            de, dn = Eu[edges[:, 0], edges[:, 1]], Eu[non[:, 0], non[:, 1]]
            bins = np.quantile(de, np.linspace(0, 1, 21)); bins[-1] += 1e-6; per = np.diff(np.linspace(0, k, 21).round().astype(int))
            sel = []
            for b in range(20):
                pool = np.where((dn >= bins[b]) & (dn < bins[b + 1]))[0]
                sel += list(rng.choice(pool, min(per[b], len(pool)), replace=False))
            sel = non[np.array(sel, int)]
        Wc[sel[:, 0], sel[:, 1]] = rng.choice(w_true, len(sel))
    elif mode == 'rev':
        one = edges[~A[edges[:, 1], edges[:, 0]]]; k = int(round(p * len(one)))
        sel = one[rng.choice(len(one), k, replace=False)]
        Wc[sel[:, 1], sel[:, 0]] = W[sel[:, 0], sel[:, 1]]; Wc[sel[:, 0], sel[:, 1]] = 0
    else:
        raise ValueError(spec)
    return Wc, {'changed': sel}
