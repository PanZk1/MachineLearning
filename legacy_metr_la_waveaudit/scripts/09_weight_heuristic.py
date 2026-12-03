"""Step 10: audit proposal's new-edge weight rule (median weight of edges incident to either endpoint)
on deleted edges (oracle weight known)."""
import sys, numpy as np; sys.path.insert(0, 'scripts'); from common import *
A, V, D, E = load(); errs = {'median_incident': [], 'global_median': [], 'euclid_kernel': []}; iso = []
std_d = D[~np.isinf(D)].std()
for seed in range(5):
    for p in [0.05, 0.1, 0.2]:
        Ac, lab, cand = corrupt(A, 'delete', p, 1000 + seed)
        offc = (Ac > 0) & OFF; iso.append(((offc.sum(1) == 0) & (offc.sum(0) == 0)).sum())
        gm = np.median(Ac[offc])
        for i, j in np.argwhere(lab):
            inc = np.r_[Ac[i][offc[i]], Ac[:, i][offc[:, i]], Ac[j][offc[j]], Ac[:, j][offc[:, j]]]
            w = A[i, j]; errs['median_incident'].append(abs((np.median(inc) if len(inc) else gm) - w))
            errs['global_median'].append(abs(gm - w)); errs['euclid_kernel'].append(abs(np.exp(-(E[i, j] / (std_d / 1000 * 1.0)) ** 2) - w))
for k, v in errs.items(): print(f'{k:16s} MAE vs true weight {np.mean(v):.3f}')
print('mean #fully isolated nodes after deletion', np.mean(iso))
