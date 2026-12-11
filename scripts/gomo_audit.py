"""Label-free graph audit + repair on a GO-MO slice (tutor step 7: features + 5-fold cross-fitted HistGB).

Input: the OBSERVED graph W_obs (possibly corrupted) + traffic data of the TRAIN period. The true graph is never seen.
  candidates : directed pairs (i, j), i != j, straight-line distance < R_CAND (1.7 km covers 99.3% of true edges on
               h1_c500_dense). Road-network distance is never used (it would leak the answer).
  two models, both trained on NOISY labels from W_obs only, cross-fitted over spatial folds:
    existence  P_u(i~j): is there a road between i and j (either direction)?  label = A_ij | A_ji
    direction  P_d(i->j | i~j): on observed one-way pairs, label = which way W_obs says; features are the
               antisymmetric difference F(i,j) - F(j,i), each order used once (so P_d(j->i) = 1 - P_d(i->j) by design).
    Pair features are computed with BOTH A_ij and A_ji removed from the graph, so neither the pair's own label nor
    its reverse leaks into its features (a single 'reverse edge exists' feature otherwise hides every reversal).
  features   : groups 'geo' (pair geometry), 'struct' (observed-graph topology), 'data' (Pearson / lagged
               correlation, train period), 'wave' (LWR onset/recovery event bank, train period).
               Edge weights are NOT used: corrupt() gives added false edges randomly drawn true weights, so any
               weight-vs-distance feature would detect the corruption generator, not a wrong road.
  thresholds : chosen label-free by SELF-CORRUPTION: corrupt W_obs once more with a known mix, audit that, pick the
               (delete, add, flip) thresholds that best restore W_obs (edge F1), then apply them to W_obs."""
import itertools, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.cluster import KMeans

R_CAND = 1700.0
GROUPS = ('geo', 'head', 'struct', 'ctx', 'data', 'wave')
# tutor's 5 categories: edge itself = geo(+head), source/target node = struct:*_i / *_j, cross topology = struct pair,
# global/local contrast = ctx. 'head' = sensor travel direction from the sensor NAME token (metadata, no road graph;
# note the true graph's construction also used these tokens for 161/500 sensors).
GRID = dict(t_del=[0.0, 0.05, 0.1, 0.2, 0.3], t_add=[0.5, 0.7, 0.9, 1.01], t_flip=[0.0, 0.2, 0.3, 0.4],
            k_add=[2, 3, 4, 99])  # additions only within k hops of the OBSERVED undirected graph (99 = radius only)


def load_heading(g):
    """Compass travel direction (deg) of each slice sensor from its NAME token (e.g. 'N-S' -> 180); NaN if none."""
    from gomo_common import load_sensors, BEAR
    S = load_sensors().set_index('id'); tok = S.reindex(g['ids'])['token']
    return np.array([BEAR.get(t, np.nan) if isinstance(t, str) else np.nan for t in tok], float)


class Context:
    """Everything independent of the observed graph: candidates, geometry, data/wave pair statistics, folds."""

    def __init__(self, g, wave, nfold=5, seed=0, heading=None):
        xy = g['xy']; N = len(xy); self.N = N
        heading = load_heading(g) if heading is None else heading
        d = xy[None] - xy[:, None]; E = np.linalg.norm(d, axis=-1); np.fill_diagonal(E, np.inf)
        self.I, self.J = np.nonzero(E < R_CAND); I, J = self.I, self.J
        self.rev = np.full((N, N), -1); self.rev[I, J] = np.arange(len(I)); self.rev = self.rev[J, I]  # row of (j,i)
        rank = np.argsort(np.argsort(E, 1), 1); ang = np.arctan2(d[..., 0], d[..., 1])  # bearing i->j, x=E y=N
        f = {'geo:dist': E[I, J], 'geo:sin': np.sin(ang[I, J]), 'geo:cos': np.cos(ang[I, J]),
             'geo:rank_ij': rank[I, J], 'geo:rank_ji': rank[J, I],
             'geo:dens_i': (E < 500).sum(1)[I], 'geo:dens_j': (E < 500).sum(1)[J]}
        hr = np.radians(np.nan_to_num(heading)); has = np.isfinite(heading) * 1.0; bij = ang[I, J]
        f.update({'head:i_vs_ij': np.cos(hr[I] - bij) * has[I],  # 1 = j lies straight ahead of i's travel direction
                  'head:j_vs_ij': np.cos(hr[J] - bij) * has[J],  # 1 = j travels away from i (continuation)
                  'head:i_vs_j': np.cos(hr[I] - hr[J]) * has[I] * has[J], 'head:has_i': has[I], 'head:has_j': has[J]})
        self.E = E; self.heading = heading
        for k in wave.files:
            M = wave[k].astype(np.float32); grp = 'data' if k.startswith(('pearson', 'lagcorr')) else 'wave'
            f[f'{grp}:{k}'] = M[I, J]
            if not k.startswith('pearson'): f[f'{grp}:{k}:asym'] = M[I, J] - M[J, I]
        for k in [kk for kk in wave.files if kk.startswith('pearson')]:
            M = np.where(np.isfinite(E), wave[k], -np.inf); f[f'data:{k}:rank'] = np.argsort(np.argsort(-M, 1), 1)[I, J]
        self.static = f
        self.fold = KMeans(nfold, n_init=10, random_state=seed).fit_predict(xy)[I]

    def features(self, A):
        """Directed-pair features on the observed binary graph with BOTH A[i,j] and A[j,i] removed."""
        I, J = self.I, self.J; A = A.astype(np.float32); a, b = A[I, J], A[J, I]
        out, inn = A.sum(1), A.sum(0); U = np.maximum(A, A.T); du = U.sum(1); u = np.maximum(a, b)
        A2 = A @ A; A3 = A2 @ A; cn_u = U @ U
        U3 = cn_u @ U; U4 = cn_u @ cn_u  # undirected path counts; direct pair edge removed below (2-hop exact)
        u3 = U3[I, J] - u * (cn_u[J, J] + cn_u[I, I]); u4 = np.maximum(U4[I, J] - u * (U3[I, I] + U3[J, J]), 0)
        hop = np.where(cn_u[I, J] > 0, 2, np.where(u3 > 0, 3, np.where(u4 > 0, 4, 9)))  # observed-graph hop distance
        aa = (U / np.log(np.maximum(du, 2))[None, :]) @ U  # Adamic-Adar (k = i, j contribute 0)
        oi, ii, oj, ij = out[I] - a, inn[I] - b, out[J] - b, inn[J] - a
        f = {'struct:out_i': oi, 'struct:in_i': ii, 'struct:out_j': oj, 'struct:in_j': ij,
             'struct:cn_out': (A @ A.T)[I, J], 'struct:cn_in': (A.T @ A)[I, J],
             'struct:path2_ij': A2[I, J], 'struct:path2_ji': A2[J, I],
             'struct:path3_ij': A3[I, J] - a * (A2[J, J] + A2[I, I]), 'struct:path3_ji': A3[J, I] - b * (A2[J, J] + A2[I, I]),
             'struct:cn_u': cn_u[I, J], 'struct:hop': hop, 'struct:upath3': u3, 'struct:upath4': u4, 'struct:aa': aa[I, J],
             'struct:jacc': cn_u[I, J] / np.maximum(du[I] + du[J] - 2 * u - cn_u[I, J], 1),
             'struct:deg_u_i': du[I] - u, 'struct:deg_u_j': du[J] - u,
             # local plausibility: endpoint would be a sink / source / isolated without this pair
             'struct:i_sink': (oi == 0) * 1.0, 'struct:j_src': (ij == 0) * 1.0, 'struct:iso': ((du[I] - u) == 0) | ((du[J] - u) == 0)}
        # global / local contrast (pair excluded): degree vs neighbours, edge length vs the node's own edges, balance
        dist = self.E[I, J]; L = np.where(U > 0, np.where(np.isfinite(self.E), self.E, 0), 0).sum(1)
        mlen_i = (L[I] - u * dist) / np.maximum(du[I] - u, 1); mlen_j = (L[J] - u * dist) / np.maximum(du[J] - u, 1)
        nbr = (U @ du) / np.maximum(du, 1); gdeg = max(du.mean(), 1e-6)
        loc = (self.E < 500).astype(np.float32); ldens = (loc * (U @ loc)).sum(1) / np.maximum(loc.sum(1) ** 2, 1)
        gdens = U.sum() / (self.N * (self.N - 1))
        f.update({'ctx:degdiff_i': du[I] - u - nbr[I], 'ctx:degdiff_j': du[J] - u - nbr[J],
                  'ctx:deg_rel_i': (du[I] - u) / gdeg, 'ctx:deg_rel_j': (du[J] - u) / gdeg,
                  'ctx:len_ratio_i': np.where(du[I] - u > 0, dist / np.maximum(mlen_i, 1), -1),
                  'ctx:len_ratio_j': np.where(du[J] - u > 0, dist / np.maximum(mlen_j, 1), -1),
                  'ctx:bal_i': oi - ii, 'ctx:bal_j': oj - ij,
                  'ctx:ldens_i': ldens[I] / max(gdens, 1e-9), 'ctx:ldens_j': ldens[J] / max(gdens, 1e-9),
                  'ctx:deg_gap': np.abs((du[I] - u) - (du[J] - u))})
        self.hop = hop; f = {**self.static, **f}; names = list(f)
        return np.stack([np.asarray(f[k], np.float32) for k in names], 1), names


def _fit(X, y, seed):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1, random_state=seed).fit(X, y)


def audit(ctx, A, groups=GROUPS, seed=0):
    """Cross-fitted scores from the observed graph A only. Returns (p_u, p_d) per candidate row:
    p_u = P(road between i and j), p_d = P(direction is i->j | road)."""
    X, names = ctx.features(A); X = X[:, [k for k, n in enumerate(names) if n.split(':')[0] in groups]]
    I, J = ctx.I, ctx.J; a, b = A[I, J], A[J, I]; yu = (a | b).astype(int); r = ctx.rev
    ok = r >= 0; Xd = np.where(ok[:, None], X - X[np.maximum(r, 0)], 0)  # antisymmetric pair difference
    ow = (a ^ b) & ok  # observed one-way pairs (both orders present in the table)
    pu, pd = np.zeros(len(I)), np.full(len(I), 0.5)
    for f in np.unique(ctx.fold):
        te = ctx.fold == f
        pu[te] = _fit(X[~te], yu[~te], seed).predict_proba(X[te])[:, 1]
        tr = ~te & ow; md = _fit(Xd[tr], a[tr].astype(int), seed); pd[te] = md.predict_proba(Xd[te])[:, 1]
    pu = np.where(ok, (pu + pu[np.maximum(r, 0)]) / 2, pu)  # pair score: symmetric
    pd = np.where(ok, (pd + 1 - pd[np.maximum(r, 0)]) / 2, pd)  # enforce P(i->j) = 1 - P(j->i)
    return pu, pd


def repair(ctx, W, pu, pd, t_del=0.1, t_add=0.9, t_flip=0.3, k_add=3, hop=None):
    """delete observed pairs with p_u < t_del; add unobserved candidate pairs with p_u > t_add (in the direction
    p_d prefers, both if p_d is in [0.4, 0.6]); flip observed one-way i->j if p_d(i->j) < t_flip.
    Kept/flipped edges keep their observed weight, added edges get the median observed weight."""
    A = W > 0; I, J = ctx.I, ctx.J; a, b = A[I, J], A[J, I]; Wr = W.copy(); wmed = float(np.median(W[A]))
    n = dict(flip=0, dele=0, add=0); up = I < J  # handle each unordered pair once, from its (i<j) row
    for k in np.nonzero(up & (a | b) & (pu < t_del))[0]:
        Wr[I[k], J[k]] = Wr[J[k], I[k]] = 0; n['dele'] += 1
    hop = ctx.hop if hop is None else hop
    for k in np.nonzero(up & ~(a | b) & (pu > t_add) & (hop <= k_add))[0]:
        i, j = I[k], J[k]
        if pd[k] >= 0.4: Wr[i, j] = wmed
        if pd[k] <= 0.6: Wr[j, i] = wmed
        n['add'] += 1
    for k in np.nonzero(a & ~b & (pd < t_flip) & (pu >= t_del))[0]:
        i, j = I[k], J[k]; Wr[j, i] = W[i, j]; Wr[i, j] = 0; n['flip'] += 1
    return Wr, n


def edge_f1(W, W_ref):
    A, T = W > 0, W_ref > 0; tp = (A & T).sum(); return float(2 * tp / max(A.sum() + T.sum(), 1))


def select_thresholds(ctx, g, W_obs, groups=GROUPS, seed=0, p_self=0.15):
    """Label-free: corrupt W_obs with a known mix (del, adddist, rev at p_self/3), audit it, return the grid point
    that best restores W_obs. Uses W_obs as the reference only -- never the true graph."""
    from gomo_corrupt import corrupt
    saved = getattr(ctx, 'hop', None)  # audit() overwrites ctx.hop; restore it for the caller's graph
    gg = dict(g); gg['W'] = W_obs.astype(np.float32); gg['A'] = W_obs > 0
    for k, m in enumerate(['del', 'adddist', 'rev']):
        gg['W'] = corrupt(gg, f'{m}:{p_self / 3}:{1000 + seed * 10 + k}')[0]; gg['A'] = gg['W'] > 0
    W2 = gg['W']; pu, pd = audit(ctx, W2 > 0, groups, seed); hop = ctx.hop.copy()
    best = max(itertools.product(*GRID.values()),
               key=lambda t: edge_f1(repair(ctx, W2, pu, pd, *t, hop=hop)[0], W_obs))
    res = dict(zip(GRID, best)), edge_f1(W2, W_obs), edge_f1(repair(ctx, W2, pu, pd, *best, hop=hop)[0], W_obs)
    ctx.hop = saved; return res


def detection(ctx, W_obs, W_true, pu, pd):
    """Evaluation only (uses the truth)."""
    from sklearn.metrics import average_precision_score as ap
    A, T = W_obs > 0, W_true > 0; I, J = ctx.I, ctx.J; up = I < J
    uo, ut = (A | A.T)[I, J], (T | T.T)[I, J]; r = {}
    m = up & uo; bad = ~ut[m]
    r['ap_false_pair'] = float(ap(bad, -pu[m])) if bad.any() else None; r['base_false_pair'] = float(bad.mean())
    m = up & ~uo; miss = ut[m]
    r['ap_missing'] = float(ap(miss, pu[m])) if miss.any() else None; r['base_missing'] = float(miss.mean())
    m = T[I, J] & ~T[J, I] & (A[I, J] ^ A[J, I])  # true one-way i->j, observed one-way (either way)
    r['dir_acc'] = float((pd[m] > 0.5).mean()) if m.any() else None
    m2 = m & A[J, I]  # the reversed ones
    r['dir_acc_reversed'] = float((pd[m2] > 0.5).mean()) if m2.any() else None
    return r
