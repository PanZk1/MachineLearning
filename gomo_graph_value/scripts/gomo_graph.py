"""Ground-truth directed sensor graph by first-hit contraction of the OSM arterial network.
i -> j  iff the shortest directed route (no U-turns unless at a dead end, arterial roads only, <= CUT m) from i's
position reaches j's position without passing another kept sensor. This is the topology DCRNN's diffusion assumes."""
import heapq, collections, numpy as np

CUT = 3000.0


def first_hit(keep, match, E, geom, cut=CUT):
    """keep: sensor row indices (into the sensor table / match arrays). Returns A (bool NxN), D (metres, inf)."""
    keep = np.asarray(keep); n = len(keep)
    L = E.length.values; u_, v_ = E.u.values, E.v.values; main = E.main.values
    out_e = collections.defaultdict(list)
    for e in np.where(main)[0]: out_e[u_[e]].append(e)
    on_edge = collections.defaultdict(list)  # edge -> [(pos_m, local idx)] sorted
    pos = np.zeros(n)
    for a, p in enumerate(keep):
        e = match['snap_e'][p]; pos[a] = match['snap_s'][p] / max(geom[e].length, 1e-6) * L[e]
        on_edge[e].append((pos[a], a))
    for e in on_edge: on_edge[e].sort()
    A = np.zeros((n, n), bool); D = np.full((n, n), np.inf)
    for a, p in enumerate(keep):
        e0 = match['snap_e'][p]; s0 = pos[a]
        ahead = [(s, b) for s, b in on_edge[e0] if b != a and (s > s0 or (s == s0 and b > a))]
        if ahead:
            s, b = ahead[0]; A[a, b] = True; D[a, b] = s - s0; continue
        # Dijkstra over edges; flag=1 once the shortest path has passed a sensor (then later hits don't count)
        pq = [(L[e0] - s0, 0, f, e0) for f in out_e[v_[e0]]
              if not (u_[f] == v_[e0] and v_[f] == u_[e0] and len(out_e[v_[e0]]) > 1)]
        heapq.heapify(pq); seen = set()
        while pq:
            d, flag, f, prev = heapq.heappop(pq)
            if f in seen or d > cut: continue
            seen.add(f)
            if on_edge.get(f):
                s, b = on_edge[f][0]
                if b == a: continue  # looped back to itself
                if not flag and d + s <= cut and not A[a, b]: A[a, b] = True; D[a, b] = d + s
                flag = 1
            nxt = out_e[v_[f]]
            for g in nxt:
                if u_[g] == v_[f] and v_[g] == u_[f] and len(nxt) > 1: continue  # no U-turn
                if g not in seen: heapq.heappush(pq, (d + L[f], flag, g, f))
    np.fill_diagonal(A, False)
    return A, D


def kernel_weights(A, D):
    sig = D[A].std(); W = np.zeros(A.shape, np.float32); W[A] = np.exp(-(D[A] / sig) ** 2); return W, float(sig)
