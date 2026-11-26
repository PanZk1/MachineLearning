"""Compact PyTorch DCRNN (Li et al. 2018), faithful to the official TF hyper-params:
2-layer encoder/decoder DCGRU, 64 units, K=2 diffusion, dual random-walk supports,
inputs = [speed, time_of_day], 12 -> 12, masked MAE loss, scheduled sampling."""
import numpy as np, torch, torch.nn as nn


def supports_from_adj(A):
    """DCRNN 'dual_random_walk': [D_o^-1 A, D_i^-1 A^T], applied as x' = S^T-style left mult.
    Official code uses calculate_random_walk_matrix(A).T and of A.T; with x of shape (N,F),
    message to node i aggregates over its out-neighbours/in-neighbours."""
    A = np.asarray(A, dtype=np.float32)
    def rw(M):
        d = M.sum(1); d_inv = np.where(d > 0, 1.0 / np.maximum(d, 1e-12), 0.0)
        return (d_inv[:, None] * M)
    return [torch.tensor(rw(A)), torch.tensor(rw(A.T))]


class DiffConv(nn.Module):
    def __init__(self, in_dim, out_dim, n_sup=2, K=2):
        super().__init__(); self.K = K; self.n_sup = n_sup
        self.lin = nn.Linear(in_dim * (n_sup * K + 1), out_dim)
        nn.init.xavier_normal_(self.lin.weight); nn.init.constant_(self.lin.bias, 0.0)

    def forward(self, x, sups):  # x: (B,N,F)
        out = [x]
        for S in sups:
            x1 = torch.einsum('ij,bjf->bif', S, x); out.append(x1); xk_1, xk = x, x1
            for _ in range(2, self.K + 1):
                x2 = 2 * torch.einsum('ij,bjf->bif', S, xk) - xk_1; out.append(x2); xk_1, xk = xk, x2
        return self.lin(torch.cat(out, -1))


class DCGRUCell(nn.Module):
    def __init__(self, in_dim, units, K=2):
        super().__init__(); self.units = units
        self.gate = DiffConv(in_dim + units, 2 * units, K=K); self.cand = DiffConv(in_dim + units, units, K=K)
        nn.init.constant_(self.gate.lin.bias, 1.0)

    def forward(self, x, h, sups):
        rz = torch.sigmoid(self.gate(torch.cat([x, h], -1), sups)); r, z = rz.chunk(2, -1)
        c = torch.tanh(self.cand(torch.cat([x, r * h], -1), sups))
        return z * h + (1 - z) * c


class DCRNN(nn.Module):
    def __init__(self, in_dim=2, out_dim=1, units=64, layers=2, K=2, horizon=12, cl_decay=2000):
        super().__init__(); self.units, self.layers, self.horizon, self.cl_decay = units, layers, horizon, cl_decay
        self.enc = nn.ModuleList([DCGRUCell(in_dim if i == 0 else units, units, K) for i in range(layers)])
        self.dec = nn.ModuleList([DCGRUCell(out_dim if i == 0 else units, units, K) for i in range(layers)])
        self.proj = nn.Linear(units, out_dim)

    def forward(self, x, sups, y=None, batches_seen=0):  # x: (B,T,N,F)
        B, T, N, _ = x.shape
        h = [x.new_zeros(B, N, self.units) for _ in range(self.layers)]
        for t in range(T):
            inp = x[:, t]
            for l, cell in enumerate(self.enc): h[l] = cell(inp, h[l], sups); inp = h[l]
        go = x.new_zeros(B, N, 1); outs = []
        for t in range(self.horizon):
            inp = go
            for l, cell in enumerate(self.dec): h[l] = cell(inp, h[l], sups); inp = h[l]
            o = self.proj(inp); outs.append(o)
            if self.training and y is not None:
                p = self.cl_decay / (self.cl_decay + np.exp(batches_seen / self.cl_decay))
                go = y[:, t, :, :1] if np.random.rand() < p else o
            else:
                go = o
        return torch.stack(outs, 1)  # (B,H,N,1)


def make_dataset(V, T_total):
    """DCRNN generate_training_data: x_offsets -11..0, y_offsets 1..12; feat = [speed, tod]."""
    tod = (np.arange(T_total) % 288) / 288.0
    data = np.stack([V, np.tile(tod[:, None], (1, V.shape[1]))], -1).astype(np.float32)
    idx = np.arange(11, T_total - 12)
    n = len(idx); n_te = round(n * 0.2); n_tr = round(n * 0.7); n_va = n - n_te - n_tr
    return data, idx[:n_tr], idx[n_tr:n_tr + n_va], idx[-n_te:]


def masked_mae(p, y):
    m = (y != 0).float(); m = m / m.mean().clamp_min(1e-8)
    return (torch.abs(p - y) * m).nan_to_num().mean()
