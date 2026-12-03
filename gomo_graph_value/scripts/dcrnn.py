"""DCRNN (Li et al. 2018) in PyTorch, following the official TF implementation:
dual_random_walk supports [ (D_O^-1 W)^T , (D_I^-1 W^T)^T ], K-step diffusion with the 2*S*x_{k-1} - x_{k-2}
recursion, DCGRU encoder-decoder (2 layers x 64 units), scheduled sampling with inverse-sigmoid decay."""
import numpy as np, torch, torch.nn as nn


def supports_from_adj(W):
    """Recomputed for every graph (clean / corrupted / repaired) -- never reuse the clean graph's matrices."""
    W = np.asarray(W, dtype=np.float64)
    def rw(M):
        d = M.sum(1); dinv = np.where(d > 0, 1.0 / np.maximum(d, 1e-12), 0.0); return dinv[:, None] * M
    # x' = S x with S = rw(W)^T: node j aggregates from its upstream in-neighbours (forward diffusion P_f);
    # S = rw(W^T)^T: node i aggregates from its downstream out-neighbours (backward diffusion P_b)
    return [torch.tensor(rw(W).T, dtype=torch.float32), torch.tensor(rw(W.T).T, dtype=torch.float32)]


class DGConv(nn.Module):
    def __init__(self, fin, fout, K, n_sup=2):
        super().__init__(); self.K = K; self.lin = nn.Linear(fin * (1 + n_sup * K), fout)
        nn.init.xavier_normal_(self.lin.weight); nn.init.constant_(self.lin.bias, 0.0)

    def forward(self, x, sups):  # x: (B, N, F)
        xs = [x]
        for S in sups:
            x1 = torch.einsum('nm,bmf->bnf', S, x); xs.append(x1); xk_2, xk_1 = x, x1
            for _ in range(2, self.K + 1):
                x2 = 2 * torch.einsum('nm,bmf->bnf', S, xk_1) - xk_2; xs.append(x2); xk_2, xk_1 = xk_1, x2
        return self.lin(torch.cat(xs, -1))


class DCGRUCell(nn.Module):
    def __init__(self, fin, units, K):
        super().__init__(); self.units = units
        self.gate = DGConv(fin + units, 2 * units, K); self.cand = DGConv(fin + units, units, K)
        nn.init.constant_(self.gate.lin.bias, 1.0)

    def forward(self, x, h, sups):
        ru = torch.sigmoid(self.gate(torch.cat([x, h], -1), sups)); r, u = ru.chunk(2, -1)
        c = torch.tanh(self.cand(torch.cat([x, r * h], -1), sups))
        return u * h + (1 - u) * c


class DCRNN(nn.Module):
    def __init__(self, in_dim=2, out_dim=1, units=64, layers=2, K=2, horizon=12, cl_decay=2000, n_nodes=0, emb_dim=0):
        super().__init__(); self.units, self.layers, self.horizon, self.cl_decay = units, layers, horizon, cl_decay
        # optional learnable node-identity embedding (STID-style), concatenated to encoder AND decoder inputs at every
        # step. emb_dim=0 (default) -> no extra parameters, identical to the original model / old checkpoints.
        self.emb = nn.Parameter(torch.randn(n_nodes, emb_dim) * 0.1) if emb_dim else None; e = emb_dim if emb_dim else 0
        self.enc = nn.ModuleList([DCGRUCell(in_dim + e if i == 0 else units, units, K) for i in range(layers)])
        self.dec = nn.ModuleList([DCGRUCell(out_dim + e if i == 0 else units, units, K) for i in range(layers)])
        self.proj = nn.Linear(units, out_dim)

    def forward(self, x, sups, y=None, batches_seen=0):
        """x: (B, Tin, N, in_dim) normalised; y: (B, H, N, 1) normalised targets (training only)."""
        B, Tin, N, _ = x.shape; h = [x.new_zeros(B, N, self.units) for _ in range(self.layers)]
        cat = (lambda z: torch.cat([z, self.emb[None].expand(B, -1, -1)], -1)) if self.emb is not None else (lambda z: z)
        for t in range(Tin):
            inp = cat(x[:, t])
            for l, cell in enumerate(self.enc): h[l] = cell(inp, h[l], sups); inp = h[l]
        go = x.new_zeros(B, N, 1); outs = []
        p_tf = self.cl_decay / (self.cl_decay + np.exp(batches_seen / self.cl_decay)) if self.training and y is not None else 0
        for t in range(self.horizon):
            inp = cat(go)
            for l, cell in enumerate(self.dec): h[l] = cell(inp, h[l], sups); inp = h[l]
            o = self.proj(inp); outs.append(o)
            go = y[:, t] if (self.training and y is not None and np.random.rand() < p_tf) else o
        return torch.stack(outs, 1)


def masked_mae(p, y):
    m = (y != 0).float(); m = m / m.mean().clamp_min(1e-8)
    return (torch.abs(p - y) * m).nan_to_num().mean()
