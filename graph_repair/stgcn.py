"""Compact METR-LA adaptation of STGCN with direct multi-horizon output.

Architecture reference: Yu, Yin and Zhu, IJCAI 2018, arXiv:1709.04875.
The adaptation uses two temporal-spatial-temporal blocks, 16/8/16 channels
per block, and a shared 12-step output head. The graph enters via Chebyshev
filters on the symmetrized adjacency; model parameters are graph-independent.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def chebyshev_support(adjacency):
    symmetric = np.maximum(adjacency, adjacency.T).copy()
    np.fill_diagonal(symmetric, 0)
    degrees = symmetric.sum(axis=1)
    inv_sqrt = np.zeros_like(degrees)
    np.divide(1.0, np.sqrt(degrees), out=inv_sqrt, where=degrees > 0)
    # L_tilde = L - I for the normalized Laplacian with lambda bound 2.
    return -inv_sqrt[:, None] * symmetric * inv_sqrt[None, :]


class TemporalGate(nn.Module):
    def __init__(self, in_channels, channels):
        super().__init__()
        self.filter = nn.Conv2d(in_channels, 2 * channels, kernel_size=(3, 1))
        self.residual = nn.Conv2d(in_channels, channels, 1) if in_channels != channels else nn.Identity()

    def forward(self, x):
        value, gate = self.filter(x).chunk(2, dim=1)
        return (value + self.residual(x[:, :, 2:])) * gate.sigmoid()


class STBlock(nn.Module):
    def __init__(self, in_channels, nodes):
        super().__init__()
        self.first = TemporalGate(in_channels, 16)
        self.spatial = nn.Conv2d(48, 8, 1)
        self.spatial_residual = nn.Conv2d(16, 8, 1)
        self.last = TemporalGate(8, 16)
        self.norm = nn.LayerNorm((nodes, 16))

    def forward(self, x, support):
        x = self.first(x)
        first_order = x @ support
        second_order = 2 * (first_order @ support) - x
        x = F.relu(self.spatial(torch.cat((x, first_order, second_order), dim=1))
                   + self.spatial_residual(x))
        x = self.last(x)
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return F.dropout(x, p=0.1, training=self.training)


class STGCN(nn.Module):
    def __init__(self, nodes):
        super().__init__()
        self.block1 = STBlock(1, nodes)
        self.block2 = STBlock(16, nodes)
        self.collapse = nn.Conv2d(16, 16, kernel_size=(4, 1))
        self.head = nn.Conv2d(16, 12, 1)

    def forward(self, speed, support):
        x = self.block1(speed.unsqueeze(1), support)
        x = self.block2(x, support)
        return self.head(F.relu(self.collapse(x))).squeeze(2)


class FrozenSTGCN:
    def __init__(self, archive, device, nodes):
        self.device = device
        self.model = STGCN(nodes).to(device)
        self.model.load_state_dict(torch.load(archive, map_location="cpu", weights_only=True))
        self.model.eval().requires_grad_(False)

    def prepare(self, adjacency):
        return torch.from_numpy(chebyshev_support(adjacency)).to(self.device)

    def predict(self, inputs, support):
        with torch.inference_mode():
            speed = torch.from_numpy(np.ascontiguousarray(inputs[..., 0])).to(self.device)
            return self.model(speed, support).cpu().numpy()
