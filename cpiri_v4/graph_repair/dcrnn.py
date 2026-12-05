"""Frozen inference for the original dual-random-walk METR-LA checkpoint."""

from pathlib import Path

import numpy as np
import os
import pandas as pd
from scipy import sparse
from scipy.special import expit


def official_windows(root: Path, sensor_ids: list[str], limit: int | None = None,
                     *, split: str = "test", stride: int = 1):
    """Match DCRNN's original sample split and input-window scaler."""
    root = Path(os.environ.get("V4_DATA_WORKSPACE", str(root))).resolve()
    path = root / "DCRNN/data/metr-la.h5"
    try:
        frame = pd.read_hdf(path)
    except TypeError:
        # Pandas 3 cannot read this legacy pandas/PyTables object metadata.
        # The underlying arrays remain standard and can be reconstructed safely.
        import tables

        with tables.open_file(path) as handle:
            values = handle.root.df.block0_values[:]
            columns = [value.decode() if isinstance(value, bytes) else str(value)
                       for value in handle.root.df.axis0[:]]
            index = pd.to_datetime(handle.root.df.axis1[:])
        frame = pd.DataFrame(values, index=index, columns=columns)
    if list(map(str, frame.columns)) != sensor_ids:
        raise ValueError("DCRNN raw speed columns do not match the reference graph")
    speeds = frame.to_numpy()
    samples = len(speeds) - 23
    train_count = round(samples * 0.7)
    test_count = round(samples * 0.2)
    train_inputs = np.lib.stride_tricks.sliding_window_view(speeds, 12, axis=0)[:train_count]
    mean = float(train_inputs.mean(dtype=np.float64))
    std = float(train_inputs.std(dtype=np.float64))
    boundaries = {
        "train": (12, 12 + train_count),
        "validation": (12 + train_count, 12 + samples - test_count),
        "test": (12 + samples - test_count, len(speeds) - 11),
    }
    first, last = boundaries[split]
    anchors = np.arange(first, last, stride)
    if limit is not None and limit < len(anchors):
        anchors = anchors[np.linspace(0, len(anchors) - 1, limit, dtype=int)]
    ticks = frame.index.to_numpy(dtype="datetime64[ns]")
    tod = (ticks - ticks.astype("datetime64[D]")) / np.timedelta64(1, "D")
    history = anchors[:, None] + np.arange(-12, 0)
    future = anchors[:, None] + np.arange(12)
    inputs = np.empty((*history.shape, speeds.shape[1], 2), dtype=np.float32)
    inputs[..., 0] = (speeds[history] - mean) / std
    inputs[..., 1] = tod[history, None]
    return inputs, speeds[future].astype(np.float32), anchors, mean, std


def random_walk_support(adjacency):
    a = sparse.csr_matrix(adjacency, dtype=np.float32)
    degrees = np.asarray(a.sum(axis=1)).ravel()
    inverse = np.divide(1.0, degrees, out=np.zeros_like(degrees), where=degrees > 0)
    return (sparse.diags(inverse) @ a).T.tocsr()


def diffusion_terms(adjacency):
    """Precompute the original TensorFlow cell's four nonidentity operators."""
    forward = random_walk_support(adjacency)
    reverse = random_walk_support(adjacency.T)
    identity = sparse.eye(len(adjacency), dtype=np.float32, format="csr")
    # The legacy loop carries x0 from the first support into the reverse walk.
    cross = reverse @ forward
    return sparse.vstack((forward, 2 * (forward @ forward) - identity,
                          cross, 2 * (reverse @ cross) - forward), format="csr")


def graph_convolution(x, terms, weight, bias):
    batch, nodes, channels = x.shape
    spatial = x.transpose(1, 0, 2).reshape(nodes, batch * channels)
    mixed = (terms @ spatial).reshape(4, nodes, batch, channels)
    features = np.empty((batch, nodes, channels, 5), dtype=np.float32)
    features[..., 0] = x
    features[..., 1:] = mixed.transpose(2, 1, 3, 0)
    return features.reshape(batch, nodes, -1) @ weight + bias


class FrozenDCRNN:
    def __init__(self, archive: Path):
        with np.load(archive, allow_pickle=False) as arrays:
            self.cells = {}
            for phase, width in (("encoder", 2), ("decoder", 1)):
                for index in range(2):
                    prefix = f"{phase}_{index}"
                    weights = tuple(arrays[f"{prefix}_{suffix}"] for suffix in
                                    ("gates_weights", "gates_biases", "candidate_weights", "candidate_biases"))
                    features = 5 * (64 + (width if index == 0 else 64))
                    if tuple(w.shape for w in weights) != ((features, 128), (128,), (features, 64), (64,)):
                        raise ValueError(f"Unexpected {prefix} weight shapes")
                    self.cells[phase, index] = weights
            self.projection = arrays["projection"]
            if self.projection.shape != (64, 1):
                raise ValueError("Unexpected decoder projection shape")

    def _step(self, phase, x, states, terms):
        for index, state in enumerate(states):
            gate_w, gate_b, candidate_w, candidate_b = self.cells[phase, index]
            gates = expit(graph_convolution(np.concatenate((x, state), axis=-1), terms, gate_w, gate_b))
            reset, update = np.split(gates, 2, axis=-1)
            candidate_input = np.concatenate((x, reset * state), axis=-1)
            candidate = np.tanh(graph_convolution(candidate_input, terms, candidate_w, candidate_b))
            states[index] = x = update * state + (1 - update) * candidate
        return x

    def predict(self, inputs, terms):
        batch, _, nodes, _ = inputs.shape
        states = [np.zeros((batch, nodes, 64), dtype=np.float32) for _ in range(2)]
        for history_step in inputs.transpose(1, 0, 2, 3):
            self._step("encoder", history_step, states, terms)
        x = np.zeros((batch, nodes, 1), dtype=np.float32)
        predictions = []
        for _ in range(12):
            x = self._step("decoder", x, states, terms) @ self.projection
            predictions.append(x[..., 0])
        return np.stack(predictions, axis=1)


class AcceleratedDCRNN(FrozenDCRNN):
    """The same frozen computation with dense diffusion on an accelerator."""

    def __init__(self, archive, device):
        import torch

        super().__init__(archive)
        self.torch = torch
        self.device = device
        self.cells = {key: tuple(torch.from_numpy(x).to(device) for x in weights)
                      for key, weights in self.cells.items()}
        self.projection = torch.from_numpy(self.projection).to(device)

    def prepare(self, adjacency):
        terms = diffusion_terms(adjacency).toarray()
        return self.torch.from_numpy(terms).to(self.device)

    def _conv(self, x, terms, weight, bias):
        batch, nodes, channels = x.shape
        mixed = terms @ x.transpose(0, 1).reshape(nodes, -1)
        mixed = mixed.reshape(4, nodes, batch, channels).permute(2, 1, 3, 0)
        features = self.torch.cat((x.unsqueeze(-1), mixed), dim=-1)
        return features.flatten(-2) @ weight + bias

    def _step(self, phase, x, states, terms):
        for index, state in enumerate(states):
            gate_w, gate_b, candidate_w, candidate_b = self.cells[phase, index]
            inputs = self.torch.cat((x, state), dim=-1)
            reset, update = self._conv(inputs, terms, gate_w, gate_b).sigmoid().chunk(2, dim=-1)
            candidate_input = self.torch.cat((x, reset * state), dim=-1)
            candidate = self._conv(candidate_input, terms, candidate_w, candidate_b).tanh()
            states[index] = x = update * state + (1 - update) * candidate
        return x

    def predict(self, inputs, terms):
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(inputs).to(self.device)
            batch, _, nodes, _ = x.shape
            states = [x.new_zeros((batch, nodes, 64)) for _ in range(2)]
            for step in x.unbind(dim=1):
                self._step("encoder", step, states, terms)
            x = x.new_zeros((batch, nodes, 1))
            predictions = []
            for _ in range(12):
                x = self._step("decoder", x, states, terms) @ self.projection
                predictions.append(x[..., 0])
            return torch.stack(predictions, dim=1).cpu().numpy()
