"""Read-only METR-LA loading, alignment checks and chronological windows."""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import os


@dataclass
class TrafficData:
    values: np.ndarray
    adjacency: np.ndarray
    sensor_ids: list[str]
    coordinates: np.ndarray
    train_end: int
    validation_end: int
    mean: float
    std: float

    def bounds(self, split: str) -> tuple[int, int]:
        return {
            "train": (0, self.train_end),
            "validation": (self.train_end, self.validation_end),
            "test": (self.validation_end, len(self.values)),
        }[split]

    def anchors(self, split: str, history: int, horizon: int,
                stride: int = 1, limit: int | None = None) -> np.ndarray:
        """Keep both histories and targets inside their own split.

        This deliberately uses a boundary gap, rather than sharing overlapping
        histories between splits. Limits choose evenly spaced times, not easy cases.
        """
        start, end = self.bounds(split)
        anchors = np.arange(start + history, end - horizon + 1, stride)
        if limit is not None and len(anchors) > limit:
            anchors = anchors[np.linspace(0, len(anchors) - 1, limit, dtype=int)]
        return anchors.astype(np.int64)

    def windows(self, anchors: np.ndarray, history: int, horizon: int,
                features: tuple[int, ...] = (0, 1)) -> tuple[np.ndarray, np.ndarray]:
        x = np.stack([self.values[t - history:t, :, features].copy()
                      for t in anchors]).astype(np.float32)
        # Advanced indexing must retain [batch, time, node, feature].
        if x.shape[1] != history:
            raise ValueError(f"Unexpected history dimensions: {x.shape}")
        x[..., 0] = (x[..., 0] - self.mean) / self.std
        y = np.stack([self.values[t:t + horizon, :, 0]
                      for t in anchors]).astype(np.float32)
        return x, y


def load_data(root: Path) -> TrafficData:
    root = Path(os.environ.get("V4_DATA_WORKSPACE", str(root))).resolve()
    folder = root / "CPiRi/datasets/METR-LA"
    metadata = json.loads((folder / "desc.json").read_text())
    shape = tuple(metadata["shape"])
    expected = int(np.prod(shape)) * np.dtype("float32").itemsize
    if (folder / "data.dat").stat().st_size != expected:
        raise ValueError("The memmap size does not match desc.json")
    values = np.memmap(folder / "data.dat", mode="r", dtype="float32", shape=shape)
    # These are the already supplied, trusted official graph files.
    with (folder / "adj_mx.pkl").open("rb") as handle:
        ids, _, adjacency = pickle.load(handle, encoding="latin1")
    with (root / "DCRNN/data/sensor_graph/adj_mx.pkl").open("rb") as handle:
        other_ids, _, other_adjacency = pickle.load(handle, encoding="latin1")
    ids = [str(x) for x in ids]
    if ids != [str(x) for x in other_ids] or not np.array_equal(adjacency, other_adjacency):
        raise ValueError("CPiRi and DCRNN sensor orders/graphs differ")
    with (root / "DCRNN/data/sensor_graph/graph_sensor_locations.csv").open() as handle:
        coordinates = {row["sensor_id"]: (float(row["latitude"]), float(row["longitude"]))
                       for row in csv.DictReader(handle)}
    aligned_coordinates = np.asarray([coordinates[x] for x in ids], dtype=np.float64)
    train_end = int(len(values) * 0.7)
    validation_end = int(len(values) * 0.8)
    speed = values[:train_end, :, 0]
    # Match the supplied benchmark: zeros are retained in training statistics,
    # but zero-valued targets are excluded from prediction losses/metrics.
    mean, std = float(speed.mean(dtype=np.float64)), float(speed.std(dtype=np.float64))
    return TrafficData(values, np.asarray(adjacency, dtype=np.float32), ids,
                       aligned_coordinates, train_end, validation_end, mean, std)


def audit(data: TrafficData) -> dict:
    speed = data.values[:, :, 0]
    adjacency = data.adjacency
    return {
        "shape": list(data.values.shape),
        "speed_observations": int(speed.size),
        "zero_speed_readings": int(np.count_nonzero(speed == 0)),
        "nan_speed_readings": int(np.isnan(speed).sum()),
        "nonself_edges": int(np.count_nonzero(adjacency) - np.count_nonzero(adjacency.diagonal())),
        "self_loops": int(np.count_nonzero(adjacency.diagonal())),
        "directed": not bool(np.array_equal(adjacency, adjacency.T)),
        "split_bounds": {name: list(data.bounds(name)) for name in ("train", "validation", "test")},
        "normalization": {"mean": data.mean, "std": data.std, "fit_on": "training only"},
        "sensor_order_sha256": hashlib.sha256("\n".join(data.sensor_ids).encode()).hexdigest(),
        "graph_sha256": hashlib.sha256(adjacency.tobytes()).hexdigest(),
        "features_in_file": ["speed", "time_of_day", "day_of_week"],
        "forecast_target": "future speed",
    }
