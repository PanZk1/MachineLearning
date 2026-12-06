"""Verify the external PEMS-BAY speed series and reference graph before reuse.

The speed archive is Zenodo record 4263971 (DCRNN-format PEMS-BAY). This
script only reads the data and writes a small provenance/alignment audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_MD5 = 'bfa47e6ee7cc2d665e9b62c0c95c0b41'


def file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    series, graph_file, output = (p.resolve() for p in
                                  (args.data, args.graph, args.output))
    checksum = file_hash(series, 'md5')
    if checksum != EXPECTED_MD5:
        raise ValueError(f'PEMS-BAY archive checksum mismatch: {checksum}')
    speeds = pd.read_hdf(series)
    with graph_file.open('rb') as stream:
        graph_payload = pickle.load(stream, encoding='latin1')
    if len(graph_payload) != 3:
        raise ValueError('Expected DCRNN graph triplet')
    sensor_ids, id_to_index, adjacency = graph_payload
    sensor_ids = [str(value) for value in sensor_ids]
    columns = [str(value) for value in speeds.columns]
    adjacency = np.asarray(adjacency, dtype=np.float32)
    if (speeds.shape != (52116, 325) or adjacency.shape != (325, 325)
            or columns != sensor_ids or len(set(sensor_ids)) != 325):
        raise ValueError('PEMS-BAY speed and graph sensor order/shape mismatch')
    if any(id_to_index.get(sensor_id) != index
           for index, sensor_id in enumerate(sensor_ids)):
        raise ValueError('Graph index map differs from sensor IDs')
    if not speeds.index.is_monotonic_increasing or not speeds.index.is_unique:
        raise ValueError('Timestamps are not ordered and unique')
    # The released index is Bay Area local time, so the spring daylight-saving
    # transition skips 02:00--02:55. In UTC the five-minute axis is continuous.
    utc_index = speeds.index.tz_localize('America/Los_Angeles').tz_convert('UTC')
    gaps = np.diff(utc_index.tz_localize(None).values.astype('datetime64[m]').astype('int64'))
    if not np.all(gaps == 5):
        raise ValueError('Expected a continuous five-minute UTC timestamp axis')
    if not np.isfinite(adjacency).all() or (adjacency < 0).any():
        raise ValueError('Graph weights are invalid')
    values = speeds.to_numpy(dtype=np.float32, copy=False)
    if not np.isfinite(values).all():
        raise ValueError('Speed data contains nonfinite values')
    train_end = int(0.7 * len(speeds))
    validation_end = int(0.8 * len(speeds))
    off = ~np.eye(len(sensor_ids), dtype=bool)
    result = {
        'status': 'aligned',
        'source': 'https://zenodo.org/records/4263971',
        'data': str(series), 'data_md5': checksum,
        'graph': str(graph_file), 'graph_sha256': file_hash(graph_file, 'sha256'),
        'rows': len(speeds), 'sensors': len(sensor_ids),
        'first_timestamp': str(speeds.index[0]),
        'last_timestamp': str(speeds.index[-1]),
        'timezone_interpretation': 'America/Los_Angeles, continuous in UTC',
        'zero_fraction': float(np.mean(values == 0)),
        'reference_nonself_edges': int(np.count_nonzero(adjacency[off])),
        'split': {'train': [0, train_end],
                  'validation': [train_end, validation_end],
                  'test': [validation_end, len(speeds)]},
        'note': ('Alignment audit only; no repaired PEMS-BAY experiment has run. '
                 'These are raw-timepoint 70/10/20 boundaries. The released '
                 'DCRNN checkpoint used window-based boundaries, which must '
                 'be recorded separately in any frozen-checkpoint comparison.'),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
