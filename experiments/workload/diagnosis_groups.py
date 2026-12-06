"""Post-hoc edge recovery by topology and geography on the existing 20 cases.

Reference-graph labels and communities enter analysis only; they never enter
the fitted diagnostic or the repair decision. Each category partitions the
injected errors within its family. Rates/seeds are reported separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np

from graph_repair.data import load_data


def communities(reference: np.ndarray) -> np.ndarray:
    symmetric = np.maximum(reference, reference.T)
    np.fill_diagonal(symmetric, 0)
    groups = nx.community.louvain_communities(
        nx.from_numpy_array(symmetric), weight='weight', seed=7103)
    labels = np.full(len(reference), -1, dtype=np.int32)
    for group_id, nodes in enumerate(groups):
        labels[list(nodes)] = group_id
    if np.any(labels < 0):
        raise ValueError('A sensor has no community')
    return labels


def distances_km(coordinates: np.ndarray) -> np.ndarray:
    radians = np.deg2rad(coordinates)
    latitude, longitude = radians[:, 0], radians[:, 1]
    d_latitude = latitude[:, None] - latitude[None, :]
    d_longitude = longitude[:, None] - longitude[None, :]
    half_chord = np.sin(d_latitude / 2) ** 2 + (
        np.cos(latitude[:, None]) * np.cos(latitude[None, :]) *
        np.sin(d_longitude / 2) ** 2)
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(half_chord, 0, 1)))


def grouped(mask: np.ndarray, corrected: np.ndarray, *,
            out_degree: np.ndarray, degree_cutoffs: np.ndarray,
            communities: np.ndarray, distance: np.ndarray,
            distance_cutoffs: np.ndarray, reverse_error: np.ndarray) -> dict:
    pairs = np.argwhere(mask)
    if not len(pairs):
        return {}
    source, target = pairs.T
    success = corrected[source, target]
    families = {
        'source_out_degree': np.digitize(out_degree[source], degree_cutoffs),
        'community': (communities[source] != communities[target]).astype(int),
        'distance': np.digitize(distance[source, target], distance_cutoffs),
        'reverse_error': reverse_error[target, source].astype(int),
    }
    result = {}
    for family, labels in families.items():
        bins = {}
        for group in np.unique(labels):
            selected = labels == group
            number = int(selected.sum())
            fixed = int(success[selected].sum())
            bins[str(group)] = {'injected_errors': number,
                                'corrected_errors': fixed,
                                'recovery_fraction': fixed / number}
        if sum(row['injected_errors'] for row in bins.values()) != len(pairs):
            raise AssertionError('Grouping does not partition all injected errors')
        result[family] = bins
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--corrected-one-sided', type=Path, default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    raw = load_data(root)
    reference = raw.adjacency
    off = ~np.eye(len(reference), dtype=bool)
    out_degree = np.count_nonzero((reference > 0) & off, axis=1)
    degree_cutoffs = np.quantile(out_degree, [0.25, 0.5, 0.75])
    membership = communities(reference)
    distance = distances_km(raw.coordinates)
    distance_cutoffs = np.quantile(distance[(reference > 0) & off],
                                   [0.25, 0.5, 0.75])
    cases = sorted((args.source / 'cases').glob('*.json'))
    if len(cases) != 20:
        raise ValueError(f'Expected 20 cases; found {len(cases)}')
    records = []
    for path in cases:
        with np.load(path.with_name(path.stem + '_windows.npz')) as arrays:
            observed = arrays['graph_corrupted']
            repaired = arrays['graph_repaired']
            missing = arrays['missing'].astype(bool) & off
            spurious = arrays['spurious'].astype(bool) & off
        metadata = json.loads(path.read_text())['case']
        if metadata['mode'] != 'mixed' and args.corrected_one_sided is not None:
            correction = (args.corrected_one_sided / 'cases' /
                          f'{path.stem}_ranker_corrected_graph.npz')
            record = json.loads((args.corrected_one_sided / 'cases' /
                                 f'{path.stem}_ranker_corrected.json').read_text())
            with np.load(correction) as arrays:
                repaired = arrays['graph_repaired']
            if hashlib.sha256(repaired.tobytes()).hexdigest() != record['graph_sha256']:
                raise ValueError('Corrected graph hash does not match its forecast record')
        if not np.all((reference > 0)[missing]) or not np.all((reference == 0)[spurious]):
            raise ValueError(f'Corruption labels disagree with reference: {path.stem}')
        if not np.all((observed == 0)[missing]) or not np.all((observed > 0)[spurious]):
            raise ValueError(f'Corruption labels disagree with observed graph: {path.stem}')
        records.append({
            'case': path.stem, 'strategy': metadata['strategy'],
            'mode': metadata['mode'], 'rate_percent': round(metadata['rate'] * 100),
            'reported_repair_budget_valid': (metadata['mode'] == 'mixed' or
                                            args.corrected_one_sided is not None),
            'missing': grouped(missing, repaired > 0,
                               out_degree=out_degree, degree_cutoffs=degree_cutoffs,
                               communities=membership, distance=distance,
                               distance_cutoffs=distance_cutoffs,
                               reverse_error=spurious),
            'spurious': grouped(spurious, repaired == 0,
                                out_degree=out_degree, degree_cutoffs=degree_cutoffs,
                                communities=membership, distance=distance,
                                distance_cutoffs=distance_cutoffs,
                                reverse_error=missing),
        })
    result = {
        'status': 'complete',
        'interpretation': ('Post-hoc recovery of injected reference-graph errors. '
                           'These are synthetic labels, not verified road-connectivity truth. '
                           'No ground-truth-derived feature entered repair. '
                           'One-sided source repairs used reversed edit budgets; '
                           'they are valid for method conclusions only when the '
                           'corrected-one-sided graph files are supplied.'),
        'corrected_one_sided': (str(args.corrected_one_sided.resolve())
                                if args.corrected_one_sided else None),
        'families': {
            'source_out_degree': 'binary directed reference out-degree quartiles, bins 0..3',
            'community': '0 same, 1 cross; weighted Louvain on symmetrized reference',
            'distance': 'sensor geographic distance relative to reference-edge quartiles, bins 0..3',
            'reverse_error': '0 no opposite-direction injected error, 1 opposite-direction injected error',
        },
        'degree_cutoffs': degree_cutoffs.tolist(),
        'distance_cutoffs_km': distance_cutoffs.tolist(),
        'number_of_communities': int(np.unique(membership).size),
        'cases': records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({'status': 'complete', 'cases': len(records),
                      'degree_cutoffs': result['degree_cutoffs'],
                      'distance_cutoffs_km': result['distance_cutoffs_km'],
                      'number_of_communities': result['number_of_communities']}, indent=2))


if __name__ == '__main__':
    main()
