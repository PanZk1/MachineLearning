"""Second attribution pass: binary out-degree, Louvain community and direction flip.

Same marginal-effect protocol as attribution.py, different groupings of the
injected edges. Groups partition edges within each family (degree, community,
direction), but forecast effects need not add because graph edits interact.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fusion'))

from pilot import (ROOT, PEER, np, torch, threadpool_limits, load_data,  # noqa: E402
                   DCRNNData, configure_device, verify_release)
import run_spectrum as R  # noqa: E402

def communities(reference):
    """Weighted Louvain communities of the undirected reference topology."""
    import networkx as nx
    symmetric = np.maximum(reference, reference.T)
    np.fill_diagonal(symmetric, 0)
    graph = nx.from_numpy_array(symmetric)
    groups = nx.algorithms.community.louvain_communities(
        graph, weight='weight', seed=7103, resolution=1.0)
    membership = np.full(len(reference), -1, dtype=np.int32)
    for group_id, nodes in enumerate(groups):
        membership[list(nodes)] = group_id
    assert np.all(membership >= 0)
    return membership


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    args = parser.parse_args()
    configure_device('cpu'); verify_release()
    raw = load_data(ROOT)
    data = DCRNNData(PEER / 'example/data')
    backbones = R.Backbones(raw, data, 'val', args.device)
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)

    with np.load(args.case) as z:
        observed, spurious, missing = z['graph_corrupted'], z['spurious'], z['missing']
    reference = raw.adjacency
    off = ~np.eye(len(reference), dtype=bool)
    pairs = np.argwhere(spurious & off)
    membership = communities(reference)
    out_degree = np.count_nonzero((reference > 0) & off, axis=1)

    quartile = np.quantile(out_degree, [0.25, 0.5, 0.75])
    degree_bin = np.digitize(out_degree[pairs[:, 0]], quartile)
    same_community = membership[pairs[:, 0]] == membership[pairs[:, 1]]
    is_flip = np.array([missing[j, i] for i, j in pairs], dtype=bool)
    print(f'{len(pairs)} injected edges: {is_flip.sum()} direction flips, '
          f'{same_community.sum()} within a community', flush=True)

    baseline = R.summarize(backbones.dcrnn_windows(observed))['12']['mae']
    clean = R.summarize(backbones.dcrnn_windows(reference))['12']['mae']
    total = baseline - clean

    groups = {}
    for q in range(4):
        mask = degree_bin == q
        groups[f'degree_q{q + 1}'] = pairs[mask]
    for flag, tag in ((True, 'same_community'), (False, 'cross_community')):
        groups[tag] = pairs[same_community == flag]
    for flag, tag in ((True, 'direction_flip'), (False, 'new_direction')):
        groups[tag] = pairs[is_flip == flag]

    detail = {}
    for name, chosen in groups.items():
        if not len(chosen):
            continue
        graph = observed.copy()
        graph[chosen[:, 0], chosen[:, 1]] = 0
        mae = R.summarize(backbones.dcrnn_windows(graph))['12']['mae']
        delta = baseline - mae
        detail[name] = dict(edges=int(len(chosen)), restored_mae60=mae,
                            marginal_mae60_reduction=float(delta),
                            share_of_total_damage=float(delta / total))
        print(f'{name:18s} edges={len(chosen):3d} delta={delta:+.3f} '
              f'share={delta / total:+.2f}', flush=True)

    R.write(out / 'attribution2.json', dict(
        case=str(args.case), clean=clean, damaged=baseline, total_damage=float(total),
        community_method='weighted Louvain on symmetrised reference graph',
        communities=int(np.unique(membership).size),
        degree_method='binary directed out-degree in reference graph',
        groups=detail))
    print(json.dumps(dict(total_damage=total), indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
