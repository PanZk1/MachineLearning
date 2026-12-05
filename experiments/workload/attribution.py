"""Where does the forecast damage come from, and which false edges matter most?

Two-way decomposition (spurious vs missing) plus marginal contributions of
grouped spurious/missing edges, measured with the same frozen DCRNN.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fusion'))

from pilot import (ROOT, PEER, np, torch, threadpool_limits,  # noqa: E402
                   load_data, DCRNNData, dcrnn, evaluation,
                   configure_device, verify_release, geographic_distances)
import run_spectrum as R  # noqa: E402


def variants(observed, reference, missing, spurious):
    no_spurious = observed.copy()
    no_spurious[spurious] = 0
    no_missing = observed.copy()
    no_missing[missing] = reference[missing]
    return dict(corrupted=observed, spurious_removed=no_spurious,
                missing_restored=no_missing, reference=reference)


def groups_spurious(spurious, reference, distances):
    pairs = np.argwhere(spurious)
    if not len(pairs):
        return {}
    d = distances[pairs[:, 0], pairs[:, 1]]
    quartiles = np.quantile(d, [0.25, 0.5, 0.75])
    labels = np.digitize(d, quartiles)
    out = {}
    for q in range(4):
        chosen = pairs[labels == q]
        mask = np.zeros_like(spurious)
        mask[chosen[:, 0], chosen[:, 1]] = True
        bounds = [0.0, *quartiles, float(d.max())]
        out[f'distance_q{q + 1}'] = dict(mask=mask, count=len(chosen),
                                         distance_range=[float(bounds[q]), float(bounds[q + 1])])
    reciprocal = np.array([reference[j, i] > 0 for i, j in pairs])
    for flag, tag in ((True, 'duplicates_reciprocal_edge'), (False, 'novel_direction')):
        chosen = pairs[reciprocal == flag]
        if not len(chosen):
            continue
        mask = np.zeros_like(spurious)
        mask[chosen[:, 0], chosen[:, 1]] = True
        out[tag] = dict(mask=mask, count=len(chosen))
    return out


def groups_missing(missing, distances):
    pairs = np.argwhere(missing)
    if not len(pairs):
        return {}
    d = distances[pairs[:, 0], pairs[:, 1]]
    quartiles = np.quantile(d, [0.25, 0.5, 0.75])
    labels = np.digitize(d, quartiles)
    out = {}
    for q in range(4):
        chosen = pairs[labels == q]
        mask = np.zeros_like(missing)
        mask[chosen[:, 0], chosen[:, 1]] = True
        out[f'distance_q{q + 1}'] = dict(mask=mask, count=len(chosen))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    args = parser.parse_args()
    configure_device('cpu')
    verify_release()
    raw = load_data(ROOT)
    data = DCRNNData(PEER / 'example/data')
    backbones = R.Backbones(raw, data, 'val', args.device)
    distances = geographic_distances(raw.coordinates)

    with np.load(args.case) as z:
        observed = z['graph_corrupted']
        missing, spurious = z['missing'], z['spurious']
    reference = raw.adjacency
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    base = variants(observed, reference, missing, spurious)
    measured = {name: R.summarize(backbones.dcrnn_windows(graph))
                for name, graph in base.items()}
    total = measured['corrupted']['12']['mae'] - measured['reference']['12']['mae']
    spurious_effect = measured['corrupted']['12']['mae'] - measured['spurious_removed']['12']['mae']
    missing_effect = measured['corrupted']['12']['mae'] - measured['missing_restored']['12']['mae']
    interaction = total - spurious_effect - missing_effect
    decomposition = dict(
        total_damage_mae=float(total),
        spurious_effect=float(spurious_effect),
        missing_effect=float(missing_effect),
        interaction=float(interaction),
        spurious_share_of_total=float(spurious_effect / total),
        missing_share_of_total=float(missing_effect / total),
        interaction_share_of_total=float(interaction / total),
        note='Marginal effects are not additive; the interaction term is the residual.')

    detail = {}
    for kind, groups in (('spurious', groups_spurious(spurious, reference, distances)),
                         ('missing', groups_missing(missing, distances))):
        for name, item in groups.items():
            graph = observed.copy()
            if kind == 'spurious':
                graph[item['mask']] = 0
            else:
                graph[item['mask']] = reference[item['mask']]
            metrics = R.summarize(backbones.dcrnn_windows(graph))
            delta = measured['corrupted']['12']['mae'] - metrics['12']['mae']
            detail[f'{kind}:{name}'] = dict(
                edges=item['count'], restored_mae60=metrics['12']['mae'],
                marginal_mae60_reduction=float(delta),
                share_of_total_damage=float(delta / total),
                **{k: v for k, v in item.items() if k not in ('mask', 'count')})

    R.write(out / 'attribution.json', dict(
        case=str(args.case), windows=int(len(backbones.starts)),
        reference=measured['reference'], corrupted=measured['corrupted'],
        decomposition=decomposition,
        clean_reference_mae60=measured['reference']['12']['mae'],
        groups=detail))
    print(json.dumps(decomposition, indent=2))
    for name, item in detail.items():
        print(f"{name:45s} edges={item['edges']:4d} "
              f"share={item['share_of_total_damage']:+.3f}")


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
