"""Figure for 10% mixed-corruption edge recovery, with bin counts shown."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def accumulate(rows, error: str, family: str):
    totals = defaultdict(lambda: [0, 0])
    for row in rows:
        for key, cell in row[error][family].items():
            totals[int(key)][0] += cell['corrected_errors']
            totals[int(key)][1] += cell['injected_errors']
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    if data['status'] != 'complete':
        raise ValueError('Grouped analysis incomplete')
    selected = {strategy: [row for row in data['cases']
                           if row['mode'] == 'mixed' and row['rate_percent'] == 10
                           and row['strategy'] == strategy]
                for strategy in ('random', 'distance_matched')}
    if any(len(rows) != 2 for rows in selected.values()):
        raise ValueError('Expected two 10% mixed cases per strategy')
    cutoffs = data['distance_cutoffs_km']
    degree = data['degree_cutoffs']
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.25), layout='constrained',
                             sharey=True)
    colors = {'random': '#0072B2', 'distance_matched': '#D55E00'}
    titles = {'random': 'Random corruption',
              'distance_matched': 'Distance-matched corruption'}

    # The two controls are placed on the same error family, but the first
    # panel deliberately shows only the harder matched false-edge scenario.
    ax = axes[0]
    totals = accumulate(selected['distance_matched'], 'spurious', 'distance')
    x = np.arange(4)
    rates = [totals[i][0] / totals[i][1] if totals[i][1] else np.nan for i in x]
    bars = ax.bar(x, rates, color=colors['distance_matched'], width=0.68)
    for bar, i in zip(bars, x):
        if totals[i][1]:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + .018,
                    f"{totals[i][0]}/{totals[i][1]}", ha='center', va='bottom',
                    fontsize=8)
    labels = [f'<{cutoffs[0]:.1f}', f'{cutoffs[0]:.1f}–{cutoffs[1]:.1f}',
              f'{cutoffs[1]:.1f}–{cutoffs[2]:.1f}', f'≥{cutoffs[2]:.1f}']
    ax.set_xticks(x, labels)
    ax.set_title('False edges: harder when nearby')
    ax.set_xlabel('Sensor distance (km)')
    ax.set_ylabel('Injected errors corrected')

    ax = axes[1]
    width = .36
    for offset, strategy in ((-.5, 'random'), (.5, 'distance_matched')):
        totals = accumulate(selected[strategy], 'missing', 'source_out_degree')
        rates = [totals[i][0] / totals[i][1] if totals[i][1] else np.nan for i in x]
        ax.bar(x + offset * width, rates, width=width, color=colors[strategy],
               label=titles[strategy], alpha=.94)
    ax.set_xticks(x, [f'<{degree[0]:g}', f'{degree[0]:g}–{degree[1]:g}',
                      f'{degree[1]:g}–{degree[2]:g}', f'≥{degree[2]:g}'])
    ax.set_title('Missing edges by source out-degree')
    ax.set_xlabel('Reference out-degree bin')
    ax.legend(frameon=False, loc='lower right', fontsize=8)
    for axis in axes:
        axis.set_ylim(0, 1.08)
        axis.set_yticks(np.linspace(0, 1, 6),
                        [f'{p:.0%}' for p in np.linspace(0, 1, 6)])
        axis.grid(axis='y', color='#D6D6D6', linewidth=.7)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Repair quality varies with the type of graph error', fontsize=12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor='white')
    fig.savefig(args.output.with_suffix('.png'), dpi=200, facecolor='white')
    args.output.with_suffix('.json').write_text(json.dumps({
        'source': str(args.input.resolve()),
        'selection': 'METR-LA, 10% mixed damage, two graph seeds per strategy',
        'interpretation': ('Labels give corrected/injected errors. Two seeds reuse '
                           'the same network, so counts are descriptive and are '
                           'not independent experimental replicates.'),
    }, indent=2))
    plt.close(fig)


if __name__ == '__main__':
    main()
