"""Two-panel MAE60 figure for the 20 matched repair-control cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--spectrum', type=Path, required=True)
    parser.add_argument('--controls', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = json.loads((args.spectrum / 'summary.json').read_text())
    controls = json.loads((args.controls / 'summary.json').read_text())
    if controls['status'] != 'complete' or len(controls['cases']) != 40:
        raise ValueError('All 20 cases and two control methods must be complete')
    clean = source['clean']['dcrnn']['12']['mae']
    source_rows = {(row['strategy'], row['rate_percent']): row
                   for row in source['rows'] if row['mode'] == 'mixed'
                   and row['budget_scale'] == 1.0}
    control_rows = {(row['strategy'], row['rate_percent'], row['method']): row
                    for row in controls['summary'] if row['mode'] == 'mixed'}
    rates = [2, 5, 10, 20, 30]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2), sharey=True,
                             layout='constrained')
    styles = [
        ('Corrupted graph', '#D55E00', 'o', '-'),
        ('Random edits', '#777777', 's', '--'),
        ('Pearson edits', '#CC79A7', '^', '-.'),
        ('Joint diagnosis', '#0072B2', 'D', '-'),
    ]
    for ax, strategy in zip(axes, ('random', 'distance_matched')):
        values = {'Corrupted graph': [], 'Joint diagnosis': [],
                  'Random edits': [], 'Pearson edits': []}
        counts = []
        for rate in rates:
            row = source_rows[strategy, rate]
            counts.append(row['seeds'])
            values['Corrupted graph'].append(row['dcrnn_corrupted_mae60'])
            values['Joint diagnosis'].append(row['dcrnn_repaired_mae60'])
            for method, label in (('random', 'Random edits'),
                                  ('pearson', 'Pearson edits')):
                control = control_rows[strategy, rate, method]
                if control['cases'] != row['seeds']:
                    raise ValueError('Case counts differ across methods')
                values[label].append(control['mae60_mean'])
        for label, color, marker, linestyle in styles:
            ax.plot(rates, values[label], color=color, marker=marker,
                    linestyle=linestyle, linewidth=1.75, markersize=5,
                    label=label)
        ax.axhline(clean, color='black', linewidth=1, linestyle=':',
                   label='Clean graph')
        ax.set_xticks(rates, [f'{rate}%' for rate in rates])
        ax.set_title('Random false edges' if strategy == 'random'
                     else 'Distance-matched false edges')
        ax.set_xlabel('Mixed graph corruption level')
        ax.grid(axis='y', color='#D6D6D6', linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        for rate, number in zip(rates, counts):
            if number == 1:
                ax.annotate('1 seed', (rate, values['Corrupted graph'][rates.index(rate)]),
                            xytext=(0, 6), textcoords='offset points',
                            ha='center', fontsize=7)
    axes[0].set_ylabel('Frozen DCRNN MAE at 60 min (mph)')
    axes[1].legend(frameon=False, fontsize=8, loc='upper left', ncol=2)
    fig.suptitle('Matched repair controls on the same damaged graphs', fontsize=12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor='white')
    fig.savefig(args.output.with_suffix('.png'), facecolor='white', dpi=200)
    args.output.with_suffix('.json').write_text(json.dumps({
        'source_spectrum': str((args.spectrum / 'summary.json').resolve()),
        'source_controls': str((args.controls / 'summary.json').resolve()),
        'interpretation': ('Same 1691 later-validation windows and oracle edit '
                           'budgets. Two graph seeds for 2%, 5%, and 10%; '
                           'one seed for 20% and 30%. The clean graph is a '
                           'reference, not an attainable guarantee.'),
    }, indent=2))
    plt.close(fig)


if __name__ == '__main__':
    main()
