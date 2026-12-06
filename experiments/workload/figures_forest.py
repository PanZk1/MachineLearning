"""Forest plot of the paired MAE gain for every case, with its block-bootstrap CI."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fusion'))
from analyze import paired  # noqa: E402

OUT = Path('outputs/experiments/workload_spectrum_20261205')


def main():
    cases = sorted((OUT / 'cases').glob('*_windows.npz'))
    rows = []
    for path in cases:
        meta = json.loads(path.with_name(path.name.replace('_windows.npz', '.json')).read_text())
        stats = paired(OUT / 'cases', path.name.replace('_windows.npz', ''))['dcrnn']
        meta_ = meta['case']
        rows.append(dict(label=f"{meta_['mode']}/{meta_['strategy'].replace('_', '-')}"
                               f"/{int(round(meta_['rate'] * 100))}%/s{meta_['seed']}",
                         mode=meta_['mode'], strategy=meta_['strategy'],
                         rate=meta_['rate'], **stats))
    rows.sort(key=lambda r: (r['mode'] != 'mixed', r['rate'], r['strategy']))

    fig, axis = plt.subplots(figsize=(6.6, 5.4))
    colours = {'mixed': {'random': '#4C6EF5', 'distance_matched': '#E8590C'},
               'delete': {'random': '#868E96', 'distance_matched': '#868E96'},
               'add': {'random': '#ADB5BD', 'distance_matched': '#ADB5BD'}}
    for y, row in enumerate(rows):
        colour = colours[row['mode']][row['strategy']]
        axis.plot([row['ci_low'], row['ci_high']], [y, y], color=colour, lw=1.6)
        axis.plot(row['delta_mae'], y, 'o', color=colour, ms=5)
        axis.text(0.985, y, f"{row['delta_mae']:+.3f}", fontsize=6.2,
                  va='center', ha='right', color='#495057',
                  transform=axis.get_yaxis_transform())
    axis.axvline(0, color='#212529', lw=0.9, ls='--')
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([r['label'] for r in rows], fontsize=7)
    axis.set_xlabel('MAE recovered by repair (mph), damaged $-$ repaired')
    axis.set_title('Every case, paired 95% CI (2-hour block bootstrap)', fontsize=9)
    axis.set_xlim(-0.32, 0.78)
    axis.invert_yaxis()
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, lw=2, label=l) for l, c in
               (('random', '#4C6EF5'), ('distance matched', '#E8590C'),
                ('one-sided (10%)', '#ADB5BD'))]
    axis.legend(handles=handles, fontsize=7, frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig('report/fig_forest.png', bbox_inches='tight', dpi=200)
    print('saved fig_forest.png with', len(rows), 'cases')


if __name__ == '__main__':
    main()
