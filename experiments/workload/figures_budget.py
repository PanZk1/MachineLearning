"""Two compact panels that replace the budget and direction tables."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('outputs/experiments/workload_spectrum_20261205')


def main():
    budget = json.loads((ROOT / 'budget' / 'summary.json').read_text())['rows']
    budget = [r for r in budget if r['strategy'] == 'random']
    budget.sort(key=lambda r: r['budget_scale'])
    clean = budget[0]['dcrnn_clean_mae60']

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3))

    axis = axes[0]
    scales = [r['budget_scale'] for r in budget]
    maes = [r['dcrnn_repaired_mae60'] for r in budget]
    errors = [r['remaining_errors'] for r in budget]
    bars = axis.bar([f'{s:.2f}×' for s in scales], maes, color='#4C6EF5', width=0.6)
    for bar, mae, err in zip(bars, maes, errors):
        axis.text(bar.get_x() + bar.get_width() / 2, mae + 0.002,
                  f'{mae:.3f}\n{err:.0f} edges', ha='center', va='bottom', fontsize=7.5)
    axis.axhline(clean, color='#2F9E44', ls=':', lw=1.2)
    axis.text(0.02, clean + 0.001, 'clean', color='#2F9E44', fontsize=7.5,
              transform=axis.get_yaxis_transform())
    axis.axhline(4.272, color='#E8590C', ls='--', lw=1.0)
    axis.text(0.02, 4.274, 'damaged 4.272', color='#E8590C', fontsize=7.5,
              transform=axis.get_yaxis_transform())
    axis.set_ylim(3.93, 4.30)
    axis.set_xlabel('edit budget (multiple of the true edit count)')
    axis.set_ylabel('60-min MAE (mph)')
    axis.set_title('a. more budget, fewer residual edges', fontsize=9)

    axis = axes[1]
    sym = json.loads((ROOT / 'direction' / 'symmetric' / 'summary.json').read_text())['rows']
    labels, values_sym, values_aware, clean_vals = [], [], [], []
    for mode, name in (('delete', 'delete only'), ('add', 'inject only')):
        left = next(r for r in sym if r['mode'] == mode)
        right = json.loads((ROOT / 'direction' / ('delete' if mode == 'delete' else 'add')
                            / 'summary.json').read_text())['rows'][0]
        labels.append(name)
        values_sym.append(left['dcrnn_repaired_mae60'])
        values_aware.append(right['dcrnn_repaired_mae60'])
        clean_vals.append(right['dcrnn_clean_mae60'])
    x = np.arange(len(labels))
    width = 0.34
    axis.bar(x - width / 2, values_sym, width, color='#ADB5BD', label='symmetric budget')
    axis.bar(x + width / 2, values_aware, width, color='#1C7ED6',
             label='direction-aware budget')
    for xi, a, b in zip(x, values_sym, values_aware):
        axis.text(xi - width / 2, a + 0.004, f'{a:.3f}', ha='center', fontsize=7.5)
        axis.text(xi + width / 2, b + 0.004, f'{b:.3f}', ha='center', fontsize=7.5)
    axis.axhline(clean_vals[0], color='#2F9E44', ls=':', lw=1.2, label='clean reference')
    axis.axhline(4.073, color='#E8590C', ls='--', lw=1.0)
    axis.text(0.02, 4.075, 'damaged 4.073', color='#E8590C', fontsize=7.5,
              transform=axis.get_yaxis_transform())
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_ylim(3.90, 4.35)
    axis.set_ylabel('60-min MAE (mph)')
    axis.set_title('b. a symmetric budget destroys one-sided damage', fontsize=9)
    axis.legend(fontsize=7.5, frameon=False, loc='upper left')

    fig.tight_layout()
    fig.savefig('report/fig_budget.png', bbox_inches='tight', dpi=200)
    print('saved fig_budget.png')


if __name__ == '__main__':
    main()
