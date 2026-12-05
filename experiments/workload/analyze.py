"""Analyse the damage-spectrum run: tables, block-bootstrap CIs, figures.

Reads only completed case files written by run_spectrum.py. No model runs here.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLOCK = 24          # 2-hour circular blocks of 5-minute windows
REPS = 4000
ROOT = Path(__file__).resolve().parents[2]


def metrics_from_windows(npz_path: Path) -> dict:
    """Recompute MAE at 15/30/60 min from the stored per-window arrays.

    This is the single source of truth for forecast metrics; the JSON files keep
    a copy written at run time, which is only used for progress printing.
    """
    out = {}
    with np.load(npz_path) as z:
        for backbone in ('dcrnn', 'stgcn'):
            for role in ('corrupted', 'repaired'):
                sae = z[f'{backbone}_{role}_sae']
                count = z[f'{backbone}_{role}_count']
                columns = (2, 5, 11) if sae.shape[1] == 12 else (0, 1, 2)
                for column, step in zip(columns, (3, 6, 12)):
                    mass = count[:, column].sum()
                    out[f'{backbone}_{role}_mae{step * 5}'] = float(
                        sae[:, column].sum() / mass)
    return out


def summarize_case(case: dict, npz_path: Path) -> dict:
    out = metrics_from_windows(npz_path)
    out['remaining_errors'] = case['structure']['repaired']['remaining_errors']
    out['edit_precision'] = case['structure']['repaired']['edit_precision']
    out['edit_recall'] = case['structure']['repaired']['edit_recall']
    out['correct_rate'] = case['structure']['repaired']['correct_rate']
    for task in ('missing', 'spurious'):
        det = case['detection'][task]
        if 'undefined' in det:
            out[f'{task}_auprc'] = np.nan
            out[f'{task}_auc'] = np.nan
            out[f'{task}_p_at_k'] = np.nan
            continue
        out[f'{task}_auprc'] = det['auprc_ap']
        out[f'{task}_auc'] = det['roc_auc']
        out[f'{task}_p_at_k'] = det['precision_at_k']
        out[f'{task}_prevalence'] = det['prevalence']
    return out


def block_bootstrap(delta: np.ndarray, mass: np.ndarray, block=BLOCK, reps=REPS, seed=20261205):
    """Circular block bootstrap of the pooled per-window MAE difference."""
    n = len(delta)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = np.arange(n_blocks)[:, None] * block + np.arange(block)[None, :]
    starts = starts % n
    observed = delta.sum() / mass.sum()
    draws = np.empty(reps)
    for r in range(reps):
        idx = starts[rng.integers(0, n_blocks, n_blocks)].ravel()
        draws[r] = delta[idx].sum() / mass[idx].sum()
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(delta_mae=float(observed), ci_low=float(lo), ci_high=float(hi),
                p_two_sided=float(2 * min((draws <= 0).mean(), (draws >= 0).mean())))


def paired(case_dir: Path, stem: str) -> dict:
    with np.load(case_dir / f'{stem}_windows.npz') as z:
        out = {}
        for backbone in ('dcrnn', 'stgcn'):
            delta = z[f'{backbone}_corrupted_sae'][:, 2] - z[f'{backbone}_repaired_sae'][:, 2]
            count = z[f'{backbone}_corrupted_count'][:, 2]
            keep = count > 0
            out[backbone] = block_bootstrap(delta[keep].astype(np.float64),
                                            count[keep].astype(np.float64))
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    protocol = json.loads((out / 'protocol.json').read_text())
    split = protocol['split']
    clean = json.loads((out / f'clean_{split}.json').read_text())
    clean_npz = out / f'clean_{split}_windows.npz'
    if clean_npz.exists():
        with np.load(clean_npz) as z:
            sae, count = z['sae'], z['count']
            clean['dcrnn']['12']['mae'] = float(sae[:, 2].sum() / count[:, 2].sum())
    # STGCN's clean curve is measured separately (12-step output).
    clean_stgcn = json.loads((out / 'clean_val_stgcn.json').read_text()) \
        if (out / 'clean_val_stgcn.json').exists() else None
    if clean_stgcn is not None:
        clean['stgcn'] = clean_stgcn

    rows = []
    for path in sorted((out / 'cases').glob('*.json')):
        case = json.loads(path.read_text())
        record = summarize_case(case, path.with_name(path.stem + '_windows.npz'))
        record.update(case['case'])
        record['name'] = path.stem
        record['bootstrap'] = paired(out / 'cases', path.stem)
        rows.append(record)
    if not rows:
        raise SystemExit('no completed cases')

    table = defaultdict(list)
    for row in rows:
        key = (row['mode'], row['strategy'], int(round(row['rate'] * 100)))
        table[key].append(row)

    summary = []
    for (mode, strategy, rate), group in sorted(table.items()):
        entry = dict(mode=mode, strategy=strategy, rate_percent=rate, seeds=len(group),
                     budget_scale=float(protocol['repair_scale'][0]))
        for backbone in ('dcrnn', 'stgcn'):
            for role in ('corrupted', 'repaired'):
                entry[f'{backbone}_{role}_mae60'] = float(np.mean(
                    [g[f'{backbone}_{role}_mae60'] for g in group]))
            reference = clean[backbone]['12']['mae']
            entry[f'{backbone}_clean_mae60'] = reference
            ratios = []
            for g in group:
                gap = g[f'{backbone}_corrupted_mae60'] - reference
                ratios.append(np.nan if gap <= 0.005 else
                              (g[f'{backbone}_corrupted_mae60']
                               - g[f'{backbone}_repaired_mae60']) / gap)
            entry[f'{backbone}_recovered_ratio'] = float(np.nanmean(ratios))
        entry['remaining_errors'] = float(np.mean([g['remaining_errors'] for g in group]))
        entry['edit_precision'] = float(np.mean([g['edit_precision'] for g in group]))
        entry['edit_recall'] = float(np.mean([g['edit_recall'] for g in group]))
        entry['correct_rate'] = float(np.mean([g['correct_rate'] for g in group]))
        for task in ('missing', 'spurious'):
            entry[f'{task}_auprc'] = float(np.nanmean([g[f'{task}_auprc'] for g in group]))
            entry[f'{task}_auc'] = float(np.nanmean([g[f'{task}_auc'] for g in group]))
            entry[f'{task}_p_at_k'] = float(np.nanmean([g[f'{task}_p_at_k'] for g in group]))
        for backbone in ('dcrnn', 'stgcn'):
            entry[f'{backbone}_ci_low'] = float(np.mean(
                [g['bootstrap'][backbone]['ci_low'] for g in group]))
            entry[f'{backbone}_ci_high'] = float(np.mean(
                [g['bootstrap'][backbone]['ci_high'] for g in group]))
        summary.append(entry)

    summary.sort(key=lambda e: (e['mode'] != 'mixed', e['strategy'], e['rate_percent']))
    (out / 'summary.json').write_text(json.dumps(dict(
        split=split, windows=protocol['windows'], clean=clean, rows=summary,
        full_rows=rows), indent=2, default=float))

    header = ['mode', 'strategy', 'rate_percent', 'dcrnn_clean_mae60',
              'dcrnn_corrupted_mae60', 'dcrnn_repaired_mae60', 'dcrnn_recovered_ratio',
              'dcrnn_ci_low', 'dcrnn_ci_high', 'stgcn_corrupted_mae60',
              'stgcn_repaired_mae60', 'stgcn_recovered_ratio',
              'remaining_errors', 'edit_precision', 'edit_recall',
              'missing_auprc', 'spurious_auprc', 'spurious_auc', 'spurious_p_at_k']
    with (out / 'summary.csv').open('w') as handle:
        handle.write(','.join(header) + '\n')
        for entry in summary:
            handle.write(','.join(
                f"{entry[h]:.4f}" if isinstance(entry[h], float) else str(entry[h])
                for h in header) + '\n')

    # ------------------------------------------------------------------ figures
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 160})
    mixed = [e for e in summary if e['mode'] == 'mixed']
    if mixed:
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
        axis = axes[0]
        for strategy, colour in (('random', '#4C6EF5'), ('distance_matched', '#E8590C')):
            pts = [e for e in mixed if e['strategy'] == strategy]
            if not pts:
                continue
            rates = [e['rate_percent'] for e in pts]
            axis.plot(rates, [e['dcrnn_corrupted_mae60'] for e in pts], '--o',
                      color=colour, lw=1.4, ms=4,
                      label=f'{strategy.replace("_", "-")}: damaged')
            axis.plot(rates, [e['dcrnn_repaired_mae60'] for e in pts], '-o',
                      color=colour, lw=2.0, ms=4,
                      label=f'{strategy.replace("_", "-")}: repaired')
        axis.axhline(clean['dcrnn']['12']['mae'], color='#2F9E44', lw=1.2, ls=':',
                     label='clean reference')
        axis.set_title('Frozen DCRNN: damage and repair')
        axis.set_xlabel('corrupted share of true edges (%)')
        axis.set_ylabel('60-min MAE (mph)')
        axis.legend(fontsize=7.5, frameon=False, loc='upper left')

        axis = axes[1]
        for strategy, colour in (('random', '#4C6EF5'), ('distance_matched', '#E8590C')):
            pts = [e for e in mixed if e['strategy'] == strategy]
            if not pts:
                continue
            axis.plot([e['rate_percent'] for e in pts],
                      [100 * e['dcrnn_recovered_ratio'] for e in pts],
                      '-o', color=colour, lw=2, ms=4,
                      label=strategy.replace('_', '-'))
        axis.axhline(0, color='#868E96', lw=0.9)
        axis.axhline(100, color='#2F9E44', lw=1.0, ls=':')
        axis.set_title('Fraction of the damage removed')
        axis.set_xlabel('corrupted share of true edges (%)')
        axis.set_ylabel('recovery ratio (%)')
        axis.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / 'figure_spectrum.png', bbox_inches='tight')
        plt.close(fig)

        # A second backbone, deliberately on its own scale: its damage is tiny.
        fig, axis = plt.subplots(figsize=(5.4, 3.4))
        for strategy, colour in (('random', '#4C6EF5'), ('distance_matched', '#E8590C')):
            pts = [e for e in mixed if e['strategy'] == strategy]
            if not pts:
                continue
            rates = [e['rate_percent'] for e in pts]
            axis.plot(rates, [e['stgcn_corrupted_mae60'] for e in pts], '--o',
                      color=colour, lw=1.4, ms=4,
                      label=f'{strategy.replace("_", "-")}: damaged')
            axis.plot(rates, [e['stgcn_repaired_mae60'] for e in pts], '-o',
                      color=colour, lw=2.0, ms=4,
                      label=f'{strategy.replace("_", "-")}: repaired')
        axis.axhline(clean['stgcn']['12']['mae'], color='#2F9E44', lw=1.2, ls=':',
                     label='clean reference')
        axis.set_title('Frozen STGCN: the same graphs, far less damage')
        axis.set_xlabel('corrupted share of true edges (%)')
        axis.set_ylabel('60-min MAE (mph)')
        axis.set_ylim(clean['stgcn']['12']['mae'] - 0.12,
                      clean['stgcn']['12']['mae'] + 0.16)
        axis.legend(fontsize=7.5, frameon=False, loc='upper left')
        fig.tight_layout()
        fig.savefig(out / 'figure_backbone.png', bbox_inches='tight')
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for axis, task in zip(axes, ('spurious', 'missing')):
        for strategy, colour in (('random', '#4C6EF5'), ('distance_matched', '#E8590C')):
            pts = [e for e in mixed if e['strategy'] == strategy]
            if not pts:
                continue
            axis.plot([e['rate_percent'] for e in pts], [e[f'{task}_auprc'] for e in pts],
                      '-o', color=colour, lw=2, ms=4, label=strategy.replace('_', '-'))
        axis.set_title(f'edge diagnosis: {task} edges')
        axis.set_xlabel('corrupted share (%)')
        axis.set_ylabel('AUPRC')
        axis.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'figure_detection.png', bbox_inches='tight')
    plt.close(fig)

    hourly_figure(out, split)
    print((out / 'summary.csv').read_text())


def window_hours():
    """Hour of day for every later-validation window (5-minute resolution)."""
    import pandas as pd
    import tables
    path = ROOT / 'DCRNN/data/metr-la.h5'
    with tables.open_file(path) as handle:
        index = pd.to_datetime(handle.root.df.axis1[:])
    starts = np.arange(25703, 27417 - 23, dtype=np.int64)
    stamps = index[starts]
    return stamps.hour + stamps.minute / 60.0


def hourly_figure(out: Path, split: str) -> None:
    """Does the damage concentrate in rush hours?"""
    case_path = out / 'cases' / 'mixed_random_r10_s6251_windows.npz'
    if not case_path.exists() or split != 'val':
        return
    hours = window_hours()
    bins = np.floor(hours).astype(int)
    with np.load(case_path) as z:
        curves = {}
        for backbone, colour in (('dcrnn', '#4C6EF5'), ('stgcn', '#2F9E44')):
            for role, style in (('corrupted', '--'), ('repaired', '-')):
                sae = z[f'{backbone}_{role}_sae'][:, 2]
                count = z[f'{backbone}_{role}_count'][:, 2]
                curve = []
                for hour in range(24):
                    mask = bins == hour
                    curve.append(sae[mask].sum() / max(count[mask].sum(), 1))
                curves[f'{backbone}_{role}'] = np.asarray(curve)
        clean_path = out / f'clean_{split}_windows.npz'
        clean_curve = None
        if clean_path.exists():
            with np.load(clean_path) as c:
                sae, count = c['sae'][:, 2], c['count'][:, 2]
                clean_curve = np.asarray([
                    sae[bins == h].sum() / max(count[bins == h].sum(), 1)
                    for h in range(24)])
    fig, axis = plt.subplots(figsize=(7.2, 3.4))
    axis.plot(np.arange(24), curves['dcrnn_corrupted'], '--o', color='#4C6EF5',
              ms=3, lw=1.4, label='DCRNN, damaged (10% mixed)')
    axis.plot(np.arange(24), curves['dcrnn_repaired'], '-o', color='#4C6EF5',
              ms=3, lw=2.0, label='DCRNN, repaired')
    if clean_curve is not None:
        axis.plot(np.arange(24), clean_curve, ':', color='#2F9E44', lw=1.4,
                  label='DCRNN, clean reference')
    axis.set_xlabel('hour of day (local clock of the benchmark index)')
    axis.set_ylabel('60-min MAE (mph)')
    axis.set_xticks(range(0, 24, 3))
    axis.legend(fontsize=8, frameon=False)
    axis.set_title('Damage is not uniform across the day')
    fig.tight_layout()
    fig.savefig(out / 'figure_hourly.png', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
