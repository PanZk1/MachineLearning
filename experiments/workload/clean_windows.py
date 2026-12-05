"""Persist clean-reference per-window errors for the later-validation split.

Only used as the reference curve in the hourly analysis figure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fusion'))

from pilot import ROOT, PEER, np, threadpool_limits, load_data, DCRNNData, \
    configure_device, verify_release  # noqa: E402
import run_spectrum as R  # noqa: E402


def main():
    configure_device('cpu')
    verify_release()
    raw = load_data(ROOT)
    data = DCRNNData(PEER / 'example/data')
    backbones = R.Backbones(raw, data, 'val', 'mps')
    out = ROOT / 'outputs/experiments/workload_spectrum_20261205'
    totals = backbones.dcrnn_windows(raw.adjacency)
    np.savez_compressed(out / 'clean_val_windows.npz',
                        sae=totals['sae'], sse=totals['sse'], count=totals['count'],
                        starts=backbones.starts)
    stgcn = R.summarize(backbones.stgcn_windows(raw.adjacency))
    (out / 'clean_val_stgcn.json').write_text(json.dumps(stgcn, indent=2))
    (out / 'clean_val_windows.json').write_text(json.dumps(
        dict(windows=len(backbones.starts),
             mae60=R.summarize(totals)['12']['mae'],
             stgcn_mae60=stgcn['12']['mae']), indent=2))
    print('clean windows saved', len(backbones.starts),
          'dcrnn', R.summarize(totals)['12']['mae'], 'stgcn', stgcn['12']['mae'])


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
