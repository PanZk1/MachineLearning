# Workload expansion experiments

Three additions that turn the single-case repair result into a study:

1. **Damage spectrum** — corruption rate × strategy × mode, with the frozen
   ranker and the frozen predictors. Answers: does repair track the clean graph
   as damage grows, and where does it stop?
2. **Edge-level diagnosis** — AUPRC / ROC-AUC / precision at the edit budget,
   plus edit precision/recall against the injected ground truth. Answers: is the
   forecast gain coming from actually finding the wrong edges?
3. **Attribution** — two-way decomposition (spurious vs missing) and grouped
   marginal effects by distance and reciprocity. Answers: which false edges cost
   the most forecast error.

## Entry points

| Script | What it does |
| --- | --- |
| `run_spectrum.py` | Corrupts the reference graph, evaluates the damaged and repaired graph with frozen DCRNN + STGCN, records per-window errors, detection metrics and structural recovery. Resumable: an existing case file is skipped. |
| `analyze.py` | Tables (`summary.csv`), block-bootstrap CIs, figures. |
| `attribution.py` | Damage decomposition on one case. |
| `clean_windows.py` | Saves the clean per-window reference curve. |
| `merge_budget.py` | Concatenates the budget sweeps. |
| `report.py` | Builds `RESULTS.md` from whatever finished. |

## Reproduce

```sh
export DYLD_LIBRARY_PATH=/opt/anaconda3/envs/traffic-graph-repair/lib/python3.12/site-packages/torch/lib
PY=.venv-waveaudit-fusion/bin/python

$PY -u experiments/workload/run_spectrum.py \
  --output outputs/experiments/workload_spectrum_20261205 \
  --split val --device mps --grid experiments/workload/grid_main.json

$PY -u experiments/workload/clean_windows.py
$PY -u experiments/workload/attribution.py \
  --case outputs/experiments/workload_spectrum_20261205/cases/mixed_random_r10_s6251_windows.npz \
  --output outputs/experiments/workload_spectrum_20261205/attribution
$PY -u experiments/workload/analyze.py --output outputs/experiments/workload_spectrum_20261205
$PY -u experiments/workload/report.py \
  --root outputs/experiments/workload_spectrum_20261205 \
  --output outputs/experiments/workload_spectrum_20261205/RESULTS.md
```

`run_remaining.sh` chains the follow-up jobs behind the main grid.

## What is frozen

- DCRNN: `peer_methods/WaveAudit_Gradient_Repair 3/example/best.pt` (never trained here).
- STGCN: `outputs/models/stgcn_metr_la_seed7/best.pt`, trained on the **clean** graph.
- Edge ranker: `outputs/experiments/fusion_multirate_20261204/ranker.joblib`,
  fitted on 2/5/10% synthetic damage plus clean negatives.

The ranker is therefore *inside* its training range at 2–10% and *outside* it at
20–30%. That extrapolation is part of the result, not a hidden assumption.

## Reading the numbers

- Repair budget is set to the true edit count per case (a neutral, non-tuned
  setting). The budget sweep (`budget/`) shows what happens when the estimate is
  short or long, and is the honest way to describe deployment, where the count
  is unknown.
- Each case corrupts the same 1,691 later-validation windows, so cases are
  **not** independent datasets; CIs re-sample 2-hour blocks, not cases.
- STGCN is a deliberately compact adaptation, not a reproduction of the paper.
