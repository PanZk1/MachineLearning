# CS 534 final project — graph error diagnosis and repair (Luo Yujia)

This branch contains **only my part** of the project: the final report and the
experiments I ran for it. The teammates' directories (`WaveAudit_Gradient_Repair 2/3`,
`gomo_graph_value`, `legacy_metr_la_waveaudit`) exist on `main` and are intentionally
not copied here.

## Where to look

| Path | What it is |
| --- | --- |
| **`final_report/CS534_Final_Report.pdf`** | the report (12 pages) |
| `final_report/main.tex` | LaTeX source, figures included in the same folder |
| `experiments/workload/` | every script that produced the numbers in the report |
| `graph_repair/` | shared library the scripts import (data loading, graph utilities, STGCN) |
| `outputs/experiments/workload_spectrum_20261205/` | per-case JSON, per-window error arrays, tables, figures |
| `outputs/models/stgcn_metr_la_seed7/` | the frozen STGCN checkpoint used as the second backbone |

## What the experiments are

A controlled study of graph repair with frozen forecasters on METR-LA:

- 20 corruption cases (2/5/10/20/30%, random vs distance-matched, mixed vs one-sided)
  evaluated with a frozen DCRNN and a frozen STGCN on the same 1,691 windows;
- edge-level diagnosis metrics (AUPRC / AUC / precision at the edit budget);
- a two-way attribution of the forecast loss to injected and missing edges, plus
  groupings by distance, degree, community and direction flip;
- ablations on the edit budget and on budgeting by direction;
- structure-learning baselines (correlation kNN, distance kNN, random control) that
  ask what happens if the reference graph is ignored altogether.

Headline numbers: clean 60-minute MAE 3.947 mph; 10% random damage 4.272 repaired to
4.031; distance-matched damage beyond 10% is not repaired (7% and −7% recovery at
20% and 30%); a symmetric edit budget turns a one-sided 4.073 into 4.294, while a
direction-aware budget recovers to 4.012.

## Reproducing

The scripts expect the project layout of `main` (peer code under
`peer_methods/WaveAudit_Gradient_Repair 3`, METR-LA under `DCRNN/data/`, and the
frozen edge ranker under `outputs/experiments/fusion_multirate_20261204/`), which is
where the checkpoints and the dataset live. Those artefacts are not duplicated here.

```sh
export DYLD_LIBRARY_PATH=/opt/anaconda3/envs/traffic-graph-repair/lib/python3.12/site-packages/torch/lib
PY=.venv-waveaudit-fusion/bin/python

# main spectrum (resumable; skips cases already on disk)
$PY -u experiments/workload/run_spectrum.py \
  --output outputs/experiments/workload_spectrum_20261205 \
  --split val --device mps --grid experiments/workload/grid_main.json

# tables, block-bootstrap intervals, figures
$PY -u experiments/workload/analyze.py --output outputs/experiments/workload_spectrum_20261205
$PY -u experiments/workload/report.py  --root outputs/experiments/workload_spectrum_20261205 \
  --output outputs/experiments/workload_spectrum_20261205/RESULTS.md
```

`experiments/workload/README.md` documents every script, the frozen assets and the
protocol caveats.

## Rebuilding the report

TeX is compiled with `tectonic` (no local TeX installation needed):

```sh
cd final_report && tectonic main.tex
```

Two placeholders in the source must be filled before submission: the author block and
the per-member contribution table / repository link.
