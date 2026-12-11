# How much does the real road graph help traffic forecasting?

Code for the GO-MO graph-value project. This file covers how the code is laid out, which script does each step, and where results go.

## 1. Layout

| Path | Contents |
|---|---|
| `scripts/` | Experiment code. `NN_*.py` files are runnable experiments, numbered by step. Files without a number are shared modules. |
| `slurm/` | SLURM launchers, one per experiment script. Usage is in lines 8-9 of each file. |
| `thesis_package/code/` | Figure, table and PDF builders. They only read from `results/`. |
| `report/` | Builder for the 12-01 progress report. |

Not in the repo (too large, or third-party):

| Path | Contents |
|---|---|
| `data/gomo/` | GO-MO raw data, map-matching output and slices `slice_TAG/` (main slice: `slice_h1_c500_dense`) |
| `data/pems_raw/astgcn/` | PEMS04 / PEMS08 (ASTGCN release) |
| `ext/` | Upstream code: CPiRi (includes STID), AGCRN, IGNNK, INCREASE |
| `results/` | Metrics as JSON, models as `.pt`. `results/resolution/` is an old v1 with a bug in the downsampling; use `resolution_v2/`. |
| `logs/` | SLURM logs and job id lists (`*_jobids.txt`) |

## 2. Shared modules (`scripts/`)

| Module | What it does | Used by |
|---|---|---|
| `stdata.py` | Data protocol for all forecasting runs: loads PEMS04/08 and GO-MO slices, aggregates to interval DT (mean of non-missing values in each block), chronological split, 12-in/12-out windows, calendar mean profiles (used for residual learning and regime strata) | 82, 84, 85, 95 |
| `dcrnn.py` | PyTorch DCRNN (Li et al. 2018), following the official TF version. Optional node-id embedding (`emb_dim`). | 40, 41, 71, 72, 82, 84, 85, 95 |
| `gomo_common.py` | Reads the OSM road network (RNG) into directed edge arrays, sensor table, text normalization | 31, 33, 88, 91, 93, gomo_audit |
| `gomo_graph.py` | Builds the real directed graph by first-hit contraction on the OSM arterial network | 33, 91, 93 |
| `gomo_corrupt.py` | Graph corruption spec strings (`del:P:SEED`, `adddist:...`, etc.) | 40, 41, 61, 71, 72, gomo_audit |
| `gomo_calendar.py` | GO-MO calendar features (`FEAT=tod|cal`) | 40, 41, 71, 72, 88 |
| `gomo_audit.py` | Label-free graph audit and repair (HistGB, cross-fitted) | 71, 72 |

If you change the data protocol, change it in `stdata.py` only, then run `.venv/bin/python scripts/check_stdata.py`. It compares the module bit-for-bit against the pre-refactor inline code (kept locally in `scratch/pre_refactor/`) on every dataset and interval.

## 3. Pipeline

Run with `sbatch -J NAME slurm/<launcher>.sh ARGS`. CPU jobs use `slurm/9x_cpu.sh`, which excludes node7 (its file I/O hangs). All scripts run with `.venv/bin/python` and `PYTHONPATH=scripts`; the launchers set this up.

### 3.0 Data and the real graph (GO-MO)
| Script | What it does | Output | Launcher |
|---|---|---|---|
| `30_gomo_ingest.py` | Yearly CSV to Parquet, plus per-sensor monthly quality stats | `data/gomo/traffic_2024.parquet`, `results/30_quality_2024.npz` | `30_ingest.sh` |
| `31_gomo_match.py` | Learns a sensor-to-directed-road-segment matcher from geometry and metadata only (no traffic data) | `data/gomo/match.npz`, `results/31_match_report.json` | - |
| `33_gomo_slice.py` | Picks sensors, builds the real graph, cuts the time range, validates | `data/gomo/slice_TAG/` (`flow.npy`, `graph.npz`, `meta.json`) | `33_slice_main.sh` etc. |

### 3.1 Original plan: audit and repair the graph (did not work, F1/F3)
| Script | What it does | Output |
|---|---|---|
| `40_train_dcrnn.py`, `41_frozen_eval.py` | Train DCRNN on a slice, then freeze it and test with corrupted graphs | `results/dcrnn/`, `results/frozen_*.json` |
| `50_wave_events.py` | Can LWR traffic-wave events tell edge direction? (F3) | `results/50_wave_*.json` |
| `60_cpiri_train.py`, `61_cpiri_attention.py` | End-to-end CPiRi training; compare its attention with the real graph | `results/cpiri/`, `results/61_attn_*.json` |
| `70_sundial_cache.py` | Cache Sundial hidden states (needed by 72) | `slice_TAG/sundial_*.npy` |
| `71_audit_eval.py` | Closed loop: corrupt, audit, repair, evaluate with frozen DCRNN (F1: the repairer never changes the graph) | `results/audit/` |

### 3.2 C1: for sensors with history, graph ≈ node identity
| Script | What it does | Output | Figure |
|---|---|---|---|
| `72_cpiri_graph.py` | Transformer with graph structural bias on cached Sundial features; graph / ID / augmentation ablations | `results/cpiri_graph/` | Fig1 |
| `82_resolution.py` | DCRNN: no graph / ID only / graph only / graph + ID, across intervals. `GRAPH=err-*` retrains on real matching-error graphs; `RESID=1` learns only the calendar residual | `results/resolution_v2/` | Fig2, Fig8 |
| `83_resolution_summary.py` | Summary of graph gains from 82 | `results/83_resolution_summary_v2.json` | - |
| `84_scenario_eval.py` | 82 results split by regime, time of day, horizon and node degree | `results/84_scenario_eval.json` | Fig3 |
| `85_model_zoo.py` | GWNet / STID with 4 graph settings; `RESID=1` for residual-only | `results/zoo/` | text, Fig9 |

### 3.3 Reconstructing a broken sensor (F4)
| Script | What it does | Output | Figure |
|---|---|---|---|
| `72_cpiri_graph.py TARGET=recon` | Reconstruct masked sensors (`slurm/73_recon.sh`) | `results/cpiri_graph/` | Fig5 |
| `74_recon_baselines.py`, `75_recon_summary.py` | Non-learned baselines; summary | `results/75_recon_summary_*.json` | Fig5 |
| `76_error_strata.py` | Does the graph help more where geometry is ambiguous? (F2: no) | `results/76_error_strata_*.json` | - |

### 3.4 C3: new sensors with no history
| Script | What it does | Output | Figure |
|---|---|---|---|
| `72_cpiri_graph.py HOLDOUT=0.2` | Inductive new-sensor test (`slurm/77_newsensor.sh`) | `results/cpiri_graph/` | Fig6 |
| `78_newsensor_summary.py` | Summary and baseline comparison | `results/78_newsensor_summary_*.json` | Fig6 |
| `79_newsensor_replicate.py` | Replication on 6 GO-MO slices and PEMS | `results/79_newsensor_replicate.json` | - |
| `86_kriging.py` | IGNNK / INCREASE kriging baselines | `results/kriging/` | - |
| `88_g2i.py`, `89_g2i_summary.py` | Our G2I method (F8: did not pass the bar) | `results/g2i/`, `results/89_g2i_summary.json` | - |

### 3.5 C2: edge direction can't be recovered from data
| Script | What it does | Output | Figure |
|---|---|---|---|
| `90_dir_feasibility.py` | Edge existence and direction from data alone | `results/90_dir_feasibility_*.json` | Fig4 |
| `91_dir_tiebreak.py` | Can traffic data help the matcher pick direction on two-way roads? | `results/91_dir_tiebreak_*.json` | Fig4c |
| `92_dir_resolution.py` | Direction accuracy vs. sampling interval (PEMS, 5-60 min) | `results/92_dir_resolution.json` | Fig7 |
| `94_dir_synthetic.py` | Checks the decay bound on synthetic data (C2 theory) | `results/94_dir_synthetic.json` | - |

### 3.6 C1.3b / C4: real matching errors, where the error comes from
| Script | What it does | Output | Figure |
|---|---|---|---|
| `93_real_errors.py` | Error graphs following how the real matching pipeline fails | `slice_h1_c500_dense/W_err_*.npy`, `results/93_real_errors.json` | - |
| `95_real_err_eval.py` | Frozen DCRNN tested on real error graphs | `results/95_real_err_eval.json` | Fig8a |
| `96_summary.py` | Summary of 82 retrained on error graphs and 82 residual runs | `results/96_summary.json` | Fig8 |
| `97_residual_decomp.py` | Step-by-step linear error decomposition (calendar, own residual, neighbors) | `results/97_residual_decomp_*.json` | - |
| `99_stid_resid_summary.py` | Residual STID vs. plain STID and residual DCRNN | `results/99_stid_resid_summary.json` | Fig9 |

### 3.7 Other
| Script | What it does | Output |
|---|---|---|
| `80_agcrn_missing.py` | Official AGCRN on PEMS, including missing-data settings | `results/agcrn/` |
| `check_stdata.py` | Regression check for `stdata.py` | stdout only |

## 4. Models

| Model | Summary | Code |
|---|---|---|
| DCRNN | Diffusion graph convolution inside a GRU encoder-decoder. Needs a graph; without one it reduces to a GRU shared across nodes. | `scripts/dcrnn.py` |
| GWNet | Dilated gated temporal conv + graph conv + learned adaptive adjacency | `GWNet` in `85_model_zoo.py` |
| STID | No graph, no recurrence: last 12 steps + node, time-of-day and day-of-week embeddings, residual MLP, 12-step output. The graph-only variant drops the node embedding and adds one round of road-graph message passing after each MLP layer. | `STIDG` in `85_model_zoo.py`; MLP from `ext/CPiRi/baselines/STID` |
| Graph Transformer | Frozen Sundial encodes each sensor; channel Transformer without positional encoding, plus a graph structural bias | `72_cpiri_graph.py` |
| AGCRN, IGNNK, INCREASE | Official code | `ext/` |

## 5. Reproducibility

- Main experiments use 3 seeds (0/1/2). DCRNN and STID reproduce bit-for-bit on the same GPU model (checked 12-02). GWNet does not: its convolutions pick non-deterministic cuDNN algorithms, so two runs with the same seed differ by about 1%. Only the 3-seed mean is reported for GWNet.
- z-score stats, calendar profiles and HA use the training split only.
- To rebuild figures after new results: `.venv/bin/python thesis_package/code/make_figures.py`, then `.venv/bin/python thesis_package/code/build_pdf.py` (needs reportlab on `PYTHONPATH`).
