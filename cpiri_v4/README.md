# CPiRi V4: sensor-graph diagnosis and iterative repair

This directory contains Yujia Luo's METR-LA V4 code, frozen resources and
previously recorded results. It is separate from `gomo_graph_value/` and
`legacy_metr_la_waveaudit/`. Packaging this contribution does **not** constitute
a new experiment or a completed fusion with the other team member's method.

## What V4 does

1. Use eight CPiRi relationship features (both orientations, mean ranks,
   stability-corrected ranks and their contrasts), plus five geographic and
   correlation features.
2. Add 24 directed/weighted features computed from the currently corrupted graph.
   **37 is the total feature count, not the number of geometric features.**
3. Fit task-specific histogram gradient-boosted classifiers on synthetic training
   corruptions. Five members use different negative samples.
4. Rank missing-edge and spurious-edge candidates using the ensemble mean minus
   a disagreement penalty. These are ranking scores, not calibrated probabilities.
5. Remove up to 10 and add up to 10 edges per iteration, refresh the structural
   features, and lock edited pairs. Existing V4 runs use 120 removals and 120 additions.
6. Measure forecast changes using a frozen official METR-LA DCRNN checkpoint,
   rebuilding diffusion supports for each graph.

CPiRi's contribution remains to be established by a matched **without-CPiRi**
ablation. Including its features alone is not evidence that they cause the gains.

## Directory map

| Directory | Contents |
|---|---|
| `graph_repair/` | Data loading, corruption, scoring, ensemble repair and frozen inference |
| `scripts/` | Setup check, validation, historical evaluation and forecast-guided pilot |
| `resources/attention/` | Cached CPiRi/correlation scores and their provenance |
| `resources/protocol/` | Original training/validation graph seed configuration |
| `configs/` | Original CPiRi pilot/full-training configuration, for provenance |
| `outputs/models/` | Converted frozen DCRNN weights and conversion verification |
| `reference_results/` | Existing experiment CSV/JSON files, kept separate from new runs |
| `results/` | New runs, ignored by Git |
| `tests/` | Small data-independent correctness checks |

## Setup

Use Python 3.12. Run commands **from this `cpiri_v4` directory**:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Raw traffic files are not uploaded. If you already have the original project,
choose either of these two ways to provide the data:

```bash
# Option A: use the original local workspace without copying its data.
export V4_DATA_WORKSPACE="/absolute/path/to/ML_Project"

# Option B: copy the two large traffic files into this directory's ignored paths.
python scripts/prepare_local_data.py --workspace "/absolute/path/to/ML_Project"
```

For option A, the original workspace must contain:

```text
CPiRi/datasets/METR-LA/{data.dat,desc.json,adj_mx.pkl}
DCRNN/data/metr-la.h5
DCRNN/data/sensor_graph/{adj_mx.pkl,graph_sensor_locations.csv}
```

For a new machine, obtain these trusted METR-LA files from the original CPiRi and
DCRNN project resources or the team's data storage. `data.dat` must be float32
with shape `(34272, 207, 3)`, in the sensor order recorded in `adj_mx.pkl`.
The small graph files and descriptor are already included for option B. The
loader checks sensor ordering and the equality of both reference adjacency
matrices. Pickle graph files should only be loaded from trusted sources.

Check the complete local setup before starting an experiment:

```bash
python scripts/check_setup.py
python scripts/check_setup.py --smoke-ensemble
```

The second command fits a **two-member, one-training-graph smoke ensemble** and
does not reproduce or replace the five-member V4 results.

## Running the existing experiments

The wrapper limits CPU threads to four. It preserves the original algorithms
and settings; the packaged scripts only adapt directory locations.

```bash
python scripts/run_experiment.py validate-ranking
python scripts/run_experiment.py validate-forecast
```

The existing forecast-guided reranking pilot can also be reproduced:

```bash
python scripts/run_experiment.py fusion-pilot
python scripts/run_experiment.py fusion-validation
```

This pilot uses random edit interventions and ridge regression on calibration
windows. It is **not** the other team member's LightGBM/gradient repair plus
constrained weight optimization, which has not been integrated here.

Historical evaluation commands:

```bash
python scripts/run_experiment.py evaluate-hard
python scripts/run_experiment.py evaluate-random
```

Existing runs already inspected these graph seeds. Rerunning them reproduces a
historical evaluation; it is not a new untouched final test after further tuning.
All scripts refuse to overwrite an existing output directory.

## Scope and limitations of the recorded results

- METR-LA's reference adjacency is a distance-kernel benchmark graph. Recovering
  it does not establish recovery of the actual physical road topology.
- The edge classifiers use labelled synthetic corruptions of the **same known
  reference topology**. Different corruption seeds do not create an unseen road
  network or hide every edge's reference status from training. This is a
  supervised same-network corruption benchmark, not evidence of label-free
  recovery of an unknown graph.
- Attention is cached from a **three-epoch, reduced-data CPiRi pilot**, using 128
  training windows. Orientation and the temporal penalty were selected on
  validation graphs. Full CPiRi training has not been reproduced by this package.
- Existing forecast evaluation uses one official frozen DCRNN checkpoint and
  128 evenly spaced test windows, with ten graph seeds per corruption strategy.
  It is not a three-predictor-seed/full-test-window experiment.
- A 10% mixed corruption deletes approximately 10% of reference non-self edges
  and adds the same number of spurious edges: approximately 304 errors in total.
- Recovery is `(MAE_corrupted - MAE_repaired) / (MAE_corrupted - MAE_clean)`.
  This differs from the percentage reduction of total MAE.
- `64_...` records hard-corruption MAE60 around **5.0369 -> 4.3851** and
  approximately **45.4%** mean per-seed gap recovery; `67_...` records random
  corruption. Read their protocols and per-seed rows with the summary tables.

## Sources

- CPiRi: <https://github.com/JasonStraka/CPiRi>
- DCRNN and METR-LA: <https://github.com/liyaguang/DCRNN>
- DCRNN's MIT license is preserved at `third_party/DCRNN_LICENSE`.
- `SOURCE_MANIFEST.json` records the original relative source paths and hashes
  of packaged artifacts. The frozen DCRNN conversion was previously checked
  against TensorFlow; its original provenance JSON is included.

Before claiming a combined method, compare V4, the teammate method and their
fusion using the same data, checkpoint, corruption instances and evaluation
windows. Select all new settings on validation data, then freeze the protocol
for a separate final evaluation.
