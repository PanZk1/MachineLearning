# Graph-repair extension protocol (2026-12-05)

The research question remains: given an already trained graph forecaster and a
damaged sensor adjacency, can we diagnose wrong connections, repair the graph,
and recover forecasting accuracy without retraining the forecaster?

## Matched repair controls

`compare_simple_repairs.py --all-cases` uses the 20 existing damage cases, the
same 1,691 later-validation windows, the same frozen DCRNN parameters, and the
same per-case add/remove budget and new-edge weight rule. It compares the
existing joint ranker against random edits and training-only Pearson scores.
The edit counts are evaluator-known oracle budgets. The controls are
diagnostic baselines, not GTS or IDGL implementations.

For mixed corruption, the existing ranker outputs are reused. For one-sided
corruption, the ranker is rerun with the direction-correct budget. This is
necessary because the original spectrum's one-sided runs used the opposite
edit direction. The corrected graph matrices are saved with SHA-256 checks
against their forecast records so later backbone and edge-group analysis
cannot accidentally use the original invalid one-sided repairs. No method is
selected on the evaluation windows.

## Error-type analysis

`diagnosis_groups.py` measures recovery of each injected missing or spurious
edge after repair. It groups errors by binary reference out-degree, weighted
Louvain community membership, geographic distance relative to reference-edge
quartiles, and whether the opposite direction was also damaged. These
reference-derived labels are used **only after** repair for analysis. The
20-case JSON records all cases; the four one-sided cases are valid for method
conclusions only when the direction-corrected graph files are supplied. The
10% mixed comparisons are valid regardless of that correction.

## Learned structure versus repair

The existing correlation-kNN and distance-kNN full replacement controls are
feature-built graphs evaluated through the frozen DCRNN. They do not settle a
comparison to a *trained* graph learner. A trained GTS-style structure learner
would require its own training/validation run, and its forecast metric must be
reported separately from frozen-DCRNN evaluation: its learned edges are
optimized for its own predictor. A direct adjacency-gradient update under a
frozen DCRNN is a prediction-guided graph optimizer, not GTS or IDGL.

The compact Graph WaveNet code now also has an **adaptive-only** mode, with
learned node embeddings producing its graph from training-period traffic.
Static and adaptive modes have the same temporal and diffusion layers and can
be trained with matched seeds, windows, epochs, and early-stopping rules. The
adaptive model never receives the external graph and is therefore unchanged
by each corruption/repair intervention. This is a learned-structure forecasting
control, explicitly **not** an implementation of GTS or IDGL.

## Backbone sensitivity

The current report covers frozen DCRNN and a compact frozen STGCN. A static
graph Graph WaveNet can be added after training once on the clean graph and
then evaluated on the exact same damaged/repaired graph files. AGCRN learns
its own adaptive adjacency; without a supplied-graph pathway, it is a useful
graph-independent control, but cannot be counted as a third measurement of
the same external graph edits. Any new backbone must declare architecture,
training split, checkpoint selection, graph inputs, and evaluation windows.

## Second network and retraining

PEMS-BAY data are sourced from Zenodo record 4263971. The alignment audit
checks the HDF5 checksum, 325 sensor IDs against the DCRNN graph, a 70/10/20
chronological split, and daylight-saving continuity in UTC. This audit is a
prerequisite, not a repair result. A comparable repair experiment needs a
PEMS-BAY CPiRi representation, a newly fitted ranker from training-period
synthetic corruptions, an aligned frozen predictor, and new held-out damage
seeds. METR-LA weights and ranker must not silently be reused as if the
second-network protocol were complete.

For repair-then-retrain, clean, corrupted, and repaired graphs should each
receive a separately trained DCRNN with matched initial seed, training data,
epoch/early-stop rule, and test windows. This answers a different operational
question from the primary frozen-predictor result. Earlier team retraining
used different repair graphs and cannot substitute for the current method.
