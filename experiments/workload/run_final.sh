#!/bin/zsh
set -u
cd /Users/lyj/emory/homework/ML_Project || exit 1
export DYLD_LIBRARY_PATH=/opt/anaconda3/envs/traffic-graph-repair/lib/python3.12/site-packages/torch/lib
PY=.venv-waveaudit-fusion/bin/python
OUT=outputs/experiments/workload_spectrum_20261205
LOG=$OUT/final.log
: > "$LOG"

$PY -u experiments/workload/run_spectrum.py --output "$OUT/budget/0.50" --split val \
  --device mps --grid experiments/workload/grid_budget_0.50.json \
  --repair-scale 0.50 1.0 >> "$LOG" 2>&1
$PY -u experiments/workload/analyze.py --output "$OUT/budget/0.50" >> "$LOG" 2>&1
$PY -u experiments/workload/merge_budget.py "$OUT/budget" >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] budget 0.50 done" >> "$LOG"

# One-sided damage: only restore missing edges (no deletions).
$PY -u experiments/workload/run_spectrum.py --output "$OUT/direction/delete" --split val \
  --device mps --grid experiments/workload/grid_delete.json \
  --force-budget 0 152 >> "$LOG" 2>&1
$PY -u experiments/workload/analyze.py --output "$OUT/direction/delete" >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] direction delete done" >> "$LOG"

# One-sided damage: only delete spurious edges (no additions).
$PY -u experiments/workload/run_spectrum.py --output "$OUT/direction/add" --split val \
  --device mps --grid experiments/workload/grid_add.json \
  --force-budget 152 0 >> "$LOG" 2>&1
$PY -u experiments/workload/analyze.py --output "$OUT/direction/add" >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] direction add done" >> "$LOG"

$PY -u experiments/workload/symmetric_from_main.py "$OUT" >> "$LOG" 2>&1
$PY -u experiments/workload/analyze.py --output "$OUT" >> "$LOG" 2>&1
$PY -u experiments/workload/report.py --root "$OUT" --output "$OUT/RESULTS.md" >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] final done" >> "$LOG"
