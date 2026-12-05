#!/bin/zsh
# Sequential follow-up jobs. Waits for the main grid, then runs the remaining
# sweeps one after another so the MPS device is never shared.
set -u
cd /Users/lyj/emory/homework/ML_Project || exit 1
export DYLD_LIBRARY_PATH=/opt/anaconda3/envs/traffic-graph-repair/lib/python3.12/site-packages/torch/lib
PY=.venv-waveaudit-fusion/bin/python
OUT=outputs/experiments/workload_spectrum_20261205
LOG=$OUT/pipeline.log
: > "$LOG"

echo "[$(date +%H:%M:%S)] waiting for main grid" >> "$LOG"
while [ ! -f "$OUT/status.json" ]; do sleep 15; done
echo "[$(date +%H:%M:%S)] grid complete" >> "$LOG"

# 1. clean per-window reference curve (for the hourly figure)
$PY -u experiments/workload/clean_windows.py >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] clean windows done" >> "$LOG"

# 2. attribution on the 10% random case
$PY -u experiments/workload/attribution.py \
  --case "$OUT/cases/mixed_random_r10_s6251_windows.npz" \
  --output "$OUT/attribution" >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] attribution done" >> "$LOG"

# 3. repair-budget sensitivity at 10%
for scale in 0.50 0.75 0.85; do
  $PY -u experiments/workload/run_spectrum.py \
    --output "$OUT/budget/$scale" --split val --device mps \
    --grid experiments/workload/grid_budget_$scale.json \
    --repair-scale $scale 1.0 >> "$LOG" 2>&1
  $PY -u experiments/workload/analyze.py --output "$OUT/budget/$scale" >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] budget $scale done" >> "$LOG"
done
$PY -u experiments/workload/merge_budget.py "$OUT/budget" >> "$LOG" 2>&1

# 4. ends of the spectrum on the held-out test split (2000 windows)
$PY -u experiments/workload/run_spectrum.py \
  --output "$OUT/test_ends" --split test --device mps --window-limit 2000 \
  --grid experiments/workload/grid_test_ends.json >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] test ends done" >> "$LOG"

# 5. final analysis and report
$PY -u experiments/workload/analyze.py --output "$OUT" >> "$LOG" 2>&1
$PY -u experiments/workload/report.py --root "$OUT" --output "$OUT/RESULTS.md" >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] all done" >> "$LOG"
