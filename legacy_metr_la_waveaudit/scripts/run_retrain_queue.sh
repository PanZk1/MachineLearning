#!/bin/bash
# Retrain protocol: DCRNN from scratch on corrupted and on repaired graphs (seed 0, 20 epochs), serially on MPS.
cd /Users/pz/projects/MachineLearning/Project; source .venv/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
for g in delete_random_0.2_1000_corrupt delete_random_0.2_1000_repair add_dist_matched_0.2_1000_corrupt add_dist_matched_0.2_1000_repair; do
  python scripts/05_train_dcrnn.py 0 20 data/graphs/$g.npy rt_$g > logs/05_dcrnn_rt_$g.log 2>&1
done
