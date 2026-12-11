#!/bin/bash
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o logs/84_%x_%j.log
# scenario-stratified graph gain on the 82_resolution v2 checkpoints. usage: sbatch -J scen slurm/84_scenario.sh [DATASET ...]
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
.venv/bin/python scripts/84_scenario_eval.py "$@"
