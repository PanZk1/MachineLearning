#!/bin/bash
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 10:00:00
#SBATCH -o logs/85_%x_%j.log
# model coverage for C1. usage: sbatch -J NAME slurm/85_zoo.sh DATASET DT MODEL GRAPH SEED
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
nvidia-smi --query-gpu=name --format=csv,noheader
.venv/bin/python scripts/85_model_zoo.py "$@"
