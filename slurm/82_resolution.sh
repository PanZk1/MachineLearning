#!/bin/bash
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -o logs/82_%x_%j.log
# graph value vs sampling interval. usage: sbatch -J NAME slurm/82_resolution.sh DATASET DT GRAPH SEED  (DATASET=PEMS04|PEMS08|gomo, GRAPH=true|identity)
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
nvidia-smi --query-gpu=name --format=csv,noheader
.venv/bin/python scripts/82_resolution.py "$@"
