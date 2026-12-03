#!/bin/bash
#SBATCH -J dcrnn
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 23:00:00
#SBATCH -o logs/40_%x_%j.log
# usage: sbatch -J NAME slurm/40_train.sh SLICE SPEC SEED
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python scripts/40_train_dcrnn.py "$@"
