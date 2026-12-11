#!/bin/bash
#SBATCH -J frozen
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o logs/41_frozen_%j.log
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
.venv/bin/python scripts/41_frozen_eval.py "$@"
