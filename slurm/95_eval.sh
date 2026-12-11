#!/bin/bash
#SBATCH -p short
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/95_%j.log
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
.venv/bin/python -u scripts/95_real_err_eval.py
