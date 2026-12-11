#!/bin/bash
#SBATCH -J cpiri_attn
#SBATCH -p day-long
#SBATCH --gres=gpu:a5000:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/61_%x_%j.log
# usage: sbatch slurm/61_attn.sh SLICE RUN
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
.venv/bin/python scripts/61_cpiri_attention.py "$@"
