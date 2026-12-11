#!/bin/bash
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/114_%x_%j.log
# PEMS Sundial caches (clean + 3 tr + 3 te masked). usage: sbatch -J NAME slurm/114_pems_cache.sh PEMS04 15
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
.venv/bin/python -u scripts/114_pems_sundial_cache.py "$@"
