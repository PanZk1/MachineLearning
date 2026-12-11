#!/bin/bash
#SBATCH -J sundcache
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/70_%x_%j.log
# usage: sbatch slurm/70_cache.sh SLICE
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
.venv/bin/python scripts/70_sundial_cache.py "$@"
