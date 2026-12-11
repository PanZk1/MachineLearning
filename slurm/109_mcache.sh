#!/bin/bash
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/109_%x_%j.log
# Sundial cache under real outage masks. usage: sbatch -J NAME slurm/109_mcache.sh SLICE POOL(tr|te) SEED
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
.venv/bin/python -u scripts/109_masked_cache.py "$@"
