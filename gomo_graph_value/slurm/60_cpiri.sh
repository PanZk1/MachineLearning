#!/bin/bash
#SBATCH -J cpiri
#SBATCH -p week-long
#SBATCH --gres=gpu:a5000:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 6-00:00:00
#SBATCH -o logs/60_%x_%j.log
# usage: sbatch -J NAME [--export=ALL,EPOCHS=..,FT=..,MAXB=..] slurm/60_cpiri.sh SLICE SEED
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python scripts/60_cpiri_train.py "$@"
