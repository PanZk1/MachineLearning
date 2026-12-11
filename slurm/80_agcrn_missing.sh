#!/bin/bash
#SBATCH -J agcrn_m
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -o logs/80m_%x_%j.log
# usage: sbatch -J NAME --export=ALL,DATASET=..,MISS=..,RATE=..,SEED=.. slurm/80_agcrn_missing.sh
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4
.venv/bin/python scripts/80_agcrn_missing.py
