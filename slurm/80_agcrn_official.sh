#!/bin/bash
#SBATCH -J agcrn_off
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 20:00:00
#SBATCH -o logs/80_%x_%j.log
# official AGCRN reproduction, unchanged hyper-parameters. usage: sbatch -J NAME --export=ALL,DATASET=PEMSD4 slurm/80_agcrn_official.sh
cd /home/pzhou27/project/ML_task/ext/AGCRN/model
nvidia-smi --query-gpu=name --format=csv,noheader
../../../.venv/bin/python Run.py --dataset $DATASET --mode train
