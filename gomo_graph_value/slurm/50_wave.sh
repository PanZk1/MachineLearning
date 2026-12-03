#!/bin/bash
#SBATCH -J wave
#SBATCH -p cpuq
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o logs/50_wave_%x.log
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=8 PYTHONPATH=scripts
.venv/bin/python -W ignore scripts/50_wave_events.py $1
