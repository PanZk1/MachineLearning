#!/bin/bash
#SBATCH -p cpuq
#SBATCH -x node7
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH -o logs/117_%x_%j.log
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=16 PYTHONPATH=scripts
.venv/bin/python -u scripts/"$@"
