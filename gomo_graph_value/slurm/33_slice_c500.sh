#!/bin/bash
#SBATCH -J gomo_slice
#SBATCH -p cpuq
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o logs/33_slice_c500_learned.log
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=8 PYTHONPATH=scripts
.venv/bin/python scripts/33_gomo_slice.py learned 500 c500_learned
