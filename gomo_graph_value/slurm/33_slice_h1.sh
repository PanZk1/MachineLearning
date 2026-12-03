#!/bin/bash
#SBATCH -J gomo_slice_h1
#SBATCH -p cpuq
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/33_slice_h1_c500_learned.log
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=8 PYTHONPATH=scripts
.venv/bin/python scripts/33_gomo_slice.py learned 500 h1_c500_learned 2024 1 6
