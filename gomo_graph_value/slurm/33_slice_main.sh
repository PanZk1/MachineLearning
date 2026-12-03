#!/bin/bash
#SBATCH -J slice_main
#SBATCH -p cpuq
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/33_slice_h1_c500_dense.log
# MAIN slice (decided 2026-11-29): Jan-Jun 2024, 500 sensors, q >= 0, monthly good-reading fraction >= 0.6, road-name filter
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=8 PYTHONPATH=scripts GOODMIN=0.6 NAMEFILT=1
.venv/bin/python scripts/33_gomo_slice.py learned 500 h1_c500_dense 2024 1 6 0.0
