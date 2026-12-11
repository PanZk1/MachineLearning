#!/bin/bash
#SBATCH -J gomo_ingest
#SBATCH -p cpuq
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o logs/30_ingest_2024.log
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=8 PYTHONPATH=scripts
.venv/bin/python scripts/30_gomo_ingest.py 2024 data/gomo/raw/traffic_data_2024.csv
