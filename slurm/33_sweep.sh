#!/bin/bash
#SBATCH -J lift_sweep
#SBATCH -p cpuq
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o logs/33_sweep_%x.log
# usage: sbatch -J TAG --export=ALL,GOODMIN=..,NAMEFILT=.. slurm/33_sweep.sh N TAG M0 M1 QMIN
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
.venv/bin/python scripts/33_gomo_slice.py learned $1 $2 2024 $3 $4 $5
