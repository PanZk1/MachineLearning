#!/bin/bash
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/86_%x_%j.log
# C3 vs inductive kriging SOTA. usage: sbatch -J NAME slurm/86_kriging.sh DATASET MODEL REL SPLIT SEED
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts TORCH_DISABLE_NATIVE_JIT=1  # torch 2.14 native-triton bmm kernel fails to build on this cluster; fall back to cuBLAS
nvidia-smi --query-gpu=name --format=csv,noheader
.venv/bin/python scripts/86_kriging.py "$@"
