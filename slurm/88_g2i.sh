#!/bin/bash
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -o logs/88_%x_%j.log
# G2I (Graph-to-Identity) for never-observed sensors. usage: sbatch -J NAME slurm/88_g2i.sh DATASET VAR SPLIT SEED
#   DATASET = gomo | gomo_<slice> | PEMS04 | PEMS08 ; VAR = full | euclid | none | noid | nores | nolevel
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts TORCH_DISABLE_NATIVE_JIT=1
nvidia-smi --query-gpu=name --format=csv,noheader
.venv/bin/python scripts/88_g2i.py "$@"
