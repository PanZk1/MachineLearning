#!/bin/bash
#SBATCH -J audit
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/71_%x_%j.log
# usage: sbatch [--export=ALL,MODES=..,PS=..,GROUPS=..,OUT=..] slurm/71_audit.sh SLICE MODEL_SEED
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=8 PYTHONPATH=scripts
.venv/bin/python scripts/71_audit_eval.py "$@"
