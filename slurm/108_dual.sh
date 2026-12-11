#!/bin/bash
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o logs/108_%x_%j.log
# missing-input forecasting, dual-path gate (108). usage: sbatch -J NAME slurm/108_dual.sh SEED
#   env: DATA (h1_c500_dense | PEMS04 | PEMS08) DT SELF FUSE GW NODEID HOLDOUT HSEED EPOCHS EVAL_ONLY EVQ
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
.venv/bin/python -u scripts/108_dual_gate.py ${DATA:-h1_c500_dense} "$@"
