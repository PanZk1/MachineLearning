#!/bin/bash
#SBATCH -J cpg
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/72_%x_%j.log
# usage: sbatch -J NAME [-p short -t 1:00:00] --export=ALL,GRAPH=..,AUG=.. slurm/72_cpiri_graph.sh SLICE SEED
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python scripts/72_cpiri_graph.py "$@"
