#!/bin/bash
#SBATCH -p cpuq
#SBATCH -x node7
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.log
# generic CPU runner (node7 excluded: it hangs on file I/O). usage: sbatch -J NAME slurm/9x_cpu.sh scripts/X.py [args]
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=8 PYTHONPATH=scripts
.venv/bin/python -u "$@"
