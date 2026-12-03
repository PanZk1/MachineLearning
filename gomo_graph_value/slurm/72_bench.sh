#!/bin/bash
#SBATCH -J cpg_bench
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o logs/72_%x_%j.log
# speed benchmark of 72_cpiri_graph.py: same GPU, same seed, 3 epochs, four speed settings
cd /home/pzhou27/project/ML_task
export OMP_NUM_THREADS=4 PYTHONPATH=scripts GRAPH=bias NODEID=1 AUG=0 NMISS=0.6 EVAL_NMISS=0.3 EVSPECS=del:0.2 EVSEEDS=0 EPOCHS=3
nvidia-smi --query-gpu=name --format=csv,noheader
for cfg in "0 0 0" "0 1 0" "1 1 0" "1 1 1"; do set -- $cfg
  echo "=== AMP=$1 TF32=$2 COMPILE=$3"
  AMP=$1 TF32=$2 COMPILE=$3 RUN=bench_a$1_t$2_c$3 .venv/bin/python scripts/72_cpiri_graph.py h1_c500_dense 0 2>&1 | grep -E "^ep|node-miss 0.3|Traceback|Error"
done
