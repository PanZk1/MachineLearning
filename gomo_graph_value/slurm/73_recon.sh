#!/bin/bash
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o logs/73_%x_%j.log
# broken-sensor reconstruction ablation (72 TARGET=recon). usage: sbatch -J NAME slurm/73_recon.sh VARIANT SEED [SLICE] [EPOCHS]
#   variants = what the model knows about a masked sensor besides the other sensors' data:
#   none      nothing                         id        sensor identity (= its past profile)
#   geo       straight-line geometry + heading, no road graph
#   graph     geometry + true directed graph (adjacency bias + topology features)
#   graphonly true directed graph, no geometry features
#   data      historical correlation / wave features with others (no geometry, no graph)
#   all       geometry + graph + data         *_id      same + sensor identity
cd /home/pzhou27/project/ML_task
V=$1; SEED=$2; SL=${3:-h1_c500_dense}; export EPOCHS=${4:-40}
export OMP_NUM_THREADS=4 PYTHONPATH=scripts TARGET=recon NMISS=0.6 NMIN=0.05 EVAL_NMISS=0.1,0.3,0.5 \
       EVSPECS=del:0.2,rev:0.2,mix:0.2 EVSEEDS=0,1,2 AUG=0 GRAPH=bias USE_A=0 NSTRUCT=0 NODEID=0
B=${V%_aug}; [[ $V == *_aug ]] && export AUG=1   # *_aug: train with corrupted-graph augmentation (72 AUG=1)
case ${B%_id} in
  none)      export GRAPH=none ;;
  id)        export GRAPH=none ;;
  geo)       export FEATS=geo,head ;;
  graph)     export FEATS=geo,head,struct,ctx USE_A=1 NSTRUCT=1 ;;
  graphonly) export FEATS=struct,ctx USE_A=1 NSTRUCT=1 ;;
  data)      export FEATS=data,wave ;;
  all)       export FEATS=geo,head,struct,ctx,data,wave USE_A=1 NSTRUCT=1 ;;
  *) echo "unknown variant $V"; exit 1 ;;
esac
[[ $B == *_id || $B == id ]] && export NODEID=1
export RUN=${SL}__recon_${V}__s${SEED}; [[ $EPOCHS != 40 ]] && RUN=${RUN}_ep${EPOCHS}
nvidia-smi --query-gpu=name --format=csv,noheader
echo "variant=$V GRAPH=$GRAPH FEATS=$FEATS USE_A=$USE_A NSTRUCT=$NSTRUCT NODEID=$NODEID"
.venv/bin/python scripts/72_cpiri_graph.py $SL $SEED
