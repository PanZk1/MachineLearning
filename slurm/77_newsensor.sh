#!/bin/bash
#SBATCH -p day-long
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o logs/77_%x_%j.log
# inductive NEW-sensor test (72 HOLDOUT): 20% of sensors never observed in training (no history, no id signal, no data
# pair stats); only location / heading / road-graph position known. usage: sbatch -J NAME slurm/77_newsensor.sh TARGET VARIANT HSEED [SLICE]
#   TARGET = fcst (forecast new sensors' next 3 h from the others) | recon (virtual sensing of their current values)
#   variants as 73_recon.sh: none id geo graph graphonly all (+ _aug = corrupted-graph training)
cd /home/pzhou27/project/ML_task
TG=$1; V=$2; HS=$3; SL=${4:-h1_c500_dense}
export OMP_NUM_THREADS=4 PYTHONPATH=scripts TARGET=$TG HOLDOUT=0.2 HSEED=$HS EVSPECS=del:0.2,rev:0.2,mix:0.2 EVSEEDS=0,1,2 \
       AUG=0 GRAPH=bias USE_A=0 NSTRUCT=0 NODEID=0 EPOCHS=${EPOCHS:-40}
if [[ $TG == recon ]]; then export NMISS=0.6 NMIN=0.05 EVAL_NMISS=0.0,0.3; else export NMISS=0.3 NMIN=0.0 EVAL_NMISS=0.0; fi
B=${V%_aug}; [[ $V == *_aug ]] && export AUG=1
case ${B%_id} in
  none|id)   export GRAPH=none ;;
  geo)       export FEATS=geo,head ;;
  graph)     export FEATS=geo,head,struct,ctx USE_A=1 NSTRUCT=1 ;;
  graphonly) export FEATS=struct,ctx USE_A=1 NSTRUCT=1 ;;
  all)       export FEATS=geo,head,struct,ctx,data,wave USE_A=1 NSTRUCT=1 ;;
  *) echo "unknown variant $V"; exit 1 ;;
esac
[[ $B == *_id || $B == id ]] && export NODEID=1
export RUN=${SL}__new_${TG}_${V}__h${HS}; [[ $EPOCHS != 40 ]] && RUN=${RUN}_ep${EPOCHS}
echo "target=$TG variant=$V HSEED=$HS GRAPH=$GRAPH FEATS=$FEATS USE_A=$USE_A NSTRUCT=$NSTRUCT NODEID=$NODEID AUG=$AUG"
.venv/bin/python scripts/72_cpiri_graph.py $SL $HS
