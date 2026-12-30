#!/bin/bash
# Launch of the Qwen3-0.6B backpropagation twin: bash run.sh. Saves ckpt_${TAG}_bp_1p0B.pkl at the end; no resume.
# NGPU (variable or file NGPU) sets the number of GPUs; a Slurm job id in the variable or file JOBID runs it inside
# that allocation.
set -e
source "$(dirname "$0")/config.sh"
cd "$HERE"
S=""
[ -z "$JOBID" ] && [ -f "$HERE/JOBID" ] && JOBID=$(tr -d ' \n\r' < "$HERE/JOBID")
[ -n "$JOBID" ] && S="srun --jobid=$JOBID --overlap --mem=0 --cpus-per-task=$((NGPU * 8)) --gres=gpu:$NGPU -N1 -n1 --cpu-bind=none"

exec $S $PY "$HERE/train_bp.py" $RECIPE \
  --dp "$NGPU" --bs "$BS" --accum "$ACCUM" --T "$T" --steps "$STEPS" --stop_at_step "$STOP_AT_STEP" \
  --data_dir "$DATA" --eval_every 250 --eval_batches 8 --eval_bs 8 \
  --seed "$SEED" --log "$HERE/train_${TAG}_bp.txt" --save "$HERE/ckpt_${TAG}_bp_1p0B.pkl" < /dev/null
