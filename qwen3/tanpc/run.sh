#!/bin/bash
# One launch of the Qwen3-0.6B TanPC run: bash run.sh. A relaunch resumes from the last checkpoint.
# NGPU (variable or file NGPU) sets the number of GPUs and may change between launches;
# a Slurm job id in the variable or file JOBID runs it inside that allocation.
set -e
source "$(dirname "$0")/config.sh"
cd "$HERE"
S=""
[ -z "$JOBID" ] && [ -f "$HERE/JOBID" ] && JOBID=$(tr -d ' \n\r' < "$HERE/JOBID")
[ -n "$JOBID" ] && S="srun --jobid=$JOBID --overlap --mem=0 --cpus-per-task=$((NGPU * 8)) --gres=gpu:$NGPU -N1 -n1 --cpu-bind=none"

exec $S env NCCL_NVLS_ENABLE=0 $PY "$HERE/train_tanpc.py" $RECIPE \
  --dp "$NGPU" --bs "$BS" --accum "$ACCUM" --T "$T" --steps "$STEPS" --stop_at_step "$STOP_AT_STEP" \
  --data_dir "$DATA" --eval_every 250 --eval_batches 8 --eval_bs 8 --cos_every 500 \
  --save_every "$SAVE_EVERY" --keep_last 2 --milestone_tokens "$MILESTONES" --max_minutes "${MAX_MIN:-0}" \
  --seed "$SEED" --log "$HERE/train_${TAG}_tanpc.txt" --save "$HERE/ckpt_${TAG}_tanpc.pkl" --resume auto < /dev/null
