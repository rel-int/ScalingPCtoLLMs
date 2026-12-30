#!/bin/bash
# One (re)launch of the ViT-Ti/16 TanPC run: bash run.sh (resumes automatically).
# If the file JOBID holds a Slurm job id, the run is started inside that allocation with srun.
set -e
source "$(dirname "$0")/config.sh"
cd "$HERE"

J=""; [ -f "$JOBID_FILE" ] && J=$(tr -d ' \n\r' < "$JOBID_FILE")
S=""
if [ -n "$J" ]; then
  CPUS=${SLURM_CPUS_PER_RUN:-$((WORKERS + 4))}
  S="srun --jobid=$J --overlap --mem=0 --cpus-per-task=$CPUS --gres=gpu:$NG -N1 -n1 --cpu-bind=none"
fi
ENV_VARS="env TMPDIR=${TMPDIR:-/tmp} XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 NCCL_NVLS_ENABLE=0 OMP_NUM_THREADS=1"

exec $S $ENV_VARS "$PY" "$HERE/train_vit_tanpc.py" $RECIPE \
  --dp "$NGPU" --bs "$BS" --accum "$ACCUM" --epochs "$EPOCHS" --eval_bs "${EVAL_BS:-250}" \
  --data_dir "$DATA_DIR" --workers "$WORKERS" --prefetch "$PREFETCH" \
  --log_every "${LOG_EVERY:-50}" --cos_every "${COS_EVERY:-500}" \
  --keep_last "${KEEP_LAST:-2}" --max_minutes "${MAX_MIN:-0}" \
  --seed "$SEED" --log "$HERE/train_${TAG}.txt" \
  --save "$HERE/ckpt_${TAG}.pkl" --resume auto < /dev/null
