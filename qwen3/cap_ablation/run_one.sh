#!/bin/bash
# run_one.sh <tag> <gpu>: trains the row <tag> of configs.txt (Appendix E, Table 3) with backpropagation on one GPU:
# the schedule of the main runs (2.5B tokens), stopped after 2543 steps (250M tokens).
# --branch_scale 0 is 1/sqrt(28), the scale of the main runs.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-python}
TAG=$1; G=$2; ARGS=$(awk -v t="$TAG" '$1==t {$1=""; print}' "$HERE/configs.txt")
[ -z "$ARGS" ] && { echo "unknown tag $TAG"; exit 2; }
CUDA_VISIBLE_DEVICES=$G exec $PY "$HERE/../bp/train_bp.py" --lr 6e-4 --muon_lr 0.02 --wd 0.1 --clip 1.0 --warmup 100 \
  $ARGS --dp 1 --bs 192 --accum 24 --T 512 --steps 25431 --stop_at_step 2543 \
  --data_dir "$HERE/../data/fineweb_edu_qwen3_2p6B" --eval_every 250 --eval_batches 8 --eval_bs 8 \
  --seed 123 --log "$HERE/train_$TAG.txt" --save "$HERE/ckpt_$TAG.pkl" < /dev/null
