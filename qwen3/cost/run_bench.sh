#!/bin/bash
# Time one training step of backpropagation, TanPC and ΔPC on the checkpoints of the ΔPC run (Appendix F, Table 4),
# then collect the timings (summarize_bench.py). Writes out/raw/*.json and out/results_6gpu.json.
# Set JOBID to run inside a Slurm allocation.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-python}
NGPU=${NGPU:-6}
BS=${BS:-192}
ACCUM=${ACCUM:-4}
T=${T:-512}
WARMUP=${WARMUP:-3}
STEPS=${STEPS:-10}

OUT="$HERE/out"
rm -rf "$OUT/raw"
mkdir -p "$OUT/raw"
LOG="$OUT/bench.log"
echo "NGPU=$NGPU BS=$BS ACCUM=$ACCUM T=$T" | tee "$LOG"

S=""
[ -n "$JOBID" ] && S="srun --jobid=$JOBID --overlap --mem=0 --cpus-per-task=$((NGPU * 8)) --gres=gpu:$NGPU -N1 -n1 --cpu-bind=none"

for METHOD in bp tanpc dpc; do
  echo "--- $METHOD ---" | tee -a "$LOG"
  $S env XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 NCCL_NVLS_ENABLE=0 OMP_NUM_THREADS=1 \
    $PY "$HERE/bench_step_time.py" --method "$METHOD" --ckpts "init,0p5B,1p0B" \
    --dp "$NGPU" --bs "$BS" --accum "$ACCUM" --T "$T" --warmup "$WARMUP" --steps "$STEPS" \
    --out_dir "$OUT/raw" 2>&1 | tee -a "$LOG"
done

$PY "$HERE/summarize_bench.py" | tee -a "$LOG"
