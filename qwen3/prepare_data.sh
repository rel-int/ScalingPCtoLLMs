#!/bin/bash
# Tokenise 2.6B FineWeb-Edu tokens (100M validation + 2.5B training) with the Qwen3 tokenizer into
# uint32 token streams (10.4 GB) in data/fineweb_edu_qwen3_2p6B. Set JOBID to run inside a Slurm allocation.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-python}
DATA=${DATA:-$HERE/data/fineweb_edu_qwen3_2p6B}
WORKERS=${WORKERS:-1}                 # one process; the fast tokenizer parallelises over THREADS threads
DOCS_BATCH=${DOCS_BATCH:-256}
THREADS=${THREADS:-32}
S=""
[ -n "$JOBID" ] && S="srun --jobid=$JOBID --overlap --mem=0 --cpus-per-task=$THREADS -N1 -n1 --cpu-bind=none"
exec $S env TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS="$THREADS" \
  $PY "$HERE/prepare_data_qwen.py" --max_tokens 2600000000 --val_tokens 100000000 \
  --workers "$WORKERS" --docs_per_batch "$DOCS_BATCH" --out "$DATA" < /dev/null
