#!/bin/bash
# The analog non-idealities grid (Figure 4c, Table 6): runs every line of cells.txt (the 273 runs of the paper, three
# per cell) that has no result yet. Lock-based, so any number of copies can share the list (e.g. two per GPU):
#   CUDA_VISIBLE_DEVICES=0 analog/run_grid.sh &  CUDA_VISIBLE_DEVICES=1 analog/run_grid.sh &
# then:  python analog/summarize.py   (Table 6)
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=results/analog
mkdir -p "$OUT/locks" "$OUT/out"
while IFS='|' read -r name args; do
  [ -z "$name" ] && continue
  grep -q "\"name\": \"$name\"" "$OUT/results.jsonl" 2>/dev/null && continue
  mkdir "$OUT/locks/$name" 2>/dev/null || continue
  echo "$(date +%H:%M:%S) start $name"
  $PY analog_paper.py --name "$name" $args --out "$OUT" > "$OUT/out/$name.out" 2>&1 < /dev/null
  echo "$(date +%H:%M:%S) exit $? $name"
  grep -q "\"name\": \"$name\"" "$OUT/results.jsonl" || rmdir "$OUT/locks/$name"
done < analog/cells.txt
