# Batch and schedule shared by the Qwen3-0.6B runs; sourced by */config.sh after NGPU is set.
# The global batch of BS=192 sequences of T=512 tokens is split over NGPU devices (1, 2, 3, 4, 6 or 8) and
# ACCUM accumulated micro-batches of at most 8 sequences per device.
T=512
BS=192
LR_TOKENS=2500000000                                  # length of the cosine learning-rate schedule
MAX_TOKENS=${MAX_TOKENS:-1000000000}                  # tokens actually trained
[ $((BS % NGPU)) = 0 ] || { echo "global batch $BS not divisible by $NGPU devices"; exit 2; }
PER=$((BS / NGPU)); ACCUM=1
while [ $((PER % ACCUM)) != 0 ] || [ $((PER / ACCUM)) -gt 8 ]; do ACCUM=$((ACCUM + 1)); done
STEPS=$(( LR_TOKENS / (BS * T) ))                                         # 25,431
STOP_AT_STEP=$(( (MAX_TOKENS + (BS * T) / 2) / (BS * T) ))               # 10,173
