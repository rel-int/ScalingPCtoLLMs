# Settings of the ViT-Ti/16 ImageNet-1k TanPC run of the paper (Appendix G). Sourced by run.sh.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-python}
# ImageNet folder (train/, val/), or its packed copy if IMAGENET_BLOB is set (see ../dpc/pack_imagenet.py)
DATA_DIR=${IMAGENET_BLOB:-${IMAGENET_ROOT:?set IMAGENET_ROOT to the ImageNet-1k folder (train/ and val/)}}

# GPUs: NGPU, or the content of the file NGPU (read again at every relaunch), default 6.
# The global batch is the smallest multiple of NGPU that is at least 512: 516 on the 6 GPUs of the paper run,
# 512 on 1, 2, 4 or 8 GPUs (the AdamW learning rate scales as 5e-4 * BS / 512).
[ -z "$NGPU" ] && [ -f "$HERE/NGPU" ] && NGPU=$(tr -d ' \n\r' < "$HERE/NGPU")
NGPU=${NGPU:-6}
NG=$NGPU; [ "$NG" = 0 ] && NG=1
BS=${BS:-$(( ((512 + NG - 1) / NG) * NG ))}
[ $((BS % NG)) = 0 ] || { echo "global batch $BS not divisible by $NG devices"; exit 2; }
ACCUM=${ACCUM:-1}
[ $(( (BS / NG) % ACCUM )) = 0 ] || { echo "per-GPU batch $((BS / NG)) not divisible by ACCUM=$ACCUM"; exit 2; }

TAG=${TAG:-in1k_vit_tanpc}
SEED=${SEED:-123}
EPOCHS=${EPOCHS:-100}
WORKERS=${WORKERS:-48}
PREFETCH=${PREFETCH:-4}
JOBID_FILE=$HERE/JOBID

RECIPE="--beta 0.05 --equil_iters 6 --equil_rho 0.60 --max_ladder 62.0 --local_cap 1 \
 --lmin 0.28 --lmax_mult 0.90 --ticks 300 --min_ticks 32 --stop_tol 1e-2 --stop_every 4 \
 --wavefront 1 --gate_tol 1.0 \
 --muon_lr 0.02 --spec_cap 8.0 --lr 0 --wd 0.05 --b2 0.999 --clip 1.0 --warmup_epochs 5.0 --end_frac 0.02 \
 --smoothing 0.1 --mixup 0.8 --cutmix 1.0 --randaug_n 2 --randaug_m 9"
