# Settings of the backpropagation twin of the ViT-Ti/16 ImageNet-1k runs (Appendix G). Sourced by run.sh.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-python}
# packed copy of ImageNet (see ../dpc/pack_imagenet.py)
DATA_DIR=${IMAGENET_BLOB:?set IMAGENET_BLOB to the packed ImageNet-1k (python ../dpc/pack_imagenet.py)}

# GPUs and global batch: as for ΔPC and TanPC (516 on the 6 GPUs of the paper run)
[ -z "$NGPU" ] && [ -f "$HERE/NGPU" ] && NGPU=$(tr -d ' \n\r' < "$HERE/NGPU")
NGPU=${NGPU:-6}
NG=$NGPU; [ "$NG" = 0 ] && NG=1
BS=${BS:-$(( ((512 + NG - 1) / NG) * NG ))}
[ $((BS % NG)) = 0 ] || { echo "global batch $BS not divisible by $NG devices"; exit 2; }
ACCUM=${ACCUM:-1}
[ $(( (BS / NG) % ACCUM )) = 0 ] || { echo "per-GPU batch $((BS / NG)) not divisible by ACCUM=$ACCUM"; exit 2; }

TAG=${TAG:-in1k_vit_bp}
SEED=${SEED:-0}
EPOCHS=${EPOCHS:-100}
WORKERS=${WORKERS:-48}
PREFETCH=${PREFETCH:-2}
JOBID_FILE=$HERE/JOBID

RECIPE="--muon_lr 0.02 --spec_cap 8.0 --lr 0 --wd 0.05 --b2 0.999 --clip 1.0 --warmup_epochs 5.0 --end_frac 0.02 \
 --smoothing 0.1 --mixup 0.8 --cutmix 1.0 --randaug_n 2 --randaug_m 9"
