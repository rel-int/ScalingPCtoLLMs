"""Packs the ImageNet-1k JPEGs into one file per split, for fast reads (optional for ΔPC and TanPC, required by
the backpropagation twin). The JPEG bytes are copied unchanged, in the order of vit_data.list_split.

Writes to <out>: train.bin and train_meta.npz (offsets, lengths, labels, classes), and the same for val.
usage: python pack_imagenet.py --src $IMAGENET_ROOT --out $IMAGENET_BLOB
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import time
import numpy as np

from vit_data import list_split


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def pack_split(src_root: str, out_dir: str, split: str, threads: int = 24, chunk_size: int = 2048):
    t0 = time.time()
    bin_path = os.path.join(out_dir, f"{split}.bin")
    meta_path = os.path.join(out_dir, f"{split}_meta.npz")
    if os.path.exists(bin_path) and os.path.exists(meta_path):
        print(f"[{split}] {bin_path} exists, skipping", flush=True)
        return
    classes, samples = list_split(src_root, split)
    n = len(samples)

    tmp_bin = bin_path + ".tmp"
    offsets = np.empty(n, dtype=np.int64)
    lengths = np.empty(n, dtype=np.int32)
    labels = np.array([lbl for _, lbl in samples], dtype=np.int32)

    cur_off = 0
    last_log = t0
    with ThreadPoolExecutor(max_workers=threads) as ex, open(tmp_bin, "wb", buffering=16 * 1024 * 1024) as fout:
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            blobs = list(ex.map(_read_bytes, [samples[i][0] for i in range(start, end)]))
            for j, b in enumerate(blobs):
                offsets[start + j] = cur_off
                lengths[start + j] = len(b)
                fout.write(b)
                cur_off += len(b)
            now = time.time()
            if now - last_log >= 15.0 or end == n:
                print(f"[{split}] {end}/{n} images, {cur_off / 1e9:.2f} GB, {now - t0:.0f} s", flush=True)
                last_log = now

    os.replace(tmp_bin, bin_path)
    tmp_meta = meta_path + ".tmp.npz"
    np.savez(tmp_meta, offsets=offsets, lengths=lengths, labels=labels, classes=np.array(classes))
    os.replace(tmp_meta, meta_path)
    print(f"[{split}] done: {bin_path} ({cur_off / 1e9:.2f} GB, {n} images) in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.environ.get("IMAGENET_ROOT"), help="ImageNet folder with train/ and val/")
    ap.add_argument("--out", default=os.environ.get("IMAGENET_BLOB"), help="output folder")
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()
    if not args.src or not args.out:
        ap.error("set --src and --out (or IMAGENET_ROOT and IMAGENET_BLOB)")

    os.makedirs(args.out, exist_ok=True)
    for split in ("val", "train"):
        pack_split(args.src, args.out, split, threads=args.threads)


if __name__ == "__main__":
    main()
