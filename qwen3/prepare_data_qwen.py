"""Tokenise FineWeb-Edu (sample-10BT) with the Qwen3 tokenizer into uint32 token streams.

Writes <out>/val.bin (the first --val_tokens tokens, 100M) and <out>/train.bin (the following tokens, up to
--max_tokens in total); each document is preceded by the end-of-text token. Run through prepare_data.sh.
"""
import argparse
import os
import time
import numpy as np

OUT_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fineweb_edu_qwen3_2p6B")
VAL_TOKENS = 100_000_000

_tok_inst = None
_eos_id = None


def _init_worker(tok_name):
    global _tok_inst, _eos_id
    from transformers import AutoTokenizer
    _tok_inst = AutoTokenizer.from_pretrained(tok_name, use_fast=True)
    _eos_id = _tok_inst.eos_token_id
    if _eos_id is None:
        _eos_id = 151643                                   # <|endoftext|> of the Qwen3 tokenizer


def _tokenize_batch(doc_batch):
    enc = _tok_inst(doc_batch, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    out = [np.asarray([_eos_id] + ids, dtype=np.uint32) for ids in enc if ids]
    return np.concatenate(out) if out else np.empty((0,), dtype=np.uint32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--max_tokens", type=float, default=2.6e9,
                    help="total tokens, validation included (2.6e9: 100M validation + 2.5B training, 10.4 GB)")
    ap.add_argument("--val_tokens", type=int, default=VAL_TOKENS)
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--docs_per_batch", type=int, default=256)
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out))
    os.makedirs(out_dir, exist_ok=True)
    est_gb = args.max_tokens * 4.0 / 1e9
    print(f"Preparing FineWeb-Edu with {args.tokenizer} -> {out_dir} (~{est_gb:.2f} GB uint32)", flush=True)

    from datasets import load_dataset
    from multiprocessing import Pool

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    def batches():
        buf = []
        for row in ds:
            buf.append(row["text"])
            if len(buf) == args.docs_per_batch:
                yield buf
                buf = []
        if buf:
            yield buf

    val_tmp = os.path.join(out_dir, "val.bin.tmp")
    train_tmp = os.path.join(out_dir, "train.bin.tmp")
    val_f = open(val_tmp, "wb")
    train_f = open(train_tmp, "wb")
    n_val = n_train = 0
    t0 = time.time()
    last = 0

    def _consume(arr):
        nonlocal n_val, n_train, last
        if len(arr) == 0:
            return False
        if n_val < args.val_tokens:
            k = min(len(arr), args.val_tokens - n_val)
            val_f.write(arr[:k].tobytes())
            n_val += k
            arr = arr[k:]
        if len(arr):
            rem = int(args.max_tokens) - (n_val + n_train)
            if rem <= 0:
                return True
            if len(arr) > rem:
                arr = arr[:rem]
            train_f.write(arr.tobytes())
            n_train += len(arr)
        tot = n_val + n_train
        if tot - last >= 50_000_000:
            last = tot
            rate = tot / max(1e-6, time.time() - t0) / 1e6
            print(f"{tot / 1e6:8.1f}M tok | {rate:.2f} M tok/s | val {n_val / 1e6:.1f}M train {n_train / 1e6:.1f}M", flush=True)
        return tot >= args.max_tokens

    if args.workers <= 1:
        _init_worker(args.tokenizer)
        for doc_batch in batches():
            if _consume(_tokenize_batch(doc_batch)):
                break
    else:
        with Pool(args.workers, initializer=_init_worker, initargs=(args.tokenizer,)) as pool:
            for arr in pool.imap(_tokenize_batch, batches(), chunksize=4):
                if _consume(arr):
                    break

    val_f.close()
    train_f.close()
    os.replace(val_tmp, os.path.join(out_dir, "val.bin"))
    os.replace(train_tmp, os.path.join(out_dir, "train.bin"))
    print(f"done: val {n_val:,} tok, train {n_train:,} tok, {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
