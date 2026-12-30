"""TinyStories data of the reference transformer.

Downloads the first `train_mb` MB of the training split of TinyStories (GPT-4 version) and its validation split, trains
a byte-level BPE on the first 100 MB of the training text, and writes the flat uint16 token streams read by data.py.
The tokeniser is not retrained when pcep/data/tinystories/bpe.json, which ships with the repository, is present.

    python prepare_data.py --train_mb 200 --vocab_size 8192
"""

import argparse
import os

import numpy as np

HF_BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
TRAIN_FILE = "TinyStoriesV2-GPT4-train.txt"
VALID_FILE = "TinyStoriesV2-GPT4-valid.txt"
EOS = "<|endoftext|>"

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tinystories")


def _download(url, path, max_bytes=None):
    """Fetch `url` into `path`, optionally only the first `max_bytes` bytes."""
    import urllib.request

    if os.path.exists(path):
        print(f"[data] already have {path} ({os.path.getsize(path)/1e6:.1f} MB)")
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request(url)
    if max_bytes is not None:
        req.add_header("Range", f"bytes=0-{max_bytes - 1}")
    print(f"[data] downloading {url}" + (f" (first {max_bytes/1e6:.0f} MB)" if max_bytes else ""))
    tmp = path + ".part"
    got = 0
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            print(f"\r[data]   {got/1e6:8.1f} MB", end="", flush=True)
    print()
    if max_bytes is not None:
        # a byte-range cut can land inside a story: drop the incomplete last story
        with open(tmp, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        cut = text.rfind(EOS)
        if cut > 0:
            text = text[: cut + len(EOS)] + "\n"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
    os.rename(tmp, path)
    return path


def tokenizer_path(data_dir=DATA_DIR):
    return os.path.join(data_dir, "bpe.json")


def train_tokenizer(train_txt, vocab_size, out_path, sample_mb=100):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if os.path.exists(out_path):
        print(f"[data] reusing tokenizer {out_path}")
        return out_path
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    def corpus():
        budget = int(sample_mb * 1e6)
        buf = []
        with open(train_txt, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                budget -= len(line)
                buf.append(line)
                if len(buf) >= 10000:
                    yield "".join(buf)
                    buf = []
                if budget <= 0:
                    break
        if buf:
            yield "".join(buf)

    print(f"[data] training BPE (vocab={vocab_size}) ...")
    tok.train_from_iterator(corpus(), trainer=trainer)
    tok.save(out_path)
    print(f"[data] wrote {out_path} (vocab={tok.get_vocab_size()})")
    return out_path


def encode_file(tok, txt_path, bin_path, chunk_stories=20000):
    """Encode a TinyStories .txt into a flat uint16 array of token ids."""
    from tokenizers import Tokenizer

    if os.path.exists(bin_path):
        n = os.path.getsize(bin_path) // 2
        print(f"[data] reusing {bin_path} ({n/1e6:.2f}M tokens)")
        return bin_path
    if isinstance(tok, str):
        tok = Tokenizer.from_file(tok)
    eos_id = tok.token_to_id(EOS)
    assert eos_id is not None and tok.get_vocab_size() <= 65536

    total = 0
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f, open(bin_path + ".part", "wb") as out:
        stories, cur = [], []
        def flush():
            nonlocal total, stories
            if not stories:
                return
            for enc in tok.encode_batch(stories):
                ids = np.array(enc.ids + [eos_id], dtype=np.uint16)
                out.write(ids.tobytes())
                total += len(ids)
            stories = []
            print(f"\r[data]   {total/1e6:7.2f}M tokens", end="", flush=True)

        for line in f:
            if line.strip() == EOS:
                stories.append("".join(cur).strip())
                cur = []
                if len(stories) >= chunk_stories:
                    flush()
            else:
                cur.append(line)
        if "".join(cur).strip():
            stories.append("".join(cur).strip())
        flush()
    print()
    os.rename(bin_path + ".part", bin_path)
    print(f"[data] wrote {bin_path} ({total/1e6:.2f}M tokens)")
    return bin_path


def prepare(train_mb=200, vocab_size=8192, data_dir=DATA_DIR):
    train_txt = _download(f"{HF_BASE}/{TRAIN_FILE}", os.path.join(data_dir, "train.txt"),
                          max_bytes=None if train_mb <= 0 else int(train_mb * 1e6))
    valid_txt = _download(f"{HF_BASE}/{VALID_FILE}", os.path.join(data_dir, "valid.txt"))
    tok = train_tokenizer(train_txt, vocab_size, tokenizer_path(data_dir))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok)
    encode_file(tok, train_txt, os.path.join(data_dir, "train.bin"))
    encode_file(tok, valid_txt, os.path.join(data_dir, "valid.bin"))
    return data_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train_mb", type=float, default=200,
                   help="MB of the 2.2GB train split to download (<=0 for all)")
    p.add_argument("--vocab_size", type=int, default=8192)
    p.add_argument("--data_dir", type=str, default=DATA_DIR)
    a = p.parse_args()
    prepare(a.train_mb, a.vocab_size, a.data_dir)
