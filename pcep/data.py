"""TinyStories token streams of the reference transformer.

Reads the uint16 token streams and the 8192-token byte-level BPE written by prepare_data.py:

    python prepare_data.py --train_mb 200 --vocab_size 8192

Training draws chunks at uniformly random offsets of the stream; evaluation reads a fixed set of offsets, the same
for every run.
"""
import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tinystories")


def load_stream(split, data_dir=DATA_DIR):
    """Memory-map <split>.bin as a flat uint16 array of token ids."""
    path = os.path.join(os.path.expanduser(data_dir), f"{split}.bin")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run `python pcep/prepare_data.py --train_mb 200` first.")
    return np.memmap(path, dtype=np.uint16, mode="r")


def load_tokenizer(data_dir=DATA_DIR):
    """The byte-level BPE written by prepare_data.py."""
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(os.path.expanduser(data_dir), "bpe.json"))


def vocab_size(data_dir=DATA_DIR):
    return load_tokenizer(data_dir).get_vocab_size()


def _gather(stream, offsets, T):
    """(tok, target), each (len(offsets), T) int32: target is tok shifted by one."""
    idx = offsets[:, None] + np.arange(T + 1)[None]
    win = np.asarray(stream[idx.min():idx.max() + 1])          # one memmap read
    win = win[idx - idx.min()].astype(np.int32)                # (B, T+1)
    return win[:, :T], win[:, 1:]


def sample_batch(stream, rng, bs, T):
    """A batch of `bs` chunks at uniformly random offsets (training)."""
    offsets = rng.integers(0, len(stream) - T - 1, size=bs)
    return _gather(stream, np.sort(offsets), T)


def eval_batches(stream, bs, T, n_batches, seed=0):
    """A fixed list of (tok, target) batches, given (bs, T, seed): the held-out set every run is scored on."""
    rng = np.random.default_rng(seed)
    offsets = np.sort(rng.integers(0, len(stream) - T - 1, size=bs * n_batches))
    return [_gather(stream, offsets[i * bs:(i + 1) * bs], T) for i in range(n_batches)]
