"""FineWeb-Edu token streams for Qwen3-0.6B (uint32, since the vocabulary has 151,936 tokens).

The streams are written by prepare_data.sh: <data_dir>/val.bin (the first 100M tokens) and train.bin.
"""
import os
import numpy as np

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fineweb_edu_qwen3_2p6B")


def load_stream(split, data_dir=DEFAULT_DATA_DIR):
    """Memory-map <data_dir>/<split>.bin as a flat uint32 array of token ids."""
    path = os.path.join(os.path.expanduser(data_dir), f"{split}.bin")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run qwen3/prepare_data.sh first.")
    return np.memmap(path, dtype=np.uint32, mode="r")


def _gather(stream, offsets, T):
    """Return (tokens, targets), each (len(offsets), T) int32, reading T+1 tokens at each offset."""
    win = np.stack([np.asarray(stream[int(o):int(o) + T + 1]) for o in offsets]).astype(np.int32)
    return win[:, :T], win[:, 1:]


def sample_batch(stream, rng, bs, T):
    """`bs` sequences of length `T` at uniformly random offsets."""
    offsets = rng.integers(0, len(stream) - T - 1, size=bs)
    return _gather(stream, np.sort(offsets), T)


def eval_batches(stream, bs, T, n_batches, seed=0):
    """Fixed validation batches: the same for every run."""
    rng = np.random.default_rng(seed)
    offsets = np.sort(rng.integers(0, len(stream) - T - 1, size=bs * n_batches))
    return [_gather(stream, offsets[i * bs:(i + 1) * bs], T) for i in range(n_batches)]
