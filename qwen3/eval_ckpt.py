"""Validation loss and perplexity of saved Qwen3-0.6B checkpoints, on the validation set of the runs (8 batches of
8 x 512 tokens of the validation stream, seed 0).

    python eval_ckpt.py [--attn_fp32] <ckpt.pkl> [...]

Attention in bf16 by default, as in the validation of the TanPC run; the validation of the ΔPC run and of the
backpropagation twin uses fp32 attention (--attn_fp32).
"""
import argparse, math, os, pickle, sys
import jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen_model as QM, qwen_data as QD, qwen_kernels as QK

ap = argparse.ArgumentParser()
ap.add_argument("ckpts", nargs="+")
ap.add_argument("--attn_fp32", action="store_true")
ap.add_argument("--data_dir", default=QD.DEFAULT_DATA_DIR)
args = ap.parse_args()

T = 512
cfg = QM.config()
valid = QD.eval_batches(QD.load_stream("val", args.data_dir), 8, T, 8, seed=0)
rope = QM.precompute_rope(T, cfg.head_dim, cfg.rope_theta)
inv_sd = jnp.float32(1.0 / math.sqrt(cfg.head_dim))
attn = lambda q, k, v: QK.attn_core_gqa(q * inv_sd, k, v, causal=True, use_bf16=not args.attn_fp32)
chunk = jax.jit(lambda p, x, y: QM.ce_loss(p, x, y, cfg, rope=rope, attn_fn=attn).astype(jnp.float32))
for f in args.ckpts:
    ck = pickle.load(open(f, "rb"))
    p = jax.tree_util.tree_map(jnp.asarray, ck["params"])
    val = float(jnp.mean(jnp.stack([chunk(p, jnp.asarray(a), jnp.asarray(b)) for a, b in valid])))
    print(f"{os.path.basename(f)}  step {int(ck.get('step', -1))}  val_loss {val:.4f}  ppl {math.exp(val):.2f}", flush=True)
