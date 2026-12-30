"""Qwen3-0.6B in JAX: the network, its cross-entropy loss and backpropagation gradient, and the optimiser.

Qwen3-0.6B (Appendix E, Table 2): 28 blocks of width 1024, grouped-query attention with 16 query and 8 key-value
heads of size 128, query-key RMSNorm, rotary embeddings (base 1e6), SwiGLU MLP of width 3072, RMSNorm (eps 1e-6),
vocabulary of 151,936 tokens, tied embeddings (596,049,920 parameters). Each block has three vertices: the stream
after attention (a), the MLP hidden (h) and the stream after the MLP (f).

Parameters:
  params = {"theta": {"tok_emb": (V, D),
                      "b0".."b27": {"ln1_g": (D,), "Wq": (D, Hq*Dh), "Wk": (D, Hkv*Dh), "Wv": (D, Hkv*Dh),
                                    "Wo": (Hq*Dh, D), "q_norm": (Dh,), "k_norm": (Dh,),
                                    "ln2_g": (D,), "W_gate": (D, F), "W_up": (D, F), "W_down": (F, D)}},
            "psi": {"ln_g": (D,)}}
"""
from dataclasses import dataclass
import math
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import optax


@dataclass(frozen=True)
class QwenConfig:
    n_layer: int = 28
    d_model: int = 1024
    n_head: int = 16
    n_kv_head: int = 8
    head_dim: int = 128
    d_ffn: int = 3072
    vocab_size: int = 151936
    rms_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    branch_scale: float = 1.0    # scale of the attention and MLP branches; the runs use 1/sqrt(n_layer)
    head_chunk: int = 4096       # tokens per chunk of the 152k-vocabulary output head

    @property
    def gqa_groups(self) -> int:
        assert self.n_head % self.n_kv_head == 0
        return self.n_head // self.n_kv_head

    @property
    def q_dim(self) -> int:
        return self.n_head * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_head * self.head_dim


QWEN3_06B = QwenConfig()


def config(branch_scale=0.0):
    """Qwen3-0.6B with the given branch scale (<= 0: 1/sqrt(n_layer), the scale of the runs)."""
    n_layer = QwenConfig.n_layer
    return QwenConfig(branch_scale=(1.0 / math.sqrt(n_layer)) if branch_scale <= 0 else float(branch_scale))


# ==============================================================================
# RMSNorm, rotary embeddings, embedding
# ==============================================================================

def rms_norm(x, eps=1e-6):
    """RMSNorm without gain, accumulated in fp32."""
    x32 = x.astype(jnp.float32)
    rstd = lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + jnp.float32(eps))
    return (x32 * rstd).astype(x.dtype)


def precompute_rope(T, head_dim=128, theta=1_000_000.0):
    """(cos, sin) of shape (1, T, 1, head_dim // 2) in fp32 (rotate-half convention of Qwen3)."""
    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    pos = jnp.arange(T, dtype=jnp.float32)
    freqs = jnp.outer(pos, inv_freq)               # (T, Dh/2)
    cos = jnp.cos(freqs)[None, :, None, :]         # (1, T, 1, Dh/2)
    sin = jnp.sin(freqs)[None, :, None, :]         # (1, T, 1, Dh/2)
    return cos, sin


def apply_rope(x, cos_half, sin_half):
    """Rotate-half RoPE: (x1*c - x2*s, x2*c + x1*s)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos_half.astype(x.dtype)
    s = sin_half.astype(x.dtype)
    return jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def apply_rope_adjoint(g, cos_half, sin_half):
    """Transpose of apply_rope (rotation by the opposite angle)."""
    half = g.shape[-1] // 2
    g1, g2 = g[..., :half], g[..., half:]
    c = cos_half.astype(g.dtype)
    s = sin_half.astype(g.dtype)
    return jnp.concatenate([g1 * c + g2 * s, g2 * c - g1 * s], axis=-1)


def embed(theta, x, cfg: QwenConfig):
    """Token embedding lookup."""
    return theta["tok_emb"][x]


# ==============================================================================
# Parameters
# ==============================================================================

def init_params(key, cfg: QwenConfig = QWEN3_06B, std=0.02, dtype=jnp.float32):
    """Normal(0, std) matrices and embeddings, unit gains."""
    L, D, Dh, F, V = cfg.n_layer, cfg.d_model, cfg.head_dim, cfg.d_ffn, cfg.vocab_size
    Dq, Dkv = cfg.q_dim, cfg.kv_dim

    k_emb, _, *kb = jax.random.split(key, 2 + L)
    nrm = lambda k, shape, s=std: (jax.random.normal(k, shape, dtype=jnp.float32) * s).astype(dtype)

    theta = {"tok_emb": nrm(k_emb, (V, D), std)}
    for l in range(L):
        ks = jax.random.split(kb[l], 7)
        theta[f"b{l}"] = {
            "ln1_g": jnp.ones((D,), dtype),
            "Wq": nrm(ks[0], (D, Dq), std),
            "Wk": nrm(ks[1], (D, Dkv), std),
            "Wv": nrm(ks[2], (D, Dkv), std),
            "Wo": nrm(ks[3], (Dq, D), std),
            "q_norm": jnp.ones((Dh,), dtype),
            "k_norm": jnp.ones((Dh,), dtype),
            "ln2_g": jnp.ones((D,), dtype),
            "W_gate": nrm(ks[4], (D, F), std),
            "W_up": nrm(ks[5], (D, F), std),
            "W_down": nrm(ks[6], (F, D), std),
        }
    return {"theta": theta, "psi": {"ln_g": jnp.ones((D,), dtype)}}


BLOCK_KEYS = ("ln1_g", "Wq", "Wk", "Wv", "Wo", "q_norm", "k_norm", "ln2_g", "W_gate", "W_up", "W_down")


def stack_blocks(theta, n_layer):
    """Stack theta['b0'..'b{L-1}'] into a dict of arrays with a leading layer axis."""
    return {k: jnp.stack([theta[f"b{l}"][k] for l in range(n_layer)], axis=0) for k in BLOCK_KEYS}


def unstack_blocks(g_blks, g_tok_emb, n_layer):
    """Inverse of stack_blocks."""
    out = {"tok_emb": g_tok_emb}
    for l in range(n_layer):
        out[f"b{l}"] = {k: g_blks[k][l] for k in BLOCK_KEYS}
    return out


# ==============================================================================
# Forward pass, loss and backpropagation gradient
# ==============================================================================

def _attn_dense(q, k, v, causal=True):
    """Dense GQA attention in fp32 (reference). q: (B, T, Hq, Dh), k, v: (B, T, Hkv, Dh)."""
    B, T, Hq, Dh = q.shape
    Hkv = k.shape[2]
    g = Hq // Hkv
    k_rep = jnp.repeat(k, g, axis=2) if g > 1 else k
    v_rep = jnp.repeat(v, g, axis=2) if g > 1 else v
    q32 = q.astype(jnp.float32) * jnp.float32(1.0 / math.sqrt(Dh))
    k32 = k_rep.astype(jnp.float32)
    v32 = v_rep.astype(jnp.float32)
    logits = jnp.einsum("bthd,bshd->bhts", q32, k32)
    if causal:
        mask = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))
        logits = jnp.where(mask[None, None, :, :], logits, jnp.float32(-1e9))
    probs = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("bhts,bshd->bthd", probs, v32)
    return out.astype(q.dtype)


def pred_a_blk(blk, v, cos, sin, cfg: QwenConfig, attn_fn=None):
    """Stream after attention: v + branch_scale * Attn(RMSNorm(v) * ln1_g)."""
    B, T, _ = v.shape
    u = rms_norm(v, cfg.rms_eps) * blk["ln1_g"]
    q0 = (u @ blk["Wq"]).reshape(B, T, cfg.n_head, cfg.head_dim)
    k0 = (u @ blk["Wk"]).reshape(B, T, cfg.n_kv_head, cfg.head_dim)
    v0 = (u @ blk["Wv"]).reshape(B, T, cfg.n_kv_head, cfg.head_dim)
    q1 = rms_norm(q0, cfg.rms_eps) * blk["q_norm"]
    k1 = rms_norm(k0, cfg.rms_eps) * blk["k_norm"]
    q2 = apply_rope(q1, cos, sin)
    k2 = apply_rope(k1, cos, sin)
    if attn_fn is None:
        o = _attn_dense(q2, k2, v0, causal=True)
    else:
        o = attn_fn(q2, k2, v0)
    o = o.reshape(B, T, cfg.q_dim)
    out = o @ blk["Wo"]
    return v + jnp.float32(cfg.branch_scale) * out if cfg.branch_scale != 1.0 else v + out


def pred_h_blk(blk, a, cfg: QwenConfig):
    """MLP hidden: SiLU(u2 @ W_gate) * (u2 @ W_up), u2 = RMSNorm(a) * ln2_g."""
    u2 = rms_norm(a, cfg.rms_eps) * blk["ln2_g"]
    gate = jax.nn.silu(u2 @ blk["W_gate"])
    up = u2 @ blk["W_up"]
    return gate * up


def pred_f_blk(blk, a, h, cfg: QwenConfig):
    """Stream after the MLP: a + branch_scale * (h @ W_down)."""
    out = h @ blk["W_down"]
    return a + jnp.float32(cfg.branch_scale) * out if cfg.branch_scale != 1.0 else a + out


def free_phase(theta, x, cfg: QwenConfig = QWEN3_06B, rope=None, attn_fn=None):
    """Forward pass (scanned over the blocks).
    Returns (za, zh, zf) of shapes (L, B, T, D), (L, B, T, F), (L, B, T, D), and the embedding (B, T, D).
    """
    T = x.shape[1]
    cos, sin = precompute_rope(T, cfg.head_dim, cfg.rope_theta) if rope is None else rope
    x_inj = embed(theta, x, cfg)
    th_st = stack_blocks(theta, cfg.n_layer)

    def body(prev, blk):
        a = pred_a_blk(blk, prev, cos, sin, cfg, attn_fn=attn_fn)
        h = pred_h_blk(blk, a, cfg)
        f = pred_f_blk(blk, a, h, cfg)
        return f, (a, h, f)

    _, (za, zh, zf) = lax.scan(body, x_inj, th_st)
    return (za, zh, zf), x_inj


def ce_loss_from_z(params, z_last, y, cfg: QwenConfig = QWEN3_06B):
    """Mean cross-entropy from the last stream z_last (B, T, D), over chunks of cfg.head_chunk tokens."""
    B, T, D = z_last.shape
    N = B * T
    h_all = (rms_norm(z_last, cfg.rms_eps) * params["psi"]["ln_g"]).reshape(N, D)
    y_all = y.reshape(N)
    Wd = params["theta"]["tok_emb"].T

    chunk = cfg.head_chunk
    if N <= chunk or (N % chunk) != 0:
        logits = (h_all @ Wd).astype(jnp.float32)
        lse = jax.scipy.special.logsumexp(logits, axis=-1)
        target_lg = logits[jnp.arange(N), y_all]
        return jnp.mean(lse - target_lg)

    n_chunks = N // chunk
    h_ch = h_all.reshape(n_chunks, chunk, D)
    y_ch = y_all.reshape(n_chunks, chunk)

    def body(acc, inp):
        hc, yc = inp
        lg = (hc @ Wd).astype(jnp.float32)
        lse = jax.scipy.special.logsumexp(lg, axis=-1)
        tlg = lg[jnp.arange(chunk), yc]
        return acc + jnp.sum(lse - tlg), None

    total, _ = lax.scan(body, jnp.float32(0.0), (h_ch, y_ch))
    return total / jnp.float32(N)


def ce_loss(params, x, y, cfg: QwenConfig = QWEN3_06B, rope=None, attn_fn=None):
    """Mean cross-entropy over the (B, T) tokens."""
    (_, _, zf), _ = free_phase(params["theta"], x, cfg, rope=rope, attn_fn=attn_fn)
    return ce_loss_from_z(params, zf[-1], y, cfg)


def bp_grad(params, x, y, cfg: QwenConfig = QWEN3_06B, rope=None, attn_fn=None):
    """Backpropagation gradient of ce_loss with respect to all parameters."""
    return jax.grad(lambda p: ce_loss(p, x, y, cfg, rope=rope, attn_fn=attn_fn))(params)


def head_grad_at_z(params, z_last, y, cfg: QwenConfig = QWEN3_06B):
    """Gradient of the cross-entropy at the last stream z_last with respect to the head parameters:
    (g_psi, g_tok_emb), the second through the tied output matrix."""
    def fn(psi, tok_emb):
        return ce_loss_from_z({"theta": {"tok_emb": tok_emb}, "psi": psi}, z_last, y, cfg)
    return jax.grad(fn, argnums=(0, 1))(params["psi"], params["theta"]["tok_emb"])


# ==============================================================================
# Optimiser: Muon on the block matrices, AdamW on the rest, spectral cap
# ==============================================================================

def _ns_orth(G, steps=5):
    """Newton-Schulz orthogonalisation (quintic) of a 2D matrix."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (jnp.linalg.norm(G) + 1e-7)
    t = X.shape[0] > X.shape[1]
    X = X.T if t else X
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.T if t else X


def muon(lr, momentum=0.95, ns_steps=5):
    """Muon (Nesterov momentum, orthogonalised update) for 2D block matrices; lr is a schedule."""
    def init(params):
        return {"buf": jax.tree_util.tree_map(jnp.zeros_like, params), "count": jnp.zeros((), jnp.int32)}
    def update(grads, state, params=None):
        buf = jax.tree_util.tree_map(lambda b, g: momentum * b + g, state["buf"], grads)
        g = jax.tree_util.tree_map(lambda b, gg: gg + momentum * b, buf, grads)
        step_lr = lr(state["count"])
        def upd(gg):
            o = _ns_orth(gg.astype(jnp.float32), ns_steps) * jnp.sqrt(jnp.maximum(1.0, gg.shape[0] / gg.shape[1]))
            return (-step_lr * o).astype(gg.dtype)
        return jax.tree_util.tree_map(upd, g), {"buf": buf, "count": state["count"] + 1}
    return optax.GradientTransformation(init, update)


def spectral_cap(c, iters=2):
    """Rescale every masked 2D matrix after the update so that its largest singular value is at most c
    (power iteration warm-started from the previous step)."""
    def init(params):
        return {"v": jax.tree_util.tree_map(
            lambda a: jnp.ones((a.shape[1],), jnp.float32) / jnp.sqrt(a.shape[1]), params
        )}
    def update(updates, state, params=None):
        def proj(u, p, v):
            W = (p + u).astype(jnp.float32)
            for _ in range(iters):
                w = W @ v
                v = W.T @ w
                v = v / (jnp.linalg.norm(v) + 1e-30)
            sig = jnp.linalg.norm(W @ v)
            f = jnp.minimum(1.0, c / (sig + 1e-30))
            return (u + (f - 1.0) * W.astype(u.dtype)), v
        out = jax.tree_util.tree_map(proj, updates, params, state["v"])
        new_u = jax.tree_util.tree_map(lambda t: t[0], out, is_leaf=lambda t: isinstance(t, tuple) and len(t) == 2)
        new_v = jax.tree_util.tree_map(lambda t: t[1], out, is_leaf=lambda t: isinstance(t, tuple) and len(t) == 2)
        return new_u, {"v": new_v}
    return optax.GradientTransformation(init, update)


def muon_labels(params):
    """'muon' for the 2D block matrices (Wq, Wk, Wv, Wo, W_gate, W_up, W_down), 'adamw' for the rest."""
    def lab(path, a):
        keys = [str(getattr(p, "key", p)) for p in path]
        is_blk_mat = (a.ndim == 2 and len(keys) >= 3 and keys[0] == "theta"
                      and keys[1].startswith("b") and keys[2].startswith("W"))
        return "muon" if is_blk_mat else "adamw"
    return jax.tree_util.tree_map_with_path(lab, params)


def wd_mask(params):
    """Weight decay on 2D matrices only."""
    return jax.tree_util.tree_map(lambda a: a.ndim >= 2, params)


def make_optimizer(lr, muon_lr, wd, clip, warmup, steps, spec_cap):
    """Gradient clipping, then Muon on the block matrices and AdamW on the embeddings and gains (warm-up, then
    cosine decay to a tenth at `steps`), then the spectral cap (none if spec_cap <= 0)."""
    wu = min(warmup, max(1, steps - 1))
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, wu, max(steps, wu + 1), end_value=lr / 10.0)
    adamw = optax.adamw(learning_rate=sched, b1=0.9, b2=0.95, weight_decay=wd, mask=wd_mask)
    msched = optax.warmup_cosine_decay_schedule(0.0, muon_lr, wu, max(steps, wu + 1), end_value=muon_lr / 10.0)
    opt = optax.chain(
        optax.clip_by_global_norm(clip),
        optax.multi_transform({"muon": muon(msched), "adamw": adamw}, muon_labels),
    )
    if spec_cap > 0:
        opt = optax.chain(opt, optax.masked(
            spectral_cap(spec_cap),
            lambda p: jax.tree_util.tree_map(lambda l: l == "muon", muon_labels(p))
        ))
    return opt


# ==============================================================================
# Relaxation and diagnostics
# ==============================================================================

def heavy_ball(lmin, lmax):
    """Heavy-ball step size and momentum (alpha, mu) for the band [lmin, lmax]."""
    s1, s2 = jnp.sqrt(lmax), jnp.sqrt(lmin)
    return 4.0 / (s1 + s2) ** 2, ((s1 - s2) / (s1 + s2)) ** 2


def cosine(a, b):
    """Cosine similarity between two pytrees (fp32)."""
    la = jax.tree_util.tree_leaves(a)
    lb = jax.tree_util.tree_leaves(b)
    dot = sum(jnp.sum(x.astype(jnp.float32) * y.astype(jnp.float32)) for x, y in zip(la, lb))
    na = jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32) ** 2) for x in la))
    nb = jnp.sqrt(sum(jnp.sum(y.astype(jnp.float32) ** 2) for y in lb))
    return dot / (na * nb + 1e-30)


def weight_norms(p, n_layer):
    """Gain products of the blocks (spectral norms |Wv||Wo| and |W_gate||W_down|), largest query-key norm
    gains and spectral norm of the embedding."""
    th = p["theta"]
    sn = lambda W: jnp.linalg.norm(W.astype(jnp.float32), ord=2)
    bl = [f"b{l}" for l in range(n_layer)]
    return dict(
        attn=jnp.stack([sn(th[k]["Wv"]) * sn(th[k]["Wo"]) for k in bl]),
        mlp=jnp.stack([sn(th[k]["W_gate"]) * sn(th[k]["W_down"]) for k in bl]),
        qnorm_max=jnp.max(jnp.stack([jnp.max(jnp.abs(th[k]["q_norm"])) for k in bl])),
        knorm_max=jnp.max(jnp.stack([jnp.max(jnp.abs(th[k]["k_norm"])) for k in bl])),
        emb=sn(th["tok_emb"]),
    )


def n_params(params):
    """Number of scalar parameters."""
    return sum(int(np.prod(a.shape)) for a in jax.tree_util.tree_leaves(params))
