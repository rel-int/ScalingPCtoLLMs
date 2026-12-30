"""ViT-Ti/16 at 112x112 pixels, its backpropagation gradient, and the Muon optimiser.

Shared by ΔPC, TanPC (../tanpc) and the backpropagation twin (../bp). Each block has three vertices:
the stream after attention (a), the MLP hidden layer (h) and the stream after the MLP (f).
"""
from dataclasses import dataclass
import math
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np


@dataclass(frozen=True)
class ViTConfig:
    img: int = 112
    patch: int = 16
    n_block: int = 12
    d_model: int = 192
    n_head: int = 3
    d_ffn: int = 768
    n_class: int = 1000
    qk_t0: float = 8.0
    branch_scale: float = 1.0 / math.sqrt(12)
    norm_eps: float = 1e-5
    head_ln_eps: float = 1e-6
    qkn_eps: float = 1e-6

    @property
    def grid(self) -> int:
        assert self.img % self.patch == 0
        return self.img // self.patch

    @property
    def T(self) -> int:
        return self.grid * self.grid

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_head == 0
        return self.d_model // self.n_head


VIT_TI_112 = ViTConfig()


def sincos2d(grid: int, D: int, temperature: float = 10000.0) -> jnp.ndarray:
    """Fixed 2-D sine-cosine positions, (grid^2, D), unit RMS per token."""
    assert D % 4 == 0
    y, x = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    omega = 1.0 / temperature ** (np.arange(D // 4) / (D // 4 - 1))
    y = y.reshape(-1)[:, None] * omega[None]
    x = x.reshape(-1)[:, None] * omega[None]
    pos = np.concatenate([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=1).astype(np.float32) * np.sqrt(2.0)
    return jnp.asarray(pos)


def patchify(x: jnp.ndarray, p: int) -> jnp.ndarray:
    """(B, C, H, W) -> (B, (H/p)*(W/p), C*p*p), row-major over the patch grid."""
    B, C, H, W = x.shape
    return x.reshape(B, C, H // p, p, W // p, p).transpose(0, 2, 4, 1, 3, 5).reshape(B, (H // p) * (W // p), C * p * p)


def ln_nonaffine(x: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    """Per-token LayerNorm without parameters, computed in fp32."""
    x32 = x.astype(jnp.float32)
    mu = jnp.mean(x32, axis=-1, keepdims=True)
    xc = x32 - mu
    var = jnp.mean(xc * xc, axis=-1, keepdims=True)
    return (xc * lax.rsqrt(var + jnp.float32(eps))).astype(x.dtype)


def ln_affine(x: jnp.ndarray, g: jnp.ndarray, b: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    """Affine LayerNorm of the classifier head."""
    x32 = x.astype(jnp.float32)
    mu = jnp.mean(x32, axis=-1, keepdims=True)
    xc = x32 - mu
    var = jnp.mean(xc * xc, axis=-1, keepdims=True)
    y = xc * lax.rsqrt(var + jnp.float32(eps)) * g.astype(jnp.float32) + b.astype(jnp.float32)
    return y.astype(x.dtype)


def embed_from_wb(patch_W: jnp.ndarray, patch_b: jnp.ndarray, x: jnp.ndarray,
                  pos: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    """Patch embedding of images (B, 3, H, W) into tokens (B, T, D), normalised to unit RMS."""
    e = patchify(x.astype(patch_W.dtype), cfg.patch) @ patch_W + patch_b + pos.astype(patch_W.dtype)
    return ln_nonaffine(e, cfg.norm_eps)


def embed(theta: dict, x: jnp.ndarray, pos: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    return embed_from_wb(theta["patch_W"], theta["patch_b"], x, pos, cfg)


def _heads(t: jnp.ndarray, H: int) -> jnp.ndarray:
    B, T, D = t.shape
    return t.reshape(B, T, H, D // H).transpose(0, 2, 1, 3)


def _unheads(t: jnp.ndarray) -> jnp.ndarray:
    B, H, T, Dh = t.shape
    return t.transpose(0, 2, 1, 3).reshape(B, T, H * Dh)


def attn_block(th: dict, v: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    """Pre-LN bidirectional attention with normalised queries and keys and a learned temperature per head."""
    u = ln_nonaffine(v, cfg.norm_eps)
    H = cfg.n_head
    Q = _heads(u @ th["Wq"], H)
    K = _heads(u @ th["Wk"], H)
    V = _heads(u @ th["Wv"], H)
    Q = Q * lax.rsqrt(jnp.sum(Q * Q, axis=-1, keepdims=True) + jnp.float32(cfg.qkn_eps))
    K = K * lax.rsqrt(jnp.sum(K * K, axis=-1, keepdims=True) + jnp.float32(cfg.qkn_eps))
    logits = jnp.einsum("bhqd,bhkd->bhqk", Q, K) * th["qk_t"].astype(Q.dtype)
    phi = jax.nn.softmax(logits.astype(jnp.float32), axis=-1).astype(V.dtype)
    out = _unheads(jnp.einsum("bhqk,bhkd->bhqd", phi, V))
    return out @ th["Wo"]


def pred_a(th: dict, v: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    return v + jnp.asarray(cfg.branch_scale, v.dtype) * attn_block(th, v, cfg)


def pred_h(th: dict, a: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    u = ln_nonaffine(a, cfg.norm_eps)
    return jax.nn.gelu(u @ th["W1"] + th["b1"], approximate=False)


def pred_f(th: dict, a: jnp.ndarray, h: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    return a + jnp.asarray(cfg.branch_scale, a.dtype) * (h @ th["W2"] + th["b2"])


def free_phase(theta: dict, x: jnp.ndarray, pos: jnp.ndarray, cfg: ViTConfig):
    """Feedforward pass. Returns the vertices (z_a, z_f), each (L, B, T, D), and the embedding x_inj (B, T, D)."""
    x_inj = embed(theta, x, pos, cfg).astype(jnp.float32)
    z_a_list, z_f_list = [], []
    prev = x_inj
    for l in range(cfg.n_block):
        th = theta[f"b{l}"]
        a = pred_a(th, prev, cfg)
        h = pred_h(th, a, cfg)
        f = pred_f(th, a, h, cfg)
        z_a_list.append(a)
        z_f_list.append(f)
        prev = f
    return (jnp.stack(z_a_list, axis=0), jnp.stack(z_f_list, axis=0)), x_inj


def forward_last(theta: dict, x: jnp.ndarray, pos: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    """Forward pass returning only the output of the last block."""
    prev = embed(theta, x, pos, cfg)
    for l in range(cfg.n_block):
        th = theta[f"b{l}"]
        a = pred_a(th, prev, cfg)
        h = pred_h(th, a, cfg)
        prev = pred_f(th, a, h, cfg)
    return prev


def head(psi: dict, f_last: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    """Classifier on the mean of the tokens: affine LayerNorm, then a linear layer."""
    gap = jnp.mean(f_last.astype(jnp.float32), axis=1)
    h = ln_affine(gap, psi["ln_g"], psi["ln_b"], eps=cfg.head_ln_eps)
    return h @ psi["Wd"].astype(jnp.float32) + psi["bd"].astype(jnp.float32)


def nll_per_sample(psi: dict, f_last: jnp.ndarray, y: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    """Per-sample cross-entropy (B,) in fp32, for hard (B,) or soft (B, n_class) targets."""
    logp = jax.nn.log_softmax(head(psi, f_last, cfg).astype(jnp.float32), axis=-1)
    if y.ndim == 1:
        return -jnp.take_along_axis(logp, y[:, None], axis=-1)[:, 0]
    return -jnp.sum(y.astype(jnp.float32) * logp, axis=-1)


def ce_loss_at_z(psi: dict, f_last: jnp.ndarray, y: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    """Batch-mean cross-entropy at the output f_last of the last block."""
    return jnp.mean(nll_per_sample(psi, f_last, y, cfg))


def cost_sum_at_z(psi: dict, f_last: jnp.ndarray, y: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    """Batch-sum cross-entropy at f_last; the nudge uses the sum so that every sample relaxes independently."""
    return jnp.sum(nll_per_sample(psi, f_last, y, cfg))


def head_grad_z(psi: dict, f_last: jnp.ndarray, y: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    """Gradient of the summed cost with respect to f_last (B, T, D), in fp32."""
    return jax.grad(lambda z: cost_sum_at_z(psi, z, y, cfg))(f_last.astype(jnp.float32))


def head_grad_psi(psi: dict, f_last: jnp.ndarray, y: jnp.ndarray, cfg: ViTConfig,
                  keep=None) -> dict:
    """Gradient of the batch-mean loss with respect to the head psi at f_last; samples with keep=False count as zero."""
    if keep is None:
        return jax.grad(lambda ps: ce_loss_at_z(ps, f_last, y, cfg))(psi)
    w = keep.astype(jnp.float32)
    z_safe = jnp.where(keep[:, None, None], f_last.astype(jnp.float32), 0.0)
    B = f_last.shape[0]
    def masked_loss(ps):
        return jnp.sum(nll_per_sample(ps, z_safe, y, cfg) * w) / jnp.float32(B)
    return jax.grad(masked_loss)(psi)


def logits(params: dict, x: jnp.ndarray, pos: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    return head(params["psi"], forward_last(params["theta"], x, pos, cfg), cfg)


def ce_loss(params: dict, x: jnp.ndarray, y: jnp.ndarray, pos: jnp.ndarray, cfg: ViTConfig) -> jnp.ndarray:
    return ce_loss_at_z(params["psi"], forward_last(params["theta"], x, pos, cfg), y, cfg)


def bp_loss_and_grad(params: dict, x: jnp.ndarray, y: jnp.ndarray, pos: jnp.ndarray, cfg: ViTConfig):
    """Loss and backpropagation gradient with respect to params = {'theta': ..., 'psi': ...}."""
    return jax.value_and_grad(lambda p: ce_loss(p, x, y, pos, cfg))(params)


def bp_grad(params: dict, x: jnp.ndarray, y: jnp.ndarray, pos: jnp.ndarray, cfg: ViTConfig) -> dict:
    return jax.grad(lambda p: ce_loss(p, x, y, pos, cfg))(params)


def init_params(key: jax.Array, cfg: ViTConfig = VIT_TI_112, std: float = 0.02,
                dtype=jnp.float32) -> dict:
    """Parameter initialisation shared by ΔPC, TanPC and the backpropagation twin."""
    n, D, F, V = cfg.n_block, cfg.d_model, cfg.d_ffn, cfg.n_class
    _k_emb, _k_pos, k_head, *kb = jax.random.split(key, 3 + n)
    nrm = lambda k, shape, s=std: (jax.random.normal(k, shape) * s).astype(dtype)
    fan_in = 3 * cfg.patch * cfg.patch
    theta = {
        "patch_W": (jax.random.normal(jax.random.fold_in(key, 7), (fan_in, D)) / np.sqrt(fan_in)).astype(dtype),
        "patch_b": jnp.zeros((D,), dtype),
    }
    s_res = std / math.sqrt(2 * n)
    for l in range(n):
        ks = jax.random.split(kb[l], 6)
        blk = {
            "Wq": nrm(ks[0], (D, D)),
            "Wk": nrm(ks[1], (D, D)),
            "Wv": nrm(ks[2], (D, D)),
            "Wo": nrm(ks[3], (D, D), s_res),
            "W1": nrm(ks[4], (D, F)),
            "b1": jnp.zeros((F,), dtype),
            "W2": nrm(ks[5], (F, D), s_res),
            "b2": jnp.zeros((D,), dtype),
            "qk_t": jnp.full((cfg.n_head, 1, 1), cfg.qk_t0, dtype),
        }
        theta[f"b{l}"] = blk
    psi = {
        "ln_g": jnp.ones((D,), dtype),
        "ln_b": jnp.zeros((D,), dtype),
        "Wd": nrm(k_head, (D, V)),
        "bd": jnp.zeros((V,), dtype),
    }
    return {"theta": theta, "psi": psi}


def stack_blocks(theta: dict, n_block: int) -> dict:
    """Stack the per-block parameters b0..b{L-1} along a leading layer axis."""
    keys = list(theta["b0"].keys())
    return {k: jnp.stack([theta[f"b{l}"][k] for l in range(n_block)], axis=0) for k in keys}


def unstack_blocks(g_blks: dict, g_patch_W: jnp.ndarray, g_patch_b: jnp.ndarray, n_block: int) -> dict:
    theta = {"patch_W": g_patch_W, "patch_b": g_patch_b}
    for l in range(n_block):
        theta[f"b{l}"] = {k: v[l] for k, v in g_blks.items()}
    return theta


def n_params(params: dict) -> int:
    return sum(int(np.prod(a.shape)) for a in jax.tree_util.tree_leaves(params))


def cosine(ga, gb) -> jnp.ndarray:
    a = jnp.concatenate([x.astype(jnp.float32).ravel() for x in jax.tree_util.tree_leaves(ga)])
    b = jnp.concatenate([x.astype(jnp.float32).ravel() for x in jax.tree_util.tree_leaves(gb)])
    return jnp.dot(a, b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b) + 1e-30)


def heavy_ball(lmin, lmax):
    """Step size alpha and momentum mu of heavy ball, optimal for eigenvalues in [lmin, lmax]."""
    s1 = jnp.sqrt(jnp.maximum(lmax, jnp.float32(1e-12)))
    s2 = jnp.sqrt(jnp.maximum(lmin, jnp.float32(1e-12)))
    return jnp.float32(4.0) / (s1 + s2) ** 2, ((s1 - s2) / (s1 + s2)) ** 2


def _ns_orth(G: jnp.ndarray, steps: int = 5) -> jnp.ndarray:
    """Quintic Newton-Schulz orthogonalisation of Muon."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (jnp.linalg.norm(G) + 1e-7)
    t = X.shape[0] > X.shape[1]
    X = X.T if t else X
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.T if t else X


def muon(lr, momentum: float = 0.95, ns_steps: int = 5):
    """Muon (Nesterov momentum, then orthogonalisation) on the block matrices; lr is a schedule."""
    import optax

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


def spectral_cap(c: float, iters: int = 2):
    """Rescales every matrix after the update so that its largest singular value is at most c
    (power iteration, warm-started from the previous step)."""
    import optax

    def init(params):
        return {"v": jax.tree_util.tree_map(lambda a: jnp.ones((a.shape[1],), jnp.float32) / jnp.sqrt(a.shape[1]), params)}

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
        is_pair = lambda t: isinstance(t, tuple) and len(t) == 2
        new_u = jax.tree_util.tree_map(lambda t: t[0], out, is_leaf=is_pair)
        new_v = jax.tree_util.tree_map(lambda t: t[1], out, is_leaf=is_pair)
        return new_u, {"v": new_v}

    return optax.GradientTransformation(init, update)


def muon_labels(params: dict):
    """'muon' for the block matrices W{q,k,v,o,1,2}; 'adamw' for the embedding, the head, the vectors and qk_t."""
    def lab(path, a):
        keys = [str(getattr(p, "key", p)) for p in path]
        is_blk_w = (a.ndim == 2 and len(keys) >= 3 and keys[0] == "theta"
                    and keys[1].startswith("b") and keys[2].startswith("W"))
        return "muon" if is_blk_w else "adamw"
    return jax.tree_util.tree_map_with_path(lab, params)


def wd_mask(params: dict):
    """Weight decay on 2-D weights only."""
    return jax.tree_util.tree_map(lambda a: a.ndim >= 2, params)


def wnorms(params: dict, n_block: int):
    """Products of spectral norms ||Wv|| ||Wo|| and ||W1|| ||W2|| of every block (logged after each epoch)."""
    th = params["theta"]
    sn = lambda W: jnp.linalg.norm(W.astype(jnp.float32), ord=2)
    bl = [f"b{l}" for l in range(n_block)]
    wa = jnp.stack([sn(th[k]["Wv"]) * sn(th[k]["Wo"]) for k in bl])
    wm = jnp.stack([sn(th[k]["W1"]) * sn(th[k]["W2"]) for k in bl])
    return wa, wm
