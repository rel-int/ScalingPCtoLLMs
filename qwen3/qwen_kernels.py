"""Pallas/Triton kernels for Qwen3-0.6B shared by backpropagation, TanPC and ΔPC.

  1. Attention with grouped-query heads: forward, JVP and backward, and attn_core_gqa, a differentiable attention
     used by the backpropagation gradient (qwen_model.bp_grad).
  2. Gradient of the cost at the last vertex through the 152k-vocabulary output head (row softmax kernel).
  3. QK-RMSNorm and RoPE forward + JVP and backward on the packed q/k/v projections (ΔPC).
  4. RMSNorm backward, operator norm of a matrix and packing of the block weights.
"""
import functools
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.interpreters import ad, mlir
try:
    from jax.extend.core import Primitive
except ImportError:
    from jax.core import Primitive

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
MASK_VAL = -1e9


# ==============================================================================
# 1. Attention (inputs (B, T, H, Dh), scale 1/sqrt(Dh) folded into q, softmax in base 2)
# ==============================================================================

def _bwd_dkdv_k(q_ref, k_ref, v_ref, do_ref, lse2_ref, delta_ref, dk_ref, dv_ref,
                *, causal, block_q, block_k, block_d, use_bf16):
    start_k = pl.program_id(0)
    dot_dt = jnp.bfloat16 if use_bf16 else q_ref.dtype
    dot = functools.partial(pl.dot, allow_tf32=True)
    k_log2_d = (k_ref[...] * LOG2E).astype(dot_dt)
    v_d = v_ref[...].astype(dot_dt)
    dv = jnp.zeros((block_k, block_d), jnp.float32)
    dk = jnp.zeros((block_k, block_d), jnp.float32)
    span_k = start_k * block_k + jnp.arange(block_k)
    q_len = q_ref.shape[0]

    def step(sq, carry, masked):
        dv, dk = carry
        qs = pl.dslice(sq * block_q, block_q)
        q_d = pl.load(q_ref, (qs, slice(None))).astype(dot_dt)
        do_d = pl.load(do_ref, (qs, slice(None))).astype(dot_dt)
        lse2 = pl.load(lse2_ref, (qs,))
        di = pl.load(delta_ref, (qs,))
        qk = dot(q_d, k_log2_d.T)
        if masked:
            mask = (sq * block_q + jnp.arange(block_q))[:, None] >= span_k[None, :]
            p = jnp.where(mask, jnp.exp2(qk - lse2[:, None]), 0.0)
        else:
            p = jnp.exp2(qk - lse2[:, None])
        dv = dv + dot(p.astype(dot_dt).T, do_d)
        dp = dot(do_d, v_d.T) - di[:, None]
        ds = p * dp
        dk = dk + dot(ds.astype(dot_dt).T, q_d)
        return dv, dk

    c = (dv, dk)
    total_q = pl.cdiv(q_len, block_q)
    if causal:
        lo = lax.div(start_k * block_k, block_q)
        hi_m = jnp.minimum(lax.div((start_k + 1) * block_k + block_q - 1, block_q), total_q)
        c = lax.fori_loop(lo, hi_m, lambda sq, cc: step(sq, cc, True), c)
        c = lax.fori_loop(hi_m, total_q, lambda sq, cc: step(sq, cc, False), c)
    else:
        c = lax.fori_loop(0, total_q, lambda sq, cc: step(sq, cc, False), c)
    dv, dk = c
    dv_ref[...] = dv.astype(dv_ref.dtype)
    dk_ref[...] = dk.astype(dk_ref.dtype)


def _bwd_dq_k(q_ref, k_ref, v_ref, do_ref, lse2_ref, delta_ref, dq_ref,
              *, causal, block_q, block_k, block_d, use_bf16):
    start_q = pl.program_id(0)
    dot_dt = jnp.bfloat16 if use_bf16 else q_ref.dtype
    dot = functools.partial(pl.dot, allow_tf32=True)
    q_log2_d = (q_ref[...] * LOG2E).astype(dot_dt)
    do_d = do_ref[...].astype(dot_dt)
    lse2 = lse2_ref[...]
    di = delta_ref[...]
    dq = jnp.zeros((block_q, block_d), jnp.float32)
    span_q = start_q * block_q + jnp.arange(block_q)

    def step(sk, dq, masked):
        ks = pl.dslice(sk * block_k, block_k)
        k_d = pl.load(k_ref, (ks, slice(None))).astype(dot_dt)
        v_d = pl.load(v_ref, (ks, slice(None))).astype(dot_dt)
        qk = dot(q_log2_d, k_d.T)
        if masked:
            mask = span_q[:, None] >= (sk * block_k + jnp.arange(block_k))[None, :]
            p = jnp.where(mask, jnp.exp2(qk - lse2[:, None]), 0.0)
        else:
            p = jnp.exp2(qk - lse2[:, None])
        dp = dot(do_d, v_d.T) - di[:, None]
        ds = p * dp
        return dq + dot(ds.astype(dot_dt), k_d)

    total_k = pl.cdiv(k_ref.shape[0], block_k)
    if causal:
        nf = lax.div(start_q * block_q, block_k)
        up = jnp.minimum(lax.div((start_q + 1) * block_q + block_k - 1, block_k), total_k)
        dq = lax.fori_loop(0, nf, lambda sk, cc: step(sk, cc, False), dq)
        dq = lax.fori_loop(nf, up, lambda sk, cc: step(sk, cc, True), dq)
    else:
        dq = lax.fori_loop(0, total_k, lambda sk, cc: step(sk, cc, False), dq)
    dq_ref[...] = dq.astype(dq_ref.dtype)


def attn_bwd_split_gqa(q, k, v, o, lse2, ct, causal=True, use_bf16=False):
    """Attention backward (dq, dk, dv) from (o, lse2) and the cotangent ct; dk and dv are computed per query head
    and summed over the group. use_bf16: bf16 inputs to the dots."""
    num_warps = 4
    B, T, Hq, D = q.shape
    Hkv = k.shape[2]
    assert Hq % Hkv == 0
    g = Hq // Hkv
    delta = jnp.sum(o.astype(jnp.float32) * ct.astype(jnp.float32), axis=-1).swapaxes(1, 2)
    if use_bf16:
        q = q.astype(jnp.bfloat16); k = k.astype(jnp.bfloat16)
        v = v.astype(jnp.bfloat16); ct = ct.astype(jnp.bfloat16)
    bq = min(64, T)
    bk = min(64, T) if (use_bf16 and D >= 128) else min(32 if D >= 128 else 64, T)
    num_stages = 2
    out_dt = jnp.float32
    qspec_full = pl.BlockSpec((None, T, None, D), lambda i, j, h: (j, 0, h, 0))
    qspec_blk = pl.BlockSpec((None, bq, None, D), lambda i, j, h: (j, i, h, 0))
    kspec_full_gqa = pl.BlockSpec((None, T, None, D), lambda i, j, h: (j, 0, h // g, 0))
    kspec_blk_gqa = pl.BlockSpec((None, bk, None, D), lambda i, j, h: (j, i, h // g, 0))
    dk_out_blk = pl.BlockSpec((None, bk, None, D), lambda i, j, h: (j, i, h, 0))
    lspec_full = pl.BlockSpec((None, None, T), lambda i, j, h: (j, h, 0))
    lspec_blk = pl.BlockSpec((None, None, bq), lambda i, j, h: (j, h, i))

    dk_full, dv_full = pl.pallas_call(
        functools.partial(_bwd_dkdv_k, causal=causal, block_q=bq, block_k=bk, block_d=D, use_bf16=use_bf16),
        grid=(pl.cdiv(T, bk), B, Hq),
        in_specs=[qspec_full, kspec_blk_gqa, kspec_blk_gqa, qspec_full, lspec_full, lspec_full],
        out_specs=[dk_out_blk, dk_out_blk],
        out_shape=[jax.ShapeDtypeStruct((B, T, Hq, D), out_dt),
                   jax.ShapeDtypeStruct((B, T, Hq, D), out_dt)],
        compiler_params=dict(triton=dict(num_warps=num_warps, num_stages=num_stages)),
        name="attn_bwd_dkdv_gqa",
    )(q, k, v, ct, lse2, delta)

    if g > 1:
        dk = dk_full.reshape(B, T, Hkv, g, D).sum(axis=3)
        dv = dv_full.reshape(B, T, Hkv, g, D).sum(axis=3)
    else:
        dk, dv = dk_full, dv_full

    dq = pl.pallas_call(
        functools.partial(_bwd_dq_k, causal=causal, block_q=bq, block_k=bk, block_d=D, use_bf16=use_bf16),
        grid=(pl.cdiv(T, bq), B, Hq),
        in_specs=[qspec_blk, kspec_full_gqa, kspec_full_gqa, qspec_blk, lspec_blk, lspec_blk],
        out_specs=qspec_blk,
        out_shape=jax.ShapeDtypeStruct(q.shape, out_dt),
        compiler_params=dict(triton=dict(num_warps=num_warps, num_stages=num_stages)),
        name="attn_bwd_dq_gqa",
    )(q, k, v, ct, lse2, delta)
    return dq, dk, dv


def _fwd_fast_k(q_ref, k_ref, v_ref, o_ref, lse2_ref, *, causal, block_q, block_k, block_d, use_bf16):
    start_q = pl.program_id(0)
    dot_dt = jnp.bfloat16 if use_bf16 else q_ref.dtype
    dot = functools.partial(pl.dot, allow_tf32=True)
    q_log2 = (q_ref[...] * LOG2E).astype(dot_dt)
    m_i = jnp.full((block_q,), -float("inf"), jnp.float32)
    l_i = jnp.zeros((block_q,), jnp.float32)
    acc = jnp.zeros((block_q, block_d), jnp.float32)
    span_q = start_q * block_q + jnp.arange(block_q)

    def step(sk, carry, masked):
        m_p, l_p, ao = carry
        ks = pl.dslice(sk * block_k, block_k)
        k = pl.load(k_ref, (ks, slice(None))).astype(dot_dt)
        v = pl.load(v_ref, (ks, slice(None))).astype(dot_dt)
        s = dot(q_log2, k.T)
        if masked:
            mask = span_q[:, None] >= (sk * block_k + jnp.arange(block_k))[None, :]
            s = jnp.where(mask, s, MASK_VAL)
        m_n = jnp.maximum(m_p, jnp.max(s, axis=-1))
        corr = jnp.exp2(m_p - m_n)
        p = jnp.exp2(s - m_n[:, None])
        if masked:
            p = jnp.where(mask, p, 0.0)
        return m_n, corr * l_p + jnp.sum(p, axis=-1), corr[:, None] * ao + dot(p.astype(dot_dt), v)

    c = (m_i, l_i, acc)
    total_k = pl.cdiv(k_ref.shape[0], block_k)
    if causal:
        nf = lax.div(start_q * block_q, block_k)
        up = jnp.minimum(lax.div((start_q + 1) * block_q + block_k - 1, block_k), total_k)
        c = lax.fori_loop(0, nf, lambda sk, cc: step(sk, cc, False), c)
        c = lax.fori_loop(nf, up, lambda sk, cc: step(sk, cc, True), c)
    else:
        c = lax.fori_loop(0, total_k, lambda sk, cc: step(sk, cc, False), c)
    m_i, l_i, acc = c
    o_ref[...] = (acc / l_i[:, None]).astype(o_ref.dtype)
    lse2_ref[...] = m_i + jnp.log2(l_i)


def _tan_fast_k(q_ref, k_ref, v_ref, dq_ref, dk_ref, dv_ref, o_ref, lse2_ref, do_ref,
                *, causal, block_q, block_k, block_d, use_bf16):
    start_q = pl.program_id(0)
    dot_dt = jnp.bfloat16 if use_bf16 else q_ref.dtype
    dot = functools.partial(pl.dot, allow_tf32=True)
    q_log2 = (q_ref[...] * LOG2E).astype(dot_dt)
    dq_log2 = (dq_ref[...] * LOG2E).astype(dot_dt)
    lse2 = lse2_ref[...]
    acc = jnp.zeros((block_q, block_d), jnp.float32)
    r = jnp.zeros((block_q,), jnp.float32)
    span_q = start_q * block_q + jnp.arange(block_q)

    def step(sk, carry, masked):
        ao, ar = carry
        ks = pl.dslice(sk * block_k, block_k)
        k = pl.load(k_ref, (ks, slice(None))).astype(dot_dt)
        v = pl.load(v_ref, (ks, slice(None))).astype(dot_dt)
        dk = pl.load(dk_ref, (ks, slice(None))).astype(dot_dt)
        dv = pl.load(dv_ref, (ks, slice(None))).astype(dot_dt)
        s = dot(q_log2, k.T)
        ds = (dot(dq_log2, k.T) + dot(q_log2, dk.T)) * LN2
        if masked:
            mask = span_q[:, None] >= (sk * block_k + jnp.arange(block_k))[None, :]
            p = jnp.where(mask, jnp.exp2(s - lse2[:, None]), 0.0)
        else:
            p = jnp.exp2(s - lse2[:, None])
        pds = p * ds
        ao = ao + dot(pds.astype(dot_dt), v) + dot(p.astype(dot_dt), dv)
        ar = ar + jnp.sum(pds, axis=-1)
        return ao, ar

    c = (acc, r)
    total_k = pl.cdiv(k_ref.shape[0], block_k)
    if causal:
        nf = lax.div(start_q * block_q, block_k)
        up = jnp.minimum(lax.div((start_q + 1) * block_q + block_k - 1, block_k), total_k)
        c = lax.fori_loop(0, nf, lambda sk, cc: step(sk, cc, False), c)
        c = lax.fori_loop(nf, up, lambda sk, cc: step(sk, cc, True), c)
    else:
        c = lax.fori_loop(0, total_k, lambda sk, cc: step(sk, cc, False), c)
    acc, r = c
    do_ref[...] = (acc - r[:, None] * o_ref[...]).astype(do_ref.dtype)


def attn_fwd_fast_gqa(q, k, v, causal=True, use_bf16=False):
    """Attention forward: o (B, T, Hq, Dh) in fp32 and the log2-sum-exp lse2 (B, Hq, T)."""
    num_warps = 4
    B, T, Hq, D = q.shape
    Hkv = k.shape[2]
    assert Hq % Hkv == 0
    g = Hq // Hkv
    if use_bf16:
        q = q.astype(jnp.bfloat16); k = k.astype(jnp.bfloat16); v = v.astype(jnp.bfloat16)
    bq = min(64, T)
    bk = min(64, T) if (use_bf16 and D >= 128) else min(64 if (use_bf16 or D <= 64) else 32, T)
    num_stages = 2
    qspec = pl.BlockSpec((None, bq, None, D), lambda i, j, h: (j, i, h, 0))
    kspec = pl.BlockSpec((None, T, None, D), lambda i, j, h: (j, 0, h // g, 0))
    lspec = pl.BlockSpec((None, None, bq), lambda i, j, h: (j, h, i))
    return pl.pallas_call(
        functools.partial(_fwd_fast_k, causal=causal, block_q=bq, block_k=bk, block_d=D, use_bf16=use_bf16),
        grid=(pl.cdiv(T, bq), B, Hq),
        in_specs=[qspec, kspec, kspec],
        out_specs=[qspec, lspec],
        out_shape=[jax.ShapeDtypeStruct(q.shape, jnp.float32),
                   jax.ShapeDtypeStruct((B, Hq, T), jnp.float32)],
        compiler_params=dict(triton=dict(num_warps=num_warps, num_stages=num_stages)),
        name="attn_fwd_fast_gqa",
    )(q, k, v)


def attn_tan_fast_gqa(q, k, v, dq, dk, dv, o, lse2, causal=True, use_bf16=False):
    """Attention JVP from (dq, dk, dv), with the probabilities recomputed from (o, lse2)."""
    B, T, Hq, D = q.shape
    Hkv = k.shape[2]
    assert Hq % Hkv == 0
    g = Hq // Hkv
    num_warps, num_stages = 4, 2
    bq = min(32 if D >= 128 else 64, T)
    bk = min(32 if D >= 128 else 64, T)
    qspec = pl.BlockSpec((None, bq, None, D), lambda i, j, h: (j, i, h, 0))
    kspec = pl.BlockSpec((None, T, None, D), lambda i, j, h: (j, 0, h // g, 0))
    lspec = pl.BlockSpec((None, None, bq), lambda i, j, h: (j, h, i))
    return pl.pallas_call(
        functools.partial(_tan_fast_k, causal=causal, block_q=bq, block_k=bk, block_d=D, use_bf16=use_bf16),
        grid=(pl.cdiv(T, bq), B, Hq),
        in_specs=[qspec, kspec, kspec, qspec, kspec, kspec, qspec, lspec],
        out_specs=qspec,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=dict(triton=dict(num_warps=num_warps, num_stages=num_stages)),
        name="attn_tan_fast_gqa",
    )(q, k, v, dq, dk, dv, o, lse2)


# The JVP of attn_core_gqa is a primitive whose transpose is the backward kernel, so that jax.grad works.
attn_lin_gqa_p = Primitive("attn_lin_gqa")


def _lin_gqa_impl(q, k, v, o, lse2, dq, dk, dv, *, causal, use_bf16):
    return attn_tan_fast_gqa(q, k, v, dq, dk, dv, o, lse2, causal=causal, use_bf16=use_bf16)


def _lin_gqa_abstract(q, k, v, o, lse2, dq, dk, dv, *, causal, use_bf16):
    return jax.core.ShapedArray(q.shape, q.dtype)


def _lin_gqa_jvp(primals, tangents, *, causal, use_bf16):
    q, k, v, o, lse2, dq, dk, dv = primals
    _, _, _, _, _, tdq, tdk, tdv = tangents
    z = lambda t, like: jnp.zeros_like(like) if type(t) is ad.Zero else t
    out = attn_lin_gqa_p.bind(q, k, v, o, lse2, dq, dk, dv, causal=causal, use_bf16=use_bf16)
    dout = attn_lin_gqa_p.bind(q, k, v, o, lse2, z(tdq, dq), z(tdk, dk), z(tdv, dv), causal=causal, use_bf16=use_bf16)
    return out, dout


def _lin_gqa_transpose(ct, q, k, v, o, lse2, dq, dk, dv, *, causal, use_bf16):
    if type(ct) is ad.Zero:
        return (None,) * 5 + (ad.Zero(dq.aval), ad.Zero(dk.aval), ad.Zero(dv.aval))
    gq, gk, gv = attn_bwd_split_gqa(q, k, v, o, lse2, ct, causal=causal, use_bf16=use_bf16)
    return (None, None, None, None, None, gq, gk, gv)


attn_lin_gqa_p.def_impl(_lin_gqa_impl)
attn_lin_gqa_p.def_abstract_eval(_lin_gqa_abstract)
ad.primitive_jvps[attn_lin_gqa_p] = _lin_gqa_jvp
ad.primitive_transposes[attn_lin_gqa_p] = _lin_gqa_transpose
mlir.register_lowering(attn_lin_gqa_p, mlir.lower_fun(_lin_gqa_impl, multiple_results=False))


@functools.partial(jax.custom_jvp, nondiff_argnums=(3, 4))
def attn_core_gqa(q, k, v, causal=True, use_bf16=False):
    """Differentiable attention (scale 1/sqrt(Dh) folded into q)."""
    return attn_fwd_fast_gqa(q, k, v, causal=causal, use_bf16=use_bf16)[0]


@attn_core_gqa.defjvp
def _attn_core_gqa_jvp(causal, use_bf16, primals, tangents):
    q, k, v = primals
    dq, dk, dv = tangents
    o, lse2 = attn_fwd_fast_gqa(q, k, v, causal=causal, use_bf16=use_bf16)
    z = lambda t, like: jnp.zeros_like(like) if type(t) is ad.Zero else t
    return o, attn_lin_gqa_p.bind(q, k, v, o, lse2, z(dq, q), z(dk, k), z(dv, v), causal=causal, use_bf16=use_bf16)


# ==============================================================================
# 2. Output head: gradient of the cost at the last vertex
# ==============================================================================

def _softmax_row_k(lg_ref, mask_ref, p_ref, *, V_pad, block_v, out_bf16):
    m = jnp.float32(-1e9)
    l = jnp.float32(0.0)
    n_tiles = V_pad // block_v

    def pass1(iv, carry):
        m_p, l_p = carry
        vs = pl.dslice(iv * block_v, block_v)
        x = pl.load(lg_ref, (vs,)).astype(jnp.float32) + pl.load(mask_ref, (vs,)).astype(jnp.float32)
        m_n = jnp.maximum(m_p, jnp.max(x))
        l_n = l_p * jnp.exp2(m_p - m_n) + jnp.sum(jnp.exp2(x - m_n))
        return m_n, l_n

    m, l = lax.fori_loop(0, n_tiles, pass1, (m, l))
    inv_l = 1.0 / l

    def pass2(iv, _):
        vs = pl.dslice(iv * block_v, block_v)
        x = pl.load(lg_ref, (vs,)).astype(jnp.float32) + pl.load(mask_ref, (vs,)).astype(jnp.float32)
        p = jnp.exp2(x - m) * inv_l
        pl.store(p_ref, (vs,), p.astype(jnp.bfloat16) if out_bf16 else p)
        return None

    lax.fori_loop(0, n_tiles, pass2, None)


def pack_head_qwen(params, block_v=2048):
    """Output head (tied embedding, no bias) padded to a multiple of block_v columns; v_mask is 0 on the
    vocabulary and -1e9 on the padding."""
    Wd_T = params["theta"]["tok_emb"]                                         # (V, D)
    V, D = Wd_T.shape
    bv = block_v if V >= block_v else max(128, 1 << (V - 1).bit_length())
    pad = (bv - (V % bv)) % bv
    V_pad = V + pad
    WT_pad = jnp.pad(Wd_T, ((0, pad), (0, 0))) if pad else Wd_T               # (V_pad, D)
    W_pad = WT_pad.T                                                           # (D, V_pad)
    v_mask = jnp.concatenate([jnp.zeros((V,), jnp.float32),
                              jnp.full((pad,), -1e9, jnp.float32)]) if pad else jnp.zeros((V,), jnp.float32)
    return dict(
        W_mm=W_pad,
        WT_mm=WT_pad,
        v_mask=v_mask,
        Wd_T=Wd_T,
        ln_g=params["psi"]["ln_g"],
    )


def _head_chunk_dh(hpack, h_ch, y_ch, block_v):
    """softmax(h W) W^T - W_y for one chunk of tokens h_ch (C, D)."""
    C, D = h_ch.shape
    V_pad = hpack["W_mm"].shape[1]
    bv = min(block_v, V_pad)
    h_l2 = h_ch * jnp.float32(LOG2E)
    lg = h_l2 @ hpack["W_mm"]

    out_dt = jnp.float32
    p = pl.pallas_call(
        functools.partial(_softmax_row_k, V_pad=V_pad, block_v=bv, out_bf16=False),
        grid=(C,),
        in_specs=[pl.BlockSpec((None, V_pad), lambda i: (i, 0)),
                  pl.BlockSpec((V_pad,), lambda i: (0,))],
        out_specs=pl.BlockSpec((None, V_pad), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((C, V_pad), out_dt),
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name="pallas_row_softmax_qwen",
    )(lg, hpack["v_mask"])

    pWT = p @ hpack["WT_mm"]
    return pWT - hpack["Wd_T"][y_ch]


def live_head_grad_qwen(hpack, z_last, y, eps=1e-6, block_v=2048, chunk_tokens=4096):
    """Per-sample gradient dC_b / dz_last[b] of the cross-entropy (mean over T), in chunks of chunk_tokens."""
    B, T, D = z_last.shape
    N = B * T
    rstd = lax.rsqrt(jnp.mean(z_last * z_last, axis=-1, keepdims=True) + jnp.float32(eps))
    xhat = z_last * rstd
    h_all = (xhat * hpack["ln_g"]).reshape(N, D)
    y_all = y.reshape(N)

    if N <= chunk_tokens or (N % chunk_tokens) != 0:
        dh_raw = _head_chunk_dh(hpack, h_all, y_all, block_v)
    else:
        n_ch = N // chunk_tokens
        h_chs = h_all.reshape(n_ch, chunk_tokens, D)
        y_chs = y_all.reshape(n_ch, chunk_tokens)
        _, dh_chs = lax.scan(
            lambda _, inp: (None, _head_chunk_dh(hpack, inp[0], inp[1], block_v)),
            None, (h_chs, y_chs)
        )
        dh_raw = dh_chs.reshape(N, D)

    dh = (dh_raw * jnp.float32(1.0 / T)).reshape(B, T, D)
    dxh = dh * hpack["ln_g"]
    return rstd * (dxh - xhat * jnp.mean(dxh * xhat, axis=-1, keepdims=True))


# ==============================================================================
# 3. QK-RMSNorm and RoPE on the packed projections (2 query heads per key-value head)
# ==============================================================================

def _qkv_qknorm_rope_fj_gqa2_k(qkv_ref, dqkv_ref, qg_ref, kg_ref, cos_ref, sin_ref,
                                q_ref, dq_ref, k_ref, dk_ref, v_ref, dv_ref, rq_ref, rk_ref,
                                *, eps, q_scale, inv_d):
    c = cos_ref[...].astype(jnp.float32)
    s = sin_ref[...].astype(jnp.float32)
    qg1 = pl.load(qg_ref, (0, slice(None))).astype(jnp.float32)[None, :]
    qg2 = pl.load(qg_ref, (1, slice(None))).astype(jnp.float32)[None, :]
    kg1 = pl.load(kg_ref, (0, slice(None))).astype(jnp.float32)[None, :]
    kg2 = pl.load(kg_ref, (1, slice(None))).astype(jnp.float32)[None, :]

    def _nr(slot, g1, g2, sc):
        x1 = pl.load(qkv_ref, (slice(None), slot, 0, slice(None))).astype(jnp.float32)
        x2 = pl.load(qkv_ref, (slice(None), slot, 1, slice(None))).astype(jnp.float32)
        dx1 = pl.load(dqkv_ref, (slice(None), slot, 0, slice(None))).astype(jnp.float32)
        dx2 = pl.load(dqkv_ref, (slice(None), slot, 1, slice(None))).astype(jnp.float32)
        r = lax.rsqrt((jnp.sum(x1 * x1, axis=-1) + jnp.sum(x2 * x2, axis=-1)) * inv_d + eps)
        u1 = x1 * r[:, None]; u2 = x2 * r[:, None]
        dot_dxu = (jnp.sum(dx1 * u1, axis=-1) + jnp.sum(dx2 * u2, axis=-1)) * inv_d
        du1 = r[:, None] * (dx1 - u1 * dot_dxu[:, None])
        du2 = r[:, None] * (dx2 - u2 * dot_dxu[:, None])
        y1 = u1 * g1; y2 = u2 * g2
        dy1 = du1 * g1; dy2 = du2 * g2
        return ((y1 * c - y2 * s) * sc, (y2 * c + y1 * s) * sc,
                (dy1 * c - dy2 * s) * sc, (dy2 * c + dy1 * s) * sc, r)

    for qi in (0, 1):
        o1, o2, do1, do2, r = _nr(qi, qg1, qg2, q_scale)
        pl.store(q_ref, (qi, slice(None), 0, slice(None)), o1.astype(q_ref.dtype))
        pl.store(q_ref, (qi, slice(None), 1, slice(None)), o2.astype(q_ref.dtype))
        pl.store(dq_ref, (qi, slice(None), 0, slice(None)), do1.astype(dq_ref.dtype))
        pl.store(dq_ref, (qi, slice(None), 1, slice(None)), do2.astype(dq_ref.dtype))
        pl.store(rq_ref, (qi, slice(None)), r)

    k1, k2, dk1, dk2, rk = _nr(2, kg1, kg2, 1.0)
    pl.store(k_ref, (slice(None), 0, slice(None)), k1.astype(k_ref.dtype))
    pl.store(k_ref, (slice(None), 1, slice(None)), k2.astype(k_ref.dtype))
    pl.store(dk_ref, (slice(None), 0, slice(None)), dk1.astype(dk_ref.dtype))
    pl.store(dk_ref, (slice(None), 1, slice(None)), dk2.astype(dk_ref.dtype))
    rk_ref[...] = rk

    v1 = pl.load(qkv_ref, (slice(None), 3, 0, slice(None)))
    v2 = pl.load(qkv_ref, (slice(None), 3, 1, slice(None)))
    dv1 = pl.load(dqkv_ref, (slice(None), 3, 0, slice(None)))
    dv2 = pl.load(dqkv_ref, (slice(None), 3, 1, slice(None)))
    pl.store(v_ref, (slice(None), 0, slice(None)), v1.astype(v_ref.dtype))
    pl.store(v_ref, (slice(None), 1, slice(None)), v2.astype(v_ref.dtype))
    pl.store(dv_ref, (slice(None), 0, slice(None)), dv1.astype(dv_ref.dtype))
    pl.store(dv_ref, (slice(None), 1, slice(None)), dv2.astype(dv_ref.dtype))


def qkv_qknorm_rope_fwd_jvp_gqa2_zt(qkv, dqkv, q_norm, k_norm, cos, sin, B, T, Hq, Hkv, Dh,
                                    eps=1e-6, q_scale=1.0, out_bf16=True):
    """QK-RMSNorm and RoPE and their JVP from the packed projections qkv, dqkv (K, B*T, 4*Hkv*Dh).
    Returns q, dq (KB, Hq, T, Dh) (times q_scale), k, dk, v, dv (KB, Hkv, T, Dh) and the rstd rq, rk."""
    K = qkv.shape[0]
    KB = K * B
    half = Dh // 2
    assert Hq == 2 * Hkv
    bt = 16 if (T % 16 == 0) else (4 if (T % 4 == 0) else 1)
    qkv_r = qkv.reshape(KB, T, 4, Hkv, 2, half)
    dqkv_r = dqkv.reshape(KB, T, 4, Hkv, 2, half)
    qg_r = q_norm.reshape(K, 2, half)
    kg_r = k_norm.reshape(K, 2, half)
    c_r = cos.reshape(T, half)
    s_r = sin.reshape(T, half)
    out_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    in_spec = pl.BlockSpec((None, bt, 4, None, 2, half), lambda kb, ti, h: (kb, ti, 0, h, 0, 0))
    g_spec = pl.BlockSpec((None, 2, half), lambda kb, ti, h: (kb // B, 0, 0))
    cs_spec = pl.BlockSpec((bt, half), lambda kb, ti, h: (ti, 0))
    q_spec = pl.BlockSpec((None, 2, None, bt, 2, half), lambda kb, ti, h: (kb, 0, h, ti, 0, 0))
    kv_spec = pl.BlockSpec((None, None, bt, 2, half), lambda kb, ti, h: (kb, h, ti, 0, 0))
    rq_spec = pl.BlockSpec((None, 2, None, bt), lambda kb, ti, h: (kb, 0, h, ti))
    rk_spec = pl.BlockSpec((None, None, bt), lambda kb, ti, h: (kb, h, ti))

    q_r, dq_r, k_r, dk_r, v_r, dv_r, rq_r, rk = pl.pallas_call(
        functools.partial(_qkv_qknorm_rope_fj_gqa2_k, eps=float(eps), q_scale=float(q_scale), inv_d=1.0 / Dh),
        grid=(KB, T // bt, Hkv),
        in_specs=[in_spec, in_spec, g_spec, g_spec, cs_spec, cs_spec],
        out_specs=[q_spec, q_spec, kv_spec, kv_spec, kv_spec, kv_spec, rq_spec, rk_spec],
        out_shape=[
            jax.ShapeDtypeStruct((KB, 2, Hkv, T, 2, half), out_dt),
            jax.ShapeDtypeStruct((KB, 2, Hkv, T, 2, half), out_dt),
            jax.ShapeDtypeStruct((KB, Hkv, T, 2, half), out_dt),
            jax.ShapeDtypeStruct((KB, Hkv, T, 2, half), out_dt),
            jax.ShapeDtypeStruct((KB, Hkv, T, 2, half), out_dt),
            jax.ShapeDtypeStruct((KB, Hkv, T, 2, half), out_dt),
            jax.ShapeDtypeStruct((KB, 2, Hkv, T), jnp.float32),
            jax.ShapeDtypeStruct((KB, Hkv, T), jnp.float32),
        ],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"qkv_qknorm_fj_gqa2_zt_{bt}_{int(out_bf16)}",
    )(qkv_r, dqkv_r, qg_r, kg_r, c_r, s_r)
    return (
        q_r.reshape(KB, Hq, T, Dh), dq_r.reshape(KB, Hq, T, Dh),
        k_r.reshape(KB, Hkv, T, Dh), dk_r.reshape(KB, Hkv, T, Dh),
        v_r.reshape(KB, Hkv, T, Dh), dv_r.reshape(KB, Hkv, T, Dh),
        rq_r.reshape(KB, Hq, T), rk,
    )


def _qkv_qknorm_rope_bwd_cat_gqa2_k(qkv_ref, rq_ref, rk_ref, qg_ref, kg_ref, cos_ref, sin_ref,
                                    gq_ref, gk_ref, gv_ref, gqkv_ref, *, q_scale, inv_d):
    c = cos_ref[...].astype(jnp.float32)
    s = sin_ref[...].astype(jnp.float32)
    qg1 = pl.load(qg_ref, (0, slice(None))).astype(jnp.float32)[None, :]
    qg2 = pl.load(qg_ref, (1, slice(None))).astype(jnp.float32)[None, :]
    kg1 = pl.load(kg_ref, (0, slice(None))).astype(jnp.float32)[None, :]
    kg2 = pl.load(kg_ref, (1, slice(None))).astype(jnp.float32)[None, :]

    def _bwd(slot, r, g1, g2, gy1, gy2, sc):
        x1 = pl.load(qkv_ref, (slice(None), slot, 0, slice(None))).astype(jnp.float32)
        x2 = pl.load(qkv_ref, (slice(None), slot, 1, slice(None))).astype(jnp.float32)
        u1 = x1 * r[:, None]; u2 = x2 * r[:, None]
        gy1s = gy1 * sc; gy2s = gy2 * sc
        a1 = (gy1s * c + gy2s * s) * g1
        a2 = (gy2s * c - gy1s * s) * g2
        dot_au = (jnp.sum(a1 * u1, axis=-1) + jnp.sum(a2 * u2, axis=-1)) * inv_d
        return r[:, None] * (a1 - u1 * dot_au[:, None]), r[:, None] * (a2 - u2 * dot_au[:, None])

    for qi in (0, 1):
        rq = pl.load(rq_ref, (qi, slice(None))).astype(jnp.float32)
        gy1 = pl.load(gq_ref, (qi, slice(None), 0, slice(None))).astype(jnp.float32)
        gy2 = pl.load(gq_ref, (qi, slice(None), 1, slice(None))).astype(jnp.float32)
        gx1, gx2 = _bwd(qi, rq, qg1, qg2, gy1, gy2, q_scale)
        pl.store(gqkv_ref, (slice(None), qi, 0, slice(None)), gx1.astype(gqkv_ref.dtype))
        pl.store(gqkv_ref, (slice(None), qi, 1, slice(None)), gx2.astype(gqkv_ref.dtype))

    rk = rk_ref[...].astype(jnp.float32)
    gky1 = pl.load(gk_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    gky2 = pl.load(gk_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    gkx1, gkx2 = _bwd(2, rk, kg1, kg2, gky1, gky2, 1.0)
    pl.store(gqkv_ref, (slice(None), 2, 0, slice(None)), gkx1.astype(gqkv_ref.dtype))
    pl.store(gqkv_ref, (slice(None), 2, 1, slice(None)), gkx2.astype(gqkv_ref.dtype))

    gv1 = pl.load(gv_ref, (slice(None), 0, slice(None)))
    gv2 = pl.load(gv_ref, (slice(None), 1, slice(None)))
    pl.store(gqkv_ref, (slice(None), 3, 0, slice(None)), gv1.astype(gqkv_ref.dtype))
    pl.store(gqkv_ref, (slice(None), 3, 1, slice(None)), gv2.astype(gqkv_ref.dtype))


def qkv_qknorm_rope_bwd_cat_gqa2_zt(qkv, rq, rk, q_norm, k_norm, cos, sin, gq, gk, gv,
                                    B, T, Hq, Hkv, Dh, q_scale=1.0, out_bf16=True):
    """Transposed JVP of QK-RMSNorm and RoPE: packed (K, B*T, 4*Hkv*Dh) gradient of the projections from
    (gq, gk, gv)."""
    K, N, D_tot = qkv.shape
    KB = K * B
    half = Dh // 2
    assert Hq == 2 * Hkv
    bt = 16 if (T % 16 == 0) else (4 if (T % 4 == 0) else 1)
    qkv_r = qkv.reshape(KB, T, 4, Hkv, 2, half)
    rq_r = rq.reshape(KB, 2, Hkv, T)
    gq_r = gq.reshape(KB, 2, Hkv, T, 2, half)
    gk_r = gk.reshape(KB, Hkv, T, 2, half)
    gv_r = gv.reshape(KB, Hkv, T, 2, half)
    qg_r = q_norm.reshape(K, 2, half)
    kg_r = k_norm.reshape(K, 2, half)
    c_r = cos.reshape(T, half)
    s_r = sin.reshape(T, half)
    out_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    qkv_spec = pl.BlockSpec((None, bt, 4, None, 2, half), lambda kb, ti, h: (kb, ti, 0, h, 0, 0))
    rq_spec = pl.BlockSpec((None, 2, None, bt), lambda kb, ti, h: (kb, 0, h, ti))
    rk_spec = pl.BlockSpec((None, None, bt), lambda kb, ti, h: (kb, h, ti))
    g_spec = pl.BlockSpec((None, 2, half), lambda kb, ti, h: (kb // B, 0, 0))
    cs_spec = pl.BlockSpec((bt, half), lambda kb, ti, h: (ti, 0))
    gq_spec = pl.BlockSpec((None, 2, None, bt, 2, half), lambda kb, ti, h: (kb, 0, h, ti, 0, 0))
    gkv_spec = pl.BlockSpec((None, None, bt, 2, half), lambda kb, ti, h: (kb, h, ti, 0, 0))

    gqkv_r = pl.pallas_call(
        functools.partial(_qkv_qknorm_rope_bwd_cat_gqa2_k, q_scale=float(q_scale), inv_d=1.0 / Dh),
        grid=(KB, T // bt, Hkv),
        in_specs=[qkv_spec, rq_spec, rk_spec, g_spec, g_spec, cs_spec, cs_spec, gq_spec, gkv_spec, gkv_spec],
        out_specs=qkv_spec,
        out_shape=jax.ShapeDtypeStruct((KB, T, 4, Hkv, 2, half), out_dt),
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"qkv_qknorm_bwd_cat_gqa2_zt_{bt}_{int(out_bf16)}",
    )(qkv_r, rq_r, rk, qg_r, kg_r, c_r, s_r, gq_r, gk_r, gv_r)
    return gqkv_r.reshape(K, N, D_tot)


# ==============================================================================
# 4. RMSNorm backward, operator norm, weight packing
# ==============================================================================

def rms_norm_bwd(du_ct, u, rstd):
    """RMSNorm backward (without gain) at u = x * rstd."""
    return rstd * (du_ct - u * jnp.mean(du_ct * u, axis=-1, keepdims=True))


def mat_op_norm(W, B, iters=10):
    """Largest singular value of W (K, M) from `iters` power iterations on W W^T, broadcast to (B,)."""
    W32 = W.astype(jnp.float32)
    v0 = jax.random.normal(jax.random.PRNGKey(0), (W32.shape[0],), jnp.float32)
    def body(_, v):
        v = v / (jnp.linalg.norm(v) + 1e-30)
        return W32 @ (W32.T @ v)
    v = lax.fori_loop(0, iters, body, v0)
    sig = jnp.linalg.norm(v / (jnp.linalg.norm(v) + 1e-30) @ W32)
    return jnp.full((B,), sig, jnp.float32)


def pack_blocks_qwen(theta, n_layer, fwd_bf16, *, wqkv_bf16, wo_bf16, wgu_bf16, wdown_bf16):
    """Block weights stacked over the layers: [Wq Wk Wv] and [W_gate W_up] concatenated; *_fwd for the forward
    activations, *_lin for the Jacobian products, each in bf16 if its flag is set."""
    blks = [theta[f"b{l}"] for l in range(n_layer)]
    Wqkv_f = jnp.stack([jnp.concatenate([b["Wq"], b["Wk"], b["Wv"]], axis=1) for b in blks])
    Wo_f = jnp.stack([b["Wo"] for b in blks])
    Wgu_f = jnp.stack([jnp.concatenate([b["W_gate"], b["W_up"]], axis=1) for b in blks])
    Wdown_f = jnp.stack([b["W_down"] for b in blks])

    c = lambda w, flag: w.astype(jnp.bfloat16) if flag else w
    return dict(
        Wqkv_fwd=c(Wqkv_f, fwd_bf16),
        Wqkv_lin=c(Wqkv_f, wqkv_bf16),
        Wo_lin=c(Wo_f, wo_bf16),
        Wgu_fwd=c(Wgu_f, fwd_bf16),
        Wgu_lin=c(Wgu_f, wgu_bf16),
        Wdown_lin=c(Wdown_f, wdown_bf16),
        ln1_g=jnp.stack([b["ln1_g"] for b in blks]),
        ln2_g=jnp.stack([b["ln2_g"] for b in blks]),
        q_norm=jnp.stack([b["q_norm"] for b in blks]),
        k_norm=jnp.stack([b["k_norm"] for b in blks]),
    )


