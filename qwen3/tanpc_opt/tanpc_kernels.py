"""Pallas/Triton kernels for TanPC on Qwen3-0.6B (Appendix E); some are shared with ΔPC (../dpc_opt).

The operating point (normalised activations, QK-norm statistics, attention probabilities, SwiGLU derivatives) is
computed once per micro-batch; the other kernels apply the Jacobian of an edge, its transpose, or fuse the
errors with the heavy-ball update. Layer offsets (k_off, kb_off, ...) index full-depth arrays inside the kernels,
so that the layers active in the causal wavefront are read without copying slices.
"""
import functools
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

LOG2E = 1.4426950408889634


# ==============================================================================
# 1. RMSNorm at the operating point
# ==============================================================================

def _tri_rmsnorm_cache_k(z_ref, g_ref, uraw_ref, uin_ref, rstd_ref, *, eps, D_real):
    z = z_ref[...].astype(jnp.float32)
    g = g_ref[...].astype(jnp.float32)
    invD = jnp.float32(1.0 / D_real)
    rstd = lax.rsqrt(jnp.sum(z * z) * invD + eps)
    u_raw = z * rstd
    uraw_ref[...] = u_raw.astype(uraw_ref.dtype)
    uin_ref[...] = (u_raw * g).astype(uin_ref.dtype)
    rstd_ref[...] = rstd


def triton_rmsnorm_fwd_cache(z, g, eps=1e-6, cache_bf16=True, u_in_bf16=False):
    """RMSNorm at the operating point, z of shape (K, B, T, D): normalised u_raw, u_in = gain * u_raw
    (shape (K, B*T, D)) and rstd."""
    K, B, T, D = z.shape
    N = B * T
    z2 = z.reshape(K, N, D)
    s3 = pl.BlockSpec((None, None, D), lambda k, n: (k, n, 0))
    sg = pl.BlockSpec((None, D), lambda k, n: (k, 0))
    sr = pl.BlockSpec((None, None), lambda k, n: (k, n))
    cdt = jnp.bfloat16 if cache_bf16 else jnp.float32
    udt = jnp.bfloat16 if u_in_bf16 else jnp.float32
    u_raw, u_in, rstd = pl.pallas_call(
        functools.partial(_tri_rmsnorm_cache_k, eps=float(eps), D_real=D),
        grid=(K, N),
        in_specs=[s3, sg],
        out_specs=[s3, s3, sr],
        out_shape=[jax.ShapeDtypeStruct(z2.shape, cdt),
                   jax.ShapeDtypeStruct(z2.shape, udt),
                   jax.ShapeDtypeStruct((K, N), jnp.float32)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_rmsnorm_cache_{int(cache_bf16)}_{int(u_in_bf16)}",
    )(z2, g)
    return u_raw.reshape(K, B, T, D), u_in, rstd.reshape(K, B, T, 1)


def _tri_rmsnorm_jvp_frozen_k(u_ref, uraw_ref, rstd_ref, g_ref, duo_ref, *, D_real):
    u = u_ref[...].astype(jnp.float32)
    u_raw = uraw_ref[...].astype(jnp.float32)
    rstd = rstd_ref[...].astype(jnp.float32)
    g = g_ref[...].astype(jnp.float32)
    invD = jnp.float32(1.0 / D_real)
    du_raw = rstd * (u - u_raw * (jnp.sum(u * u_raw) * invD))
    duo_ref[...] = (du_raw * g).astype(duo_ref.dtype)


def triton_rmsnorm_jvp_frozen(u, u_raw, rstd, g, du_bf16=False, k_off=0, n_layers=None, u_off=0):
    """JVP of RMSNorm (times the gain) at the cached operating point: du_in (K, B*T, D).
    k_off: layer offset into u_raw / rstd; n_layers, u_off: layers [u_off, u_off + n_layers) of u.
    The offsets index the arrays inside the kernel, so no slice is copied.
    """
    K_in, B, T, D = u.shape
    K = K_in if n_layers is None else n_layers
    N = B * T
    u2 = u.reshape(K_in, N, D)
    L_full = u_raw.shape[0]
    ur2 = u_raw.reshape(L_full, N, D)
    r2 = rstd.reshape(L_full, N)
    su_in = pl.BlockSpec((None, None, D), lambda k, n: (k + u_off, n, 0))
    su_out = pl.BlockSpec((None, None, D), lambda k, n: (k, n, 0))
    sc = pl.BlockSpec((None, None, D), lambda k, n: (k + k_off, n, 0))
    sg = pl.BlockSpec((None, D), lambda k, n: (k, 0))
    sr = pl.BlockSpec((None, None), lambda k, n: (k + k_off, n))
    dudt = jnp.bfloat16 if du_bf16 else jnp.float32
    return pl.pallas_call(
        functools.partial(_tri_rmsnorm_jvp_frozen_k, D_real=D),
        grid=(K, N),
        in_specs=[su_in, sc, sr, sg],
        out_specs=su_out,
        out_shape=jax.ShapeDtypeStruct((K, N, D), dudt),
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_rmsnorm_jvp_f_{int(du_bf16)}_{k_off}_{K}_{u_off}",
    )(u2, ur2, r2, g)


def _tri_rmsnorm_bwd_frozen_k(dct_ref, uraw_ref, rstd_ref, g_ref, out_ref, *, D_real):
    dct = dct_ref[...].astype(jnp.float32)
    u_raw = uraw_ref[...].astype(jnp.float32)
    rstd = rstd_ref[...].astype(jnp.float32)
    g = g_ref[...].astype(jnp.float32)
    invD = jnp.float32(1.0 / D_real)
    d = dct * g
    out = rstd * (d - u_raw * (jnp.sum(d * u_raw) * invD))
    out_ref[...] = out.astype(out_ref.dtype)


def triton_rmsnorm_bwd_frozen(dct, u_raw, rstd, g, k_off=0):
    """Transposed JVP of RMSNorm (times the gain) at the cached operating point: (K, B, T, D) fp32.
    k_off: layer offset into u_raw / rstd."""
    K, B, T, D = dct.shape
    N = B * T
    d2 = dct.reshape(K, N, D)
    L_full = u_raw.shape[0]
    ur2 = u_raw.reshape(L_full, N, D)
    r2 = rstd.reshape(L_full, N)
    sd = pl.BlockSpec((None, None, D), lambda k, n: (k, n, 0))
    sc = pl.BlockSpec((None, None, D), lambda k, n: (k + k_off, n, 0))
    sg = pl.BlockSpec((None, D), lambda k, n: (k, 0))
    sr = pl.BlockSpec((None, None), lambda k, n: (k + k_off, n))
    out = pl.pallas_call(
        functools.partial(_tri_rmsnorm_bwd_frozen_k, D_real=D),
        grid=(K, N),
        in_specs=[sd, sc, sr, sg],
        out_specs=sd,
        out_shape=jax.ShapeDtypeStruct(d2.shape, jnp.float32),
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_rmsnorm_bwd_f_{k_off}",
    )(d2, ur2, r2, g)
    return out.reshape(K, B, T, D)


def _tri_rmsnorm_bwd_add_frozen_k(dct_ref, uraw_ref, rstd_ref, g_ref, add_ref, out_ref, *, D_real):
    dct = dct_ref[...].astype(jnp.float32)
    u_raw = uraw_ref[...].astype(jnp.float32)
    rstd = rstd_ref[...].astype(jnp.float32)
    g = g_ref[...].astype(jnp.float32)
    add = add_ref[...].astype(jnp.float32)
    invD = jnp.float32(1.0 / D_real)
    d = dct * g
    out = add + rstd * (d - u_raw * (jnp.sum(d * u_raw) * invD))
    out_ref[...] = out.astype(out_ref.dtype)


def triton_rmsnorm_bwd_add_frozen(dct, u_raw, rstd, g, add_tensor, k_off=0):
    """add_tensor + triton_rmsnorm_bwd_frozen(dct, u_raw, rstd, g, k_off) in one kernel."""
    K, B, T, D = dct.shape
    N = B * T
    d2 = dct.reshape(K, N, D)
    L_full = u_raw.shape[0]
    ur2 = u_raw.reshape(L_full, N, D)
    r2 = rstd.reshape(L_full, N)
    a2 = add_tensor.reshape(K, N, D)
    sd = pl.BlockSpec((None, None, D), lambda k, n: (k, n, 0))
    sc = pl.BlockSpec((None, None, D), lambda k, n: (k + k_off, n, 0))
    sg = pl.BlockSpec((None, D), lambda k, n: (k, 0))
    sr = pl.BlockSpec((None, None), lambda k, n: (k + k_off, n))
    out = pl.pallas_call(
        functools.partial(_tri_rmsnorm_bwd_add_frozen_k, D_real=D),
        grid=(K, N),
        in_specs=[sd, sc, sr, sg, sd],
        out_specs=sd,
        out_shape=jax.ShapeDtypeStruct(d2.shape, jnp.float32),
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_rmsnorm_bwd_add_f_{k_off}",
    )(d2, ur2, r2, g, a2)
    return out.reshape(K, B, T, D)


# ==============================================================================
# 2. QK-RMSNorm and RoPE at the operating point (GQA with 2 query heads per key-value head)
# ==============================================================================

def _qkv_cache_gqa2_k(qkv_ref, qg_ref, kg_ref, cos_ref, sin_ref,
                      q_ref, k_ref, v_ref, qkn_ref, rq_ref, rk_ref,
                      *, eps, q_scale, inv_d):
    c = cos_ref[...].astype(jnp.float32)
    s = sin_ref[...].astype(jnp.float32)
    qg1 = pl.load(qg_ref, (0, slice(None))).astype(jnp.float32)[None, :]
    qg2 = pl.load(qg_ref, (1, slice(None))).astype(jnp.float32)[None, :]
    kg1 = pl.load(kg_ref, (0, slice(None))).astype(jnp.float32)[None, :]
    kg2 = pl.load(kg_ref, (1, slice(None))).astype(jnp.float32)[None, :]

    def _norm_rope(slot, g1, g2, sc):
        x1 = pl.load(qkv_ref, (slice(None), slot, 0, slice(None))).astype(jnp.float32)
        x2 = pl.load(qkv_ref, (slice(None), slot, 1, slice(None))).astype(jnp.float32)
        r = lax.rsqrt((jnp.sum(x1 * x1, axis=-1) + jnp.sum(x2 * x2, axis=-1)) * inv_d + eps)
        u1 = x1 * r[:, None]
        u2 = x2 * r[:, None]
        y1 = u1 * g1
        y2 = u2 * g2
        o1 = (y1 * c - y2 * s) * sc
        o2 = (y2 * c + y1 * s) * sc
        return o1, o2, u1, u2, r

    for qi in (0, 1):
        o1, o2, u1, u2, r = _norm_rope(qi, qg1, qg2, q_scale)
        pl.store(q_ref, (qi, slice(None), 0, slice(None)), o1.astype(q_ref.dtype))
        pl.store(q_ref, (qi, slice(None), 1, slice(None)), o2.astype(q_ref.dtype))
        pl.store(qkn_ref, (slice(None), qi, 0, slice(None)), u1.astype(qkn_ref.dtype))
        pl.store(qkn_ref, (slice(None), qi, 1, slice(None)), u2.astype(qkn_ref.dtype))
        pl.store(rq_ref, (qi, slice(None)), r)

    k1, k2, ku1, ku2, rk = _norm_rope(2, kg1, kg2, 1.0)
    pl.store(k_ref, (slice(None), 0, slice(None)), k1.astype(k_ref.dtype))
    pl.store(k_ref, (slice(None), 1, slice(None)), k2.astype(k_ref.dtype))
    pl.store(qkn_ref, (slice(None), 2, 0, slice(None)), ku1.astype(qkn_ref.dtype))
    pl.store(qkn_ref, (slice(None), 2, 1, slice(None)), ku2.astype(qkn_ref.dtype))
    rk_ref[...] = rk

    v1 = pl.load(qkv_ref, (slice(None), 3, 0, slice(None)))
    v2 = pl.load(qkv_ref, (slice(None), 3, 1, slice(None)))
    pl.store(v_ref, (slice(None), 0, slice(None)), v1.astype(v_ref.dtype))
    pl.store(v_ref, (slice(None), 1, slice(None)), v2.astype(v_ref.dtype))


def qkv_qknorm_rope_cache_gqa2_zt(qkv, q_norm, k_norm, cos, sin, B, T, Hq, Hkv, Dh,
                                  eps=1e-6, q_scale=1.0, out_bf16=True, cache_bf16=True):
    """QK-RMSNorm and RoPE at the operating point, from the packed (K, B*T, 4*Hkv*Dh) projections.
    Returns q (KB,Hq,T,Dh) (times q_scale), k (KB,Hkv,T,Dh), v (KB,Hkv,T,Dh), the normalised q and k before the
    gain qkn (KB,T,3,Hkv,2,Dh/2), and their rstd rq (KB,Hq,T), rk (KB,Hkv,T).
    """
    K = qkv.shape[0]
    KB = K * B
    half = Dh // 2
    assert Hq == 2 * Hkv
    bt = 16 if (T % 16 == 0) else (4 if (T % 4 == 0) else 1)
    qkv_r = qkv.reshape(KB, T, 4, Hkv, 2, half)
    qg_r = q_norm.reshape(K, 2, half)
    kg_r = k_norm.reshape(K, 2, half)
    c_r = cos.reshape(T, half)
    s_r = sin.reshape(T, half)
    out_dt = jnp.bfloat16 if out_bf16 else jnp.float32
    qkn_dt = jnp.bfloat16 if cache_bf16 else jnp.float32

    in_spec = pl.BlockSpec((None, bt, 4, None, 2, half), lambda kb, ti, h: (kb, ti, 0, h, 0, 0))
    qkn_spec = pl.BlockSpec((None, bt, 3, None, 2, half), lambda kb, ti, h: (kb, ti, 0, h, 0, 0))
    g_spec = pl.BlockSpec((None, 2, half), lambda kb, ti, h: (kb // B, 0, 0))
    cs_spec = pl.BlockSpec((bt, half), lambda kb, ti, h: (ti, 0))
    q_spec = pl.BlockSpec((None, 2, None, bt, 2, half), lambda kb, ti, h: (kb, 0, h, ti, 0, 0))
    kv_spec = pl.BlockSpec((None, None, bt, 2, half), lambda kb, ti, h: (kb, h, ti, 0, 0))
    rq_spec = pl.BlockSpec((None, 2, None, bt), lambda kb, ti, h: (kb, 0, h, ti))
    rk_spec = pl.BlockSpec((None, None, bt), lambda kb, ti, h: (kb, h, ti))

    q_r, k_r, v_r, qkn_r, rq_r, rk = pl.pallas_call(
        functools.partial(_qkv_cache_gqa2_k, eps=float(eps), q_scale=float(q_scale), inv_d=1.0 / Dh),
        grid=(KB, T // bt, Hkv),
        in_specs=[in_spec, g_spec, g_spec, cs_spec, cs_spec],
        out_specs=[q_spec, kv_spec, kv_spec, qkn_spec, rq_spec, rk_spec],
        out_shape=[
            jax.ShapeDtypeStruct((KB, 2, Hkv, T, 2, half), out_dt),
            jax.ShapeDtypeStruct((KB, Hkv, T, 2, half), out_dt),
            jax.ShapeDtypeStruct((KB, Hkv, T, 2, half), out_dt),
            jax.ShapeDtypeStruct((KB, T, 3, Hkv, 2, half), qkn_dt),
            jax.ShapeDtypeStruct((KB, 2, Hkv, T), jnp.float32),
            jax.ShapeDtypeStruct((KB, Hkv, T), jnp.float32),
        ],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_qkv_cache_gqa2_{bt}_{int(out_bf16)}_{int(cache_bf16)}",
    )(qkv_r, qg_r, kg_r, c_r, s_r)
    return (
        q_r.reshape(KB, Hq, T, Dh),
        k_r.reshape(KB, Hkv, T, Dh),
        v_r.reshape(KB, Hkv, T, Dh),
        qkn_r,
        rq_r.reshape(KB, Hq, T),
        rk,
    )


def _qkv_tan_gqa2_k(dqkv_ref, qkn_ref, rq_ref, rk_ref, qg_ref, kg_ref, cos_ref, sin_ref,
                    dq_ref, dk_ref, dv_ref, *, q_scale, inv_d):
    c = cos_ref[...].astype(jnp.float32)
    s = sin_ref[...].astype(jnp.float32)
    qg1 = pl.load(qg_ref, (0, slice(None))).astype(jnp.float32)[None, :]
    qg2 = pl.load(qg_ref, (1, slice(None))).astype(jnp.float32)[None, :]
    kg1 = pl.load(kg_ref, (0, slice(None))).astype(jnp.float32)[None, :]
    kg2 = pl.load(kg_ref, (1, slice(None))).astype(jnp.float32)[None, :]

    def _tan(slot, r, g1, g2, sc):
        dx1 = pl.load(dqkv_ref, (slice(None), slot, 0, slice(None))).astype(jnp.float32)
        dx2 = pl.load(dqkv_ref, (slice(None), slot, 1, slice(None))).astype(jnp.float32)
        u1 = pl.load(qkn_ref, (slice(None), slot, 0, slice(None))).astype(jnp.float32)
        u2 = pl.load(qkn_ref, (slice(None), slot, 1, slice(None))).astype(jnp.float32)
        dot_dxu = (jnp.sum(dx1 * u1, axis=-1) + jnp.sum(dx2 * u2, axis=-1)) * inv_d
        du1 = r[:, None] * (dx1 - u1 * dot_dxu[:, None])
        du2 = r[:, None] * (dx2 - u2 * dot_dxu[:, None])
        dy1 = du1 * g1
        dy2 = du2 * g2
        return (dy1 * c - dy2 * s) * sc, (dy2 * c + dy1 * s) * sc

    for qi in (0, 1):
        rq = pl.load(rq_ref, (qi, slice(None))).astype(jnp.float32)
        do1, do2 = _tan(qi, rq, qg1, qg2, q_scale)
        pl.store(dq_ref, (qi, slice(None), 0, slice(None)), do1.astype(dq_ref.dtype))
        pl.store(dq_ref, (qi, slice(None), 1, slice(None)), do2.astype(dq_ref.dtype))

    rk = rk_ref[...].astype(jnp.float32)
    dk1, dk2 = _tan(2, rk, kg1, kg2, 1.0)
    pl.store(dk_ref, (slice(None), 0, slice(None)), dk1.astype(dk_ref.dtype))
    pl.store(dk_ref, (slice(None), 1, slice(None)), dk2.astype(dk_ref.dtype))

    dv1 = pl.load(dqkv_ref, (slice(None), 3, 0, slice(None)))
    dv2 = pl.load(dqkv_ref, (slice(None), 3, 1, slice(None)))
    pl.store(dv_ref, (slice(None), 0, slice(None)), dv1.astype(dv_ref.dtype))
    pl.store(dv_ref, (slice(None), 1, slice(None)), dv2.astype(dv_ref.dtype))


def qkv_tan_gqa2_zt(dqkv, qkn, rq, rk, q_norm, k_norm, cos, sin, B, T, Hq, Hkv, Dh,
                    q_scale=1.0, out_bf16=True, kb_off=0):
    """JVP of QK-RMSNorm and RoPE at the cached operating point: (dq, dk, dv) in (KB, H, T, Dh) layout from
    the packed tangent projections. kb_off: offset (layers * B) into qkn / rq / rk."""
    K = dqkv.shape[0]
    KB = K * B
    KB_full = qkn.shape[0]
    half = Dh // 2
    assert Hq == 2 * Hkv
    bt = 16 if (T % 16 == 0) else (4 if (T % 4 == 0) else 1)
    dqkv_r = dqkv.reshape(KB, T, 4, Hkv, 2, half)
    rq_r = rq.reshape(KB_full, 2, Hkv, T)
    qg_r = q_norm.reshape(K, 2, half)
    kg_r = k_norm.reshape(K, 2, half)
    c_r = cos.reshape(T, half)
    s_r = sin.reshape(T, half)
    out_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    in_spec = pl.BlockSpec((None, bt, 4, None, 2, half), lambda kb, ti, h: (kb, ti, 0, h, 0, 0))
    qkn_spec = pl.BlockSpec((None, bt, 3, None, 2, half), lambda kb, ti, h: (kb + kb_off, ti, 0, h, 0, 0))
    rq_spec = pl.BlockSpec((None, 2, None, bt), lambda kb, ti, h: (kb + kb_off, 0, h, ti))
    rk_spec = pl.BlockSpec((None, None, bt), lambda kb, ti, h: (kb + kb_off, h, ti))
    g_spec = pl.BlockSpec((None, 2, half), lambda kb, ti, h: (kb // B, 0, 0))
    cs_spec = pl.BlockSpec((bt, half), lambda kb, ti, h: (ti, 0))
    dq_spec = pl.BlockSpec((None, 2, None, bt, 2, half), lambda kb, ti, h: (kb, 0, h, ti, 0, 0))
    dkv_spec = pl.BlockSpec((None, None, bt, 2, half), lambda kb, ti, h: (kb, h, ti, 0, 0))

    dq_r, dk_r, dv_r = pl.pallas_call(
        functools.partial(_qkv_tan_gqa2_k, q_scale=float(q_scale), inv_d=1.0 / Dh),
        grid=(KB, T // bt, Hkv),
        in_specs=[in_spec, qkn_spec, rq_spec, rk_spec, g_spec, g_spec, cs_spec, cs_spec],
        out_specs=[dq_spec, dkv_spec, dkv_spec],
        out_shape=[
            jax.ShapeDtypeStruct((KB, 2, Hkv, T, 2, half), out_dt),
            jax.ShapeDtypeStruct((KB, Hkv, T, 2, half), out_dt),
            jax.ShapeDtypeStruct((KB, Hkv, T, 2, half), out_dt),
        ],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_qkv_jvp_gqa2_{bt}_{int(out_bf16)}_{kb_off}",
    )(dqkv_r, qkn, rq_r, rk, qg_r, kg_r, c_r, s_r)
    return dq_r.reshape(KB, Hq, T, Dh), dk_r.reshape(KB, Hkv, T, Dh), dv_r.reshape(KB, Hkv, T, Dh)


def _qkv_bwd_cat_frozen_gqa2_k(qkn_ref, rq_ref, rk_ref, qg_ref, kg_ref, cos_ref, sin_ref,
                               gq_ref, gk_ref, gv_ref, gqkv_ref, *, q_scale, inv_d):
    c = cos_ref[...].astype(jnp.float32)
    s = sin_ref[...].astype(jnp.float32)
    qg1 = pl.load(qg_ref, (0, slice(None))).astype(jnp.float32)[None, :]
    qg2 = pl.load(qg_ref, (1, slice(None))).astype(jnp.float32)[None, :]
    kg1 = pl.load(kg_ref, (0, slice(None))).astype(jnp.float32)[None, :]
    kg2 = pl.load(kg_ref, (1, slice(None))).astype(jnp.float32)[None, :]

    def _bwd(slot, r, g1, g2, gy1, gy2, sc):
        u1 = pl.load(qkn_ref, (slice(None), slot, 0, slice(None))).astype(jnp.float32)
        u2 = pl.load(qkn_ref, (slice(None), slot, 1, slice(None))).astype(jnp.float32)
        gy1s = gy1 * sc
        gy2s = gy2 * sc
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


def qkv_bwd_cat_frozen_gqa2_zt(qkn, rq, rk, q_norm, k_norm, cos, sin, gq, gk, gv,
                               B, T, Hq, Hkv, Dh, q_scale=1.0, out_bf16=True, kb_off=0):
    """Transposed JVP of QK-RMSNorm and RoPE at the cached operating point: packed (K, B*T, 4*Hkv*Dh) gradient
    of the projections from (gq, gk, gv). kb_off: offset (layers * B) into qkn / rq / rk."""
    KB = gq.shape[0]
    KB_full = qkn.shape[0]
    K = KB // B
    N = B * T
    D_tot = 4 * Hkv * Dh
    half = Dh // 2
    assert Hq == 2 * Hkv
    bt = 16 if (T % 16 == 0) else (4 if (T % 4 == 0) else 1)
    rq_r = rq.reshape(KB_full, 2, Hkv, T)
    gq_r = gq.reshape(KB, 2, Hkv, T, 2, half)
    gk_r = gk.reshape(KB, Hkv, T, 2, half)
    gv_r = gv.reshape(KB, Hkv, T, 2, half)
    qg_r = q_norm.reshape(K, 2, half)
    kg_r = k_norm.reshape(K, 2, half)
    c_r = cos.reshape(T, half)
    s_r = sin.reshape(T, half)
    out_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    qkn_spec = pl.BlockSpec((None, bt, 3, None, 2, half), lambda kb, ti, h: (kb + kb_off, ti, 0, h, 0, 0))
    out_spec = pl.BlockSpec((None, bt, 4, None, 2, half), lambda kb, ti, h: (kb, ti, 0, h, 0, 0))
    rq_spec = pl.BlockSpec((None, 2, None, bt), lambda kb, ti, h: (kb + kb_off, 0, h, ti))
    rk_spec = pl.BlockSpec((None, None, bt), lambda kb, ti, h: (kb + kb_off, h, ti))
    g_spec = pl.BlockSpec((None, 2, half), lambda kb, ti, h: (kb // B, 0, 0))
    cs_spec = pl.BlockSpec((bt, half), lambda kb, ti, h: (ti, 0))
    gq_spec = pl.BlockSpec((None, 2, None, bt, 2, half), lambda kb, ti, h: (kb, 0, h, ti, 0, 0))
    gkv_spec = pl.BlockSpec((None, None, bt, 2, half), lambda kb, ti, h: (kb, h, ti, 0, 0))

    gqkv_r = pl.pallas_call(
        functools.partial(_qkv_bwd_cat_frozen_gqa2_k, q_scale=float(q_scale), inv_d=1.0 / Dh),
        grid=(KB, T // bt, Hkv),
        in_specs=[qkn_spec, rq_spec, rk_spec, g_spec, g_spec, cs_spec, cs_spec, gq_spec, gkv_spec, gkv_spec],
        out_specs=out_spec,
        out_shape=jax.ShapeDtypeStruct((KB, T, 4, Hkv, 2, half), out_dt),
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_qkv_bwd_cat_gqa2_{bt}_{int(out_bf16)}_{kb_off}",
    )(qkn, rq_r, rk, qg_r, kg_r, c_r, s_r, gq_r, gk_r, gv_r)
    return gqkv_r.reshape(K, N, D_tot)


# ==============================================================================
# 3. Attention JVP and backward from a stored softmax (o, log2-sum-exp lse2), on (LB, H, T, Dh) inputs
# ==============================================================================

def _attn_tan_zt_k(q_ref, k_ref, v_ref, dq_ref, dk_ref, dv_ref, o_ref, lse2_ref, do_ref,
                   *, causal, block_q, block_k, block_d):
    """Attention JVP do from (dq, dk, dv), with the probabilities recomputed from the stored lse2 (bf16 dots)."""
    start_q = pl.program_id(0)
    dot_dt = jnp.bfloat16
    dot = functools.partial(pl.dot, allow_tf32=True)

    q_d = q_ref[...].astype(dot_dt)
    q_log2_d = (q_ref[...].astype(jnp.float32) * LOG2E).astype(dot_dt)
    dq_d = dq_ref[...].astype(dot_dt)
    lse2 = lse2_ref[...]
    acc_do = jnp.zeros((block_q, block_d), jnp.float32)
    acc_r = jnp.zeros((block_q,), jnp.float32)
    span_q = start_q * block_q + jnp.arange(block_q)

    def step(sk, carry, masked):
        ado, ar = carry
        ks = pl.dslice(sk * block_k, block_k)
        k_d = pl.load(k_ref, (ks, slice(None))).astype(dot_dt)
        v_d = pl.load(v_ref, (ks, slice(None))).astype(dot_dt)
        dk_d = pl.load(dk_ref, (ks, slice(None))).astype(dot_dt)
        dv_d = pl.load(dv_ref, (ks, slice(None))).astype(dot_dt)
        s = dot(q_log2_d, k_d.T)
        ds = dot(dq_d, k_d.T) + dot(q_d, dk_d.T)
        if masked:
            mask = span_q[:, None] >= (sk * block_k + jnp.arange(block_k))[None, :]
            p = jnp.where(mask, jnp.exp2(s - lse2[:, None]), 0.0)
        else:
            p = jnp.exp2(s - lse2[:, None])
        pds = p * ds
        ado = ado + dot(pds.astype(dot_dt), v_d) + dot(p.astype(dot_dt), dv_d)
        ar = ar + jnp.sum(pds, axis=-1)
        return ado, ar

    c = (acc_do, acc_r)
    total_k = pl.cdiv(k_ref.shape[0], block_k)
    if causal:
        nf = lax.div(start_q * block_q, block_k)
        up = jnp.minimum(lax.div((start_q + 1) * block_q + block_k - 1, block_k), total_k)
        c = lax.fori_loop(0, nf, lambda sk, cc: step(sk, cc, False), c)
        c = lax.fori_loop(nf, up, lambda sk, cc: step(sk, cc, True), c)
    else:
        c = lax.fori_loop(0, total_k, lambda sk, cc: step(sk, cc, False), c)
    acc_do, acc_r = c
    o_val = o_ref[...].astype(jnp.float32)
    do_ref[...] = (acc_do - acc_r[:, None] * o_val).astype(do_ref.dtype)


def attn_tan_gqa_zt(q, k, v, dq, dk, dv, o_bthd, lse2, causal=True, do_bf16=True, num_warps=4, kb_off=0):
    """Attention JVP do (LB, T, Hq, Dh) from the stored (o, lse2), in bf16.
    kb_off: offset (layers * B) into q, k, v, o, lse2."""
    LB, Hq, T, D = dq.shape
    Hkv = dk.shape[1]
    assert Hq % Hkv == 0
    g = Hq // Hkv
    q = q.astype(jnp.bfloat16) if q.dtype != jnp.bfloat16 else q
    k = k.astype(jnp.bfloat16) if k.dtype != jnp.bfloat16 else k
    v = v.astype(jnp.bfloat16) if v.dtype != jnp.bfloat16 else v
    dq = dq.astype(jnp.bfloat16) if dq.dtype != jnp.bfloat16 else dq
    dk = dk.astype(jnp.bfloat16) if dk.dtype != jnp.bfloat16 else dk
    dv = dv.astype(jnp.bfloat16) if dv.dtype != jnp.bfloat16 else dv
    bq = min(64, T)
    bk = min(32 if D >= 128 else 64, T)
    num_stages = 2 if bk <= 32 else 1
    do_dt = jnp.bfloat16 if do_bf16 else jnp.float32
    kern = functools.partial(_attn_tan_zt_k, causal=causal, block_q=bq, block_k=bk, block_d=D)
    tag = f"1_{int(do_bf16)}"

    q_c_spec = pl.BlockSpec((None, None, bq, D), lambda i, j, h: (j + kb_off, h, i, 0))
    k_c_spec = pl.BlockSpec((None, None, T, D), lambda i, j, h: (j + kb_off, h // g, 0, 0))
    dq_spec = pl.BlockSpec((None, None, bq, D), lambda i, j, h: (j, h, i, 0))
    dk_spec = pl.BlockSpec((None, None, T, D), lambda i, j, h: (j, h // g, 0, 0))
    o_c_spec = pl.BlockSpec((None, bq, None, D), lambda i, j, h: (j + kb_off, i, h, 0))
    do_spec = pl.BlockSpec((None, bq, None, D), lambda i, j, h: (j, i, h, 0))
    l_c_spec = pl.BlockSpec((None, None, bq), lambda i, j, h: (j + kb_off, h, i))

    return pl.pallas_call(
        kern,
        grid=(pl.cdiv(T, bq), LB, Hq),
        in_specs=[q_c_spec, k_c_spec, k_c_spec, dq_spec, dk_spec, dk_spec, o_c_spec, l_c_spec],
        out_specs=do_spec,
        out_shape=jax.ShapeDtypeStruct((LB, T, Hq, D), do_dt),
        compiler_params=dict(triton=dict(num_warps=num_warps, num_stages=num_stages)),
        name=f"tan_attn_jvp_gqa_zt_{bq}_{bk}_{num_warps}_{num_stages}_{tag}_{kb_off}",
    )(q, k, v, dq, dk, dv, o_bthd, lse2)


def _bwd_dkdv_gqa2_k(q0_ref, q1_ref, k_ref, v_ref, ct0_ref, ct1_ref,
                     lse0_ref, lse1_ref, d0_ref, d1_ref, dk_ref, dv_ref,
                     *, causal, block_q, block_k, block_d):
    """Attention backward dk, dv (bf16 dots): one program per key-value head block accumulates both of its
    query heads."""
    start_k = pl.program_id(0)
    dot_dt = jnp.bfloat16
    dot = functools.partial(pl.dot, allow_tf32=True)
    k_log2_d = (k_ref[...].astype(jnp.float32) * LOG2E).astype(dot_dt)
    v_d = v_ref[...].astype(dot_dt)
    dv = jnp.zeros((block_k, block_d), jnp.float32)
    dk = jnp.zeros((block_k, block_d), jnp.float32)
    span_k = start_k * block_k + jnp.arange(block_k)
    q_len = q0_ref.shape[0]

    def accum_q(q_ref, ct_ref, lse_ref, d_ref, sq, dv, dk, masked):
        qs = pl.dslice(sq * block_q, block_q)
        q_d = pl.load(q_ref, (qs, slice(None))).astype(dot_dt)
        do_d = pl.load(ct_ref, (qs, slice(None))).astype(dot_dt)
        lse2 = pl.load(lse_ref, (qs,))
        di = pl.load(d_ref, (qs,))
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

    def run_one_q(q_ref, ct_ref, lse_ref, d_ref, carry):
        def step(sq, cc, masked):
            dv, dk = cc
            return accum_q(q_ref, ct_ref, lse_ref, d_ref, sq, dv, dk, masked)
        if causal:
            lo = lax.div(start_k * block_k, block_q)
            hi_m = jnp.minimum(lax.div((start_k + 1) * block_k + block_q - 1, block_q), total_q)
            carry = lax.fori_loop(lo, hi_m, lambda sq, cc: step(sq, cc, True), carry)
            carry = lax.fori_loop(hi_m, total_q, lambda sq, cc: step(sq, cc, False), carry)
        else:
            carry = lax.fori_loop(0, total_q, lambda sq, cc: step(sq, cc, False), carry)
        return carry

    c = (dv, dk)
    total_q = pl.cdiv(q_len, block_q)
    # Query head 0, then query head 1 (k and v stay loaded)
    c = run_one_q(q0_ref, ct0_ref, lse0_ref, d0_ref, c)
    c = run_one_q(q1_ref, ct1_ref, lse1_ref, d1_ref, c)
    dv, dk = c
    dv_ref[...] = dv.astype(dv_ref.dtype)
    dk_ref[...] = dk.astype(dk_ref.dtype)


def _bwd_dq_fused_delta_k(q_ref, k_ref, v_ref, o_ref, ct_ref, lse2_ref, dq_ref, delta_out_ref,
                          *, causal, block_q, block_k, block_d):
    """Attention backward dq (bf16 dots); also writes delta = sum(o * ct, -1) for the dk, dv kernel."""
    start_q = pl.program_id(0)
    dot_dt = jnp.bfloat16
    dot = functools.partial(pl.dot, allow_tf32=True)
    q_log2_d = (q_ref[...].astype(jnp.float32) * LOG2E).astype(dot_dt)
    o_f32 = o_ref[...].astype(jnp.float32)
    ct_f32 = ct_ref[...].astype(jnp.float32)
    do_d = ct_ref[...].astype(dot_dt)
    lse2 = lse2_ref[...]
    di = jnp.sum(o_f32 * ct_f32, axis=-1)
    delta_out_ref[...] = di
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


def _bwd_dq_hybrid_fused_delta_k(q_ref, k_ref, v_ref, o_ref, ct_ref, lse2_ref, dq_ref, delta_out_ref,
                                 *, causal, block_q, block_k, block_d):
    """As _bwd_dq_fused_delta_k, with q k^T in TF32 and the other products in bf16."""
    start_q = pl.program_id(0)
    dot = functools.partial(pl.dot, allow_tf32=True)
    q_log2_f32 = q_ref[...].astype(jnp.float32) * LOG2E
    o_f32 = o_ref[...].astype(jnp.float32)
    ct_f32 = ct_ref[...].astype(jnp.float32)
    do_b16 = ct_f32.astype(jnp.bfloat16)
    lse2 = lse2_ref[...]
    di = jnp.sum(o_f32 * ct_f32, axis=-1)
    delta_out_ref[...] = di
    dq = jnp.zeros((block_q, block_d), jnp.float32)
    span_q = start_q * block_q + jnp.arange(block_q)

    def step(sk, dq, masked):
        ks = pl.dslice(sk * block_k, block_k)
        k_f32 = pl.load(k_ref, (ks, slice(None))).astype(jnp.float32)
        v_b16 = pl.load(v_ref, (ks, slice(None))).astype(jnp.bfloat16)
        qk = dot(q_log2_f32, k_f32.T)
        if masked:
            mask = span_q[:, None] >= (sk * block_k + jnp.arange(block_k))[None, :]
            p = jnp.where(mask, jnp.exp2(qk - lse2[:, None]), 0.0)
        else:
            p = jnp.exp2(qk - lse2[:, None])
        dp = dot(do_b16, v_b16.T) - di[:, None]
        ds = p * dp
        return dq + dot(ds.astype(jnp.bfloat16), k_f32.astype(jnp.bfloat16))

    total_k = pl.cdiv(k_ref.shape[0], block_k)
    if causal:
        nf = lax.div(start_q * block_q, block_k)
        up = jnp.minimum(lax.div((start_q + 1) * block_q + block_k - 1, block_k), total_k)
        dq = lax.fori_loop(0, nf, lambda sk, cc: step(sk, cc, False), dq)
        dq = lax.fori_loop(nf, up, lambda sk, cc: step(sk, cc, True), dq)
    else:
        dq = lax.fori_loop(0, total_k, lambda sk, cc: step(sk, cc, False), dq)
    dq_ref[...] = dq.astype(dq_ref.dtype)


def _bwd_dkdv_hybrid_gqa2_k(q0_ref, q1_ref, k_ref, v_ref, ct0_ref, ct1_ref,
                            lse0_ref, lse1_ref, d0_ref, d1_ref, dk_ref, dv_ref,
                            *, causal, block_q, block_k, block_d):
    """As _bwd_dkdv_gqa2_k, with q k^T in TF32 and the other products in bf16."""
    start_k = pl.program_id(0)
    dot = functools.partial(pl.dot, allow_tf32=True)
    k_log2_f32 = k_ref[...].astype(jnp.float32) * LOG2E
    v_b16 = v_ref[...].astype(jnp.bfloat16)
    dv = jnp.zeros((block_k, block_d), jnp.float32)
    dk = jnp.zeros((block_k, block_d), jnp.float32)
    span_k = start_k * block_k + jnp.arange(block_k)
    total_q = pl.cdiv(q0_ref.shape[0], block_q)

    def run_one_q(q_ref, ct_ref, lse_ref, d_ref, carry):
        def step(sq, cc, masked):
            dv_, dk_ = cc
            qs = pl.dslice(sq * block_q, block_q)
            q_f32 = pl.load(q_ref, (qs, slice(None))).astype(jnp.float32)
            do_b16 = pl.load(ct_ref, (qs, slice(None))).astype(jnp.bfloat16)
            lse2 = pl.load(lse_ref, (qs,))
            di = pl.load(d_ref, (qs,))
            qk = dot(q_f32, k_log2_f32.T)
            if masked:
                mask = (sq * block_q + jnp.arange(block_q))[:, None] >= span_k[None, :]
                p = jnp.where(mask, jnp.exp2(qk - lse2[:, None]), 0.0)
            else:
                p = jnp.exp2(qk - lse2[:, None])
            dv_ = dv_ + dot(p.astype(jnp.bfloat16).T, do_b16)
            dp = dot(do_b16, v_b16.T) - di[:, None]
            ds = p * dp
            dk_ = dk_ + dot(ds.astype(jnp.bfloat16).T, q_f32.astype(jnp.bfloat16))
            return dv_, dk_
        if causal:
            lo = lax.div(start_k * block_k, block_q)
            hi_m = jnp.minimum(lax.div((start_k + 1) * block_k + block_q - 1, block_q), total_q)
            carry = lax.fori_loop(lo, hi_m, lambda sq, cc: step(sq, cc, True), carry)
            carry = lax.fori_loop(hi_m, total_q, lambda sq, cc: step(sq, cc, False), carry)
        else:
            carry = lax.fori_loop(0, total_q, lambda sq, cc: step(sq, cc, False), carry)
        return carry

    c = run_one_q(q0_ref, ct0_ref, lse0_ref, d0_ref, (dv, dk))
    c = run_one_q(q1_ref, ct1_ref, lse1_ref, d1_ref, c)
    dv_ref[...] = c[0].astype(dv_ref.dtype)
    dk_ref[...] = c[1].astype(dk_ref.dtype)


def attn_bwd_gqa2_zt(q, k, v, o_bthd, lse2, ct_bthd, causal=True, out_bf16=False, kb_off=0, hybrid=False):
    """Attention backward (gq, gk, gv) from the stored (o, lse2) and the cotangent ct (LB, T, Hq, Dh), for 2
    query heads per key-value head. bf16 dots, or with hybrid=True q k^T in TF32 (fp32 q, k) and the other
    products in bf16. kb_off: offset (layers * B) into q, k, v, o, lse2."""
    LB, T, Hq, D = ct_bthd.shape
    LB_full = q.shape[0]
    Hkv = k.shape[1]
    assert Hq == 2 * Hkv
    g = 2
    warps_dq, stages_dq, warps_kv, stages_kv = 4, 1, 4, 1
    bq1, bk1 = min(64, T), min(64, T)
    bq2, bk2 = min(64, T), min(64, T)
    if hybrid:
        v = v.astype(jnp.bfloat16) if v.dtype != jnp.bfloat16 else v
        ct_bthd = ct_bthd.astype(jnp.bfloat16) if ct_bthd.dtype != jnp.bfloat16 else ct_bthd
        g_dt = jnp.bfloat16 if out_bf16 else jnp.float32
        dq_kern = functools.partial(_bwd_dq_hybrid_fused_delta_k, causal=causal, block_q=bq1, block_k=bk1, block_d=D)
        kv_kern = functools.partial(_bwd_dkdv_hybrid_gqa2_k, causal=causal, block_q=bq2, block_k=bk2, block_d=D)
        tag = f"hyb_{int(out_bf16)}"
    else:
        q = q.astype(jnp.bfloat16) if q.dtype != jnp.bfloat16 else q
        k = k.astype(jnp.bfloat16) if k.dtype != jnp.bfloat16 else k
        v = v.astype(jnp.bfloat16) if v.dtype != jnp.bfloat16 else v
        ct_bthd = ct_bthd.astype(jnp.bfloat16) if ct_bthd.dtype != jnp.bfloat16 else ct_bthd
        o_bthd = o_bthd.astype(jnp.bfloat16) if o_bthd.dtype != jnp.bfloat16 else o_bthd
        g_dt = jnp.bfloat16 if out_bf16 else jnp.float32
        dq_kern = functools.partial(_bwd_dq_fused_delta_k, causal=causal, block_q=bq1, block_k=bk1, block_d=D)
        kv_kern = functools.partial(_bwd_dkdv_gqa2_k, causal=causal, block_q=bq2, block_k=bk2, block_d=D)
        tag = f"1_{int(out_bf16)}"

    # 1. dq and delta
    q_c_blk = pl.BlockSpec((None, None, bq1, D), lambda i, j, h: (j + kb_off, h, i, 0))
    k_c_full = pl.BlockSpec((None, None, T, D), lambda i, j, h: (j + kb_off, h // g, 0, 0))
    o_c_blk = pl.BlockSpec((None, bq1, None, D), lambda i, j, h: (j + kb_off, i, h, 0))
    ct_blk = pl.BlockSpec((None, bq1, None, D), lambda i, j, h: (j, i, h, 0))
    l_c_blk = pl.BlockSpec((None, None, bq1), lambda i, j, h: (j + kb_off, h, i))
    dq_out = pl.BlockSpec((None, None, bq1, D), lambda i, j, h: (j, h, i, 0))
    d_out = pl.BlockSpec((None, None, bq1), lambda i, j, h: (j, h, i))

    dq, delta = pl.pallas_call(
        dq_kern,
        grid=(pl.cdiv(T, bq1), LB, Hq),
        in_specs=[q_c_blk, k_c_full, k_c_full, o_c_blk, ct_blk, l_c_blk],
        out_specs=[dq_out, d_out],
        out_shape=[jax.ShapeDtypeStruct((LB, Hq, T, D), g_dt),
                   jax.ShapeDtypeStruct((LB, Hq, T), jnp.float32)],
        compiler_params=dict(triton=dict(num_warps=warps_dq, num_stages=stages_dq)),
        name=f"tan_bwd_dq_fd_{bq1}_{bk1}_{warps_dq}_{stages_dq}_{tag}_{kb_off}",
    )(q, k, v, o_bthd, ct_bthd, lse2)

    # 2. dk, dv
    q_pair = q.reshape(LB_full, Hkv, 2, T, D)
    ct_pair = ct_bthd.reshape(LB, T, Hkv, 2, D)
    lse_pair = lse2.reshape(LB_full, Hkv, 2, T)
    d_pair = delta.reshape(LB, Hkv, 2, T)

    q0_spec = pl.BlockSpec((None, None, None, T, D), lambda i, j, h: (j + kb_off, h, 0, 0, 0))
    q1_spec = pl.BlockSpec((None, None, None, T, D), lambda i, j, h: (j + kb_off, h, 1, 0, 0))
    ct0_spec = pl.BlockSpec((None, T, None, None, D), lambda i, j, h: (j, 0, h, 0, 0))
    ct1_spec = pl.BlockSpec((None, T, None, None, D), lambda i, j, h: (j, 0, h, 1, 0))
    l0_spec = pl.BlockSpec((None, None, None, T), lambda i, j, h: (j + kb_off, h, 0, 0))
    l1_spec = pl.BlockSpec((None, None, None, T), lambda i, j, h: (j + kb_off, h, 1, 0))
    d0_spec = pl.BlockSpec((None, None, None, T), lambda i, j, h: (j, h, 0, 0))
    d1_spec = pl.BlockSpec((None, None, None, T), lambda i, j, h: (j, h, 1, 0))
    kv_in_spec = pl.BlockSpec((None, None, bk2, D), lambda i, j, h: (j + kb_off, h, i, 0))
    kv_out_spec = pl.BlockSpec((None, None, bk2, D), lambda i, j, h: (j, h, i, 0))

    dk, dv = pl.pallas_call(
        kv_kern,
        grid=(pl.cdiv(T, bk2), LB, Hkv),
        in_specs=[q0_spec, q1_spec, kv_in_spec, kv_in_spec, ct0_spec, ct1_spec, l0_spec, l1_spec, d0_spec, d1_spec],
        out_specs=[kv_out_spec, kv_out_spec],
        out_shape=[jax.ShapeDtypeStruct((LB, Hkv, T, D), g_dt),
                   jax.ShapeDtypeStruct((LB, Hkv, T, D), g_dt)],
        compiler_params=dict(triton=dict(num_warps=warps_kv, num_stages=stages_kv)),
        name=f"tan_bwd_dkdv_gqa2_{bq2}_{bk2}_{warps_kv}_{stages_kv}_{tag}_{kb_off}",
    )(q_pair, q_pair, k, v, ct_pair, ct_pair, lse_pair, lse_pair, d_pair, d_pair)
    return dq, dk, dv


# ==============================================================================
# 3b. Attention with the probabilities P stored at the operating point (TanPC)
# ==============================================================================

def _fwd_cache_p_zt_k(q_ref, k_ref, v_ref, o_ref, p_out_ref, *, block_q, block_k, block_d):
    """Attention forward (q k^T in TF32): output o and the probabilities P."""
    start_q = pl.program_id(0)
    dot = functools.partial(pl.dot, allow_tf32=True)
    q_f32 = q_ref[...].astype(jnp.float32) * LOG2E
    m_i = jnp.full((block_q,), -jnp.inf, jnp.float32)
    l_i = jnp.zeros((block_q,), jnp.float32)
    acc = jnp.zeros((block_q, block_d), jnp.float32)
    span_q = start_q * block_q + jnp.arange(block_q)
    total_k = pl.cdiv(k_ref.shape[0], block_k)
    nf = lax.div(start_q * block_q, block_k)
    up = jnp.minimum(lax.div((start_q + 1) * block_q + block_k - 1, block_k), total_k)

    def p1(sk, c, masked):
        m, l, a = c
        ks = pl.dslice(sk * block_k, block_k)
        k_f32 = pl.load(k_ref, (ks, slice(None))).astype(jnp.float32)
        v_f32 = pl.load(v_ref, (ks, slice(None))).astype(jnp.float32)
        s = dot(q_f32, k_f32.T)
        if masked:
            mask = span_q[:, None] >= (sk * block_k + jnp.arange(block_k))[None, :]
            s = jnp.where(mask, s, -1e9)
        m_new = jnp.maximum(m, jnp.max(s, axis=-1))
        p = jnp.exp2(s - m_new[:, None])
        if masked:
            p = jnp.where(mask, p, 0.0)
        al = jnp.exp2(m - m_new)
        l_new = l * al + jnp.sum(p, axis=-1)
        a_new = a * al[:, None] + dot(p, v_f32)
        return m_new, l_new, a_new

    m_i, l_i, acc = lax.fori_loop(0, nf, lambda sk, cc: p1(sk, cc, False), (m_i, l_i, acc))
    m_i, l_i, acc = lax.fori_loop(nf, up, lambda sk, cc: p1(sk, cc, True), (m_i, l_i, acc))
    o_ref[...] = (acc / l_i[:, None]).astype(o_ref.dtype)
    lse2 = m_i + jnp.log2(l_i)

    def p2(sk, _, masked):
        ks = pl.dslice(sk * block_k, block_k)
        k_f32 = pl.load(k_ref, (ks, slice(None))).astype(jnp.float32)
        s = dot(q_f32, k_f32.T)
        if masked:
            mask = span_q[:, None] >= (sk * block_k + jnp.arange(block_k))[None, :]
            p = jnp.where(mask, jnp.exp2(s - lse2[:, None]), 0.0)
        else:
            p = jnp.exp2(s - lse2[:, None])
        pl.store(p_out_ref, (slice(None), ks), p.astype(p_out_ref.dtype))
        return None

    lax.fori_loop(0, nf, lambda sk, _: p2(sk, _, False), None)
    lax.fori_loop(nf, up, lambda sk, _: p2(sk, _, True), None)


def attn_fwd_cache_p_gqa_zt(q, k, v, p_dtype=jnp.float16):
    """Attention forward at the operating point: o (LB, T, Hq, Dh) in fp32 and P (LB, Hq, T, T) in p_dtype."""
    LB, Hq, T, D = q.shape
    Hkv = k.shape[1]
    assert Hq % Hkv == 0
    g = Hq // Hkv
    bq = min(64, T)
    bk = min(32, T)
    qspec = pl.BlockSpec((None, None, bq, D), lambda i, j, h: (j, h, i, 0))
    kspec = pl.BlockSpec((None, None, T, D), lambda i, j, h: (j, h // g, 0, 0))
    ospec = pl.BlockSpec((None, bq, None, D), lambda i, j, h: (j, i, h, 0))
    pspec = pl.BlockSpec((None, None, bq, T), lambda i, j, h: (j, h, i, 0))
    return pl.pallas_call(
        functools.partial(_fwd_cache_p_zt_k, block_q=bq, block_k=bk, block_d=D),
        grid=(pl.cdiv(T, bq), LB, Hq),
        in_specs=[qspec, kspec, kspec],
        out_specs=[ospec, pspec],
        out_shape=[jax.ShapeDtypeStruct((LB, T, Hq, D), jnp.float32),
                   jax.ShapeDtypeStruct((LB, Hq, T, T), p_dtype)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=1)),
        name=f"tan_fwd_cache_p_{jnp.dtype(p_dtype).name}",
    )(q, k, v)


def _attn_tan_cached_p_zt_k(q_ref, k_ref, v_ref, dq_ref, dk_ref, dv_ref, o_ref, p_ref, do_ref,
                            *, block_q, block_k, block_d):
    """Attention JVP from the stored probabilities P (bf16 dots); P is zero above the diagonal."""
    start_q = pl.program_id(0)
    dot = functools.partial(pl.dot, allow_tf32=True)
    q_b = q_ref[...].astype(jnp.bfloat16)
    dq_b = dq_ref[...].astype(jnp.bfloat16)
    acc_do = jnp.zeros((block_q, block_d), jnp.float32)
    acc_r = jnp.zeros((block_q,), jnp.float32)
    total_k = pl.cdiv(k_ref.shape[0], block_k)
    up = jnp.minimum(lax.div((start_q + 1) * block_q + block_k - 1, block_k), total_k)

    def step(sk, carry):
        ado, ar = carry
        ks = pl.dslice(sk * block_k, block_k)
        k_b = pl.load(k_ref, (ks, slice(None))).astype(jnp.bfloat16)
        v_b = pl.load(v_ref, (ks, slice(None))).astype(jnp.bfloat16)
        dk_b = pl.load(dk_ref, (ks, slice(None))).astype(jnp.bfloat16)
        dv_b = pl.load(dv_ref, (ks, slice(None))).astype(jnp.bfloat16)
        p_raw = pl.load(p_ref, (slice(None), ks))
        p_f32 = p_raw.astype(jnp.float32)
        p_b = p_raw.astype(jnp.bfloat16)
        ds = dot(dq_b, k_b.T) + dot(q_b, dk_b.T)
        pds = p_f32 * ds
        ado = ado + dot(pds.astype(jnp.bfloat16), v_b) + dot(p_b, dv_b)
        ar = ar + jnp.sum(pds, axis=-1)
        return ado, ar

    acc_do, acc_r = lax.fori_loop(0, up, step, (acc_do, acc_r))
    o_val = o_ref[...].astype(jnp.float32)
    do_ref[...] = (acc_do - acc_r[:, None] * o_val).astype(do_ref.dtype)


def attn_tan_cached_p_gqa_zt(q, k, v, dq, dk, dv, o_bthd, P_mat, do_bf16=True, kb_off=0):
    """Attention JVP do (LB, T, Hq, Dh) from the stored P. kb_off: offset (layers * B) into q, k, v, o, P."""
    LB, Hq, T, D = dq.shape
    Hkv = dk.shape[1]
    assert Hq % Hkv == 0
    g = Hq // Hkv
    bq, bk = min(64, T), min(64, T)
    do_dt = jnp.bfloat16 if do_bf16 else jnp.float32
    q_c_spec = pl.BlockSpec((None, None, bq, D), lambda i, j, h: (j + kb_off, h, i, 0))
    k_c_spec = pl.BlockSpec((None, None, T, D), lambda i, j, h: (j + kb_off, h // g, 0, 0))
    dq_spec = pl.BlockSpec((None, None, bq, D), lambda i, j, h: (j, h, i, 0))
    dk_spec = pl.BlockSpec((None, None, T, D), lambda i, j, h: (j, h // g, 0, 0))
    o_c_spec = pl.BlockSpec((None, bq, None, D), lambda i, j, h: (j + kb_off, i, h, 0))
    p_c_spec = pl.BlockSpec((None, None, bq, T), lambda i, j, h: (j + kb_off, h, i, 0))
    do_spec = pl.BlockSpec((None, bq, None, D), lambda i, j, h: (j, i, h, 0))
    return pl.pallas_call(
        functools.partial(_attn_tan_cached_p_zt_k, block_q=bq, block_k=bk, block_d=D),
        grid=(pl.cdiv(T, bq), LB, Hq),
        in_specs=[q_c_spec, k_c_spec, k_c_spec, dq_spec, dk_spec, dk_spec, o_c_spec, p_c_spec],
        out_specs=do_spec,
        out_shape=jax.ShapeDtypeStruct((LB, T, Hq, D), do_dt),
        compiler_params=dict(triton=dict(num_warps=4, num_stages=1)),
        name=f"tan_attn_cp_jvp_{bq}_{bk}_{int(do_bf16)}_{kb_off}",
    )(q, k, v, dq, dk, dv, o_bthd, P_mat)


def _bwd_dq_cached_p_zt_k(k_ref, v_ref, o_ref, ct_ref, p_ref, dq_ref, delta_out_ref,
                          *, block_q, block_k, block_d):
    """Attention backward dq from the stored probabilities P (bf16 dots); also writes delta = sum(o * ct, -1)."""
    start_q = pl.program_id(0)
    dot = functools.partial(pl.dot, allow_tf32=True)
    o_f32 = o_ref[...].astype(jnp.float32)
    ct_f32 = ct_ref[...].astype(jnp.float32)
    do_b = ct_f32.astype(jnp.bfloat16)
    di = jnp.sum(o_f32 * ct_f32, axis=-1)
    delta_out_ref[...] = di
    dq = jnp.zeros((block_q, block_d), jnp.float32)
    total_k = pl.cdiv(k_ref.shape[0], block_k)
    up = jnp.minimum(lax.div((start_q + 1) * block_q + block_k - 1, block_k), total_k)

    def step(sk, dq_):
        ks = pl.dslice(sk * block_k, block_k)
        k_b = pl.load(k_ref, (ks, slice(None))).astype(jnp.bfloat16)
        v_b = pl.load(v_ref, (ks, slice(None))).astype(jnp.bfloat16)
        p_f32 = pl.load(p_ref, (slice(None), ks)).astype(jnp.float32)
        dp = dot(do_b, v_b.T) - di[:, None]
        ds = p_f32 * dp
        return dq_ + dot(ds.astype(jnp.bfloat16), k_b)

    dq = lax.fori_loop(0, up, step, dq)
    dq_ref[...] = dq.astype(dq_ref.dtype)


def _bwd_dkdv_cached_p_gqa2_zt_k(q0_ref, q1_ref, v_ref, ct0_ref, ct1_ref,
                                 p0_ref, p1_ref, d0_ref, d1_ref, dk_ref, dv_ref,
                                 *, block_q, block_k, block_d):
    """Attention backward dk, dv from the stored probabilities P (bf16 dots), both query heads of a key-value
    head in one program."""
    start_k = pl.program_id(0)
    dot = functools.partial(pl.dot, allow_tf32=True)
    v_b = v_ref[...].astype(jnp.bfloat16)
    dv = jnp.zeros((block_k, block_d), jnp.float32)
    dk = jnp.zeros((block_k, block_d), jnp.float32)
    total_q = pl.cdiv(q0_ref.shape[0], block_q)
    lo = lax.div(start_k * block_k, block_q)

    def run_one_q(q_ref, ct_ref, p_ref, d_ref, carry):
        def step(sq, cc):
            dv_, dk_ = cc
            qs = pl.dslice(sq * block_q, block_q)
            q_b = pl.load(q_ref, (qs, slice(None))).astype(jnp.bfloat16)
            do_b = pl.load(ct_ref, (qs, slice(None))).astype(jnp.bfloat16)
            p_raw = pl.load(p_ref, (qs, slice(None)))
            p_f32 = p_raw.astype(jnp.float32)
            p_b = p_raw.astype(jnp.bfloat16)
            di = pl.load(d_ref, (qs,))
            dv_ = dv_ + dot(p_b.T, do_b)
            dp = dot(do_b, v_b.T) - di[:, None]
            ds = p_f32 * dp
            dk_ = dk_ + dot(ds.astype(jnp.bfloat16).T, q_b)
            return dv_, dk_
        return lax.fori_loop(lo, total_q, step, carry)

    c = run_one_q(q0_ref, ct0_ref, p0_ref, d0_ref, (dv, dk))
    c = run_one_q(q1_ref, ct1_ref, p1_ref, d1_ref, c)
    dv_ref[...] = c[0].astype(dv_ref.dtype)
    dk_ref[...] = c[1].astype(dk_ref.dtype)


def attn_bwd_cached_p_gqa2_zt(q, k, v, o_bthd, P_mat, ct_bthd, out_bf16=True, kb_off=0):
    """Attention backward (gq, gk, gv) from the stored probabilities P, for 2 query heads per key-value head.
    kb_off: offset (layers * B) into q, k, v, o, P."""
    LB, T, Hq, D = ct_bthd.shape
    LB_full = q.shape[0]
    Hkv = k.shape[1]
    assert Hq % Hkv == 0 and (Hq // Hkv) == 2
    g = 2
    bq, bk = min(64, T), min(64, T)
    g_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    k_c_full = pl.BlockSpec((None, None, T, D), lambda i, j, h: (j + kb_off, h // g, 0, 0))
    o_c_blk = pl.BlockSpec((None, bq, None, D), lambda i, j, h: (j + kb_off, i, h, 0))
    ct_blk = pl.BlockSpec((None, bq, None, D), lambda i, j, h: (j, i, h, 0))
    p_c_blk = pl.BlockSpec((None, None, bq, T), lambda i, j, h: (j + kb_off, h, i, 0))
    dq_out = pl.BlockSpec((None, None, bq, D), lambda i, j, h: (j, h, i, 0))
    d_out = pl.BlockSpec((None, None, bq), lambda i, j, h: (j, h, i))

    dq, delta = pl.pallas_call(
        functools.partial(_bwd_dq_cached_p_zt_k, block_q=bq, block_k=bk, block_d=D),
        grid=(pl.cdiv(T, bq), LB, Hq),
        in_specs=[k_c_full, k_c_full, o_c_blk, ct_blk, p_c_blk],
        out_specs=[dq_out, d_out],
        out_shape=[jax.ShapeDtypeStruct((LB, Hq, T, D), g_dt),
                   jax.ShapeDtypeStruct((LB, Hq, T), jnp.float32)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=1)),
        name=f"tan_bwd_cp_dq_{bq}_{bk}_{int(out_bf16)}_{kb_off}",
    )(k, v, o_bthd, ct_bthd, P_mat)

    q_pair = q.reshape(LB_full, Hkv, 2, T, D)
    ct_pair = (ct_bthd if ct_bthd.dtype == jnp.bfloat16 else ct_bthd.astype(jnp.bfloat16)).reshape(LB, T, Hkv, 2, D)
    p_pair = P_mat.reshape(LB_full, Hkv, 2, T, T)
    d_pair = delta.reshape(LB, Hkv, 2, T)

    q0s = pl.BlockSpec((None, None, None, T, D), lambda i, j, h: (j + kb_off, h, 0, 0, 0))
    q1s = pl.BlockSpec((None, None, None, T, D), lambda i, j, h: (j + kb_off, h, 1, 0, 0))
    c0s = pl.BlockSpec((None, T, None, None, D), lambda i, j, h: (j, 0, h, 0, 0))
    c1s = pl.BlockSpec((None, T, None, None, D), lambda i, j, h: (j, 0, h, 1, 0))
    p0s = pl.BlockSpec((None, None, None, T, bk), lambda i, j, h: (j + kb_off, h, 0, 0, i))
    p1s = pl.BlockSpec((None, None, None, T, bk), lambda i, j, h: (j + kb_off, h, 1, 0, i))
    d0s = pl.BlockSpec((None, None, None, T), lambda i, j, h: (j, h, 0, 0))
    d1s = pl.BlockSpec((None, None, None, T), lambda i, j, h: (j, h, 1, 0))
    kv_in = pl.BlockSpec((None, None, bk, D), lambda i, j, h: (j + kb_off, h, i, 0))
    kv_out = pl.BlockSpec((None, None, bk, D), lambda i, j, h: (j, h, i, 0))

    dk, dv = pl.pallas_call(
        functools.partial(_bwd_dkdv_cached_p_gqa2_zt_k, block_q=bq, block_k=bk, block_d=D),
        grid=(pl.cdiv(T, bk), LB, Hkv),
        in_specs=[q0s, q1s, kv_in, c0s, c1s, p0s, p1s, d0s, d1s],
        out_specs=[kv_out, kv_out],
        out_shape=[jax.ShapeDtypeStruct((LB, Hkv, T, D), g_dt),
                   jax.ShapeDtypeStruct((LB, Hkv, T, D), g_dt)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=1)),
        name=f"tan_bwd_cp_dkdv_{bq}_{bk}_{int(out_bf16)}_{kb_off}",
    )(q_pair, q_pair, v, ct_pair, ct_pair, p_pair, p_pair, d_pair, d_pair)
    return dq, dk, dv


# ==============================================================================
# 4. SwiGLU at the operating point
# ==============================================================================

def _swiglu_cache_k(gu_ref, spv_s_ref, zh_ref):
    g = pl.load(gu_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    v = pl.load(gu_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    sig = 1.0 / (1.0 + jnp.exp(-g))
    s = g * sig
    sp_v = sig * (1.0 + g * (1.0 - sig)) * v
    pl.store(spv_s_ref, (slice(None), 0, slice(None)), sp_v.astype(spv_s_ref.dtype))
    pl.store(spv_s_ref, (slice(None), 1, slice(None)), s.astype(spv_s_ref.dtype))
    zh_ref[...] = (s * v).astype(zh_ref.dtype)


def swiglu_cache_fwd(gu, B, T, F, cache_bf16=True):
    """SwiGLU at the operating point from gu (K, B*T, 2*F): spv_s (K*B, T, 2, F) holds the derivatives
    [d h / d gate, d h / d up] = [sp_v, s_act], and z_h (K, B, T, F) the output."""
    K = gu.shape[0]
    KB = K * B
    bf = 256 if (F % 256 == 0) else 128
    cdt = jnp.bfloat16 if cache_bf16 else jnp.float32
    bt = 4 if (T % 4 == 0) else 1
    gu_r = gu.reshape(KB, T, 2, F)
    gu_spec = pl.BlockSpec((None, bt, 2, bf), lambda kb, ti, fi: (kb, ti, 0, fi))
    zh_spec = pl.BlockSpec((None, bt, bf), lambda kb, ti, fi: (kb, ti, fi))
    spv_s, zh_r = pl.pallas_call(
        _swiglu_cache_k,
        grid=(KB, T // bt, F // bf),
        in_specs=[gu_spec],
        out_specs=[gu_spec, zh_spec],
        out_shape=[jax.ShapeDtypeStruct((KB, T, 2, F), cdt),
                   jax.ShapeDtypeStruct((KB, T, F), cdt)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_swiglu_cache_{int(cache_bf16)}",
    )(gu_r)
    return spv_s, zh_r.reshape(K, B, T, F)


def _swiglu_jtj_k(spv_s_ref, dgu_ref, dgu_ct_ref):
    sp_v = pl.load(spv_s_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    s = pl.load(spv_s_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    dg = pl.load(dgu_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    dv = pl.load(dgu_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    dh = sp_v * dg + s * dv
    pl.store(dgu_ct_ref, (slice(None), 0, slice(None)), (dh * sp_v).astype(dgu_ct_ref.dtype))
    pl.store(dgu_ct_ref, (slice(None), 1, slice(None)), (dh * s).astype(dgu_ct_ref.dtype))


def swiglu_jtj_fused(spv_s, dgu, B, T, F, out_bf16=True):
    """J^T J of SwiGLU at the operating point, applied to dgu (K, B*T, 2*F)."""
    K = dgu.shape[0]
    N = B * T
    KB = K * B
    bf = 256 if (F % 256 == 0) else 128
    bt = 4 if (T % 4 == 0) else 1
    dt = jnp.bfloat16 if out_bf16 else jnp.float32
    gu_spec = pl.BlockSpec((None, bt, 2, bf), lambda kb, ti, fi: (kb, ti, 0, fi))
    out = pl.pallas_call(
        _swiglu_jtj_k,
        grid=(KB, T // bt, F // bf),
        in_specs=[gu_spec, gu_spec],
        out_specs=gu_spec,
        out_shape=jax.ShapeDtypeStruct((KB, T, 2, F), dt),
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_swiglu_jtj_{int(out_bf16)}",
    )(spv_s, dgu.reshape(KB, T, 2, F))
    return out.reshape(K, N, 2 * F)


def _swiglu_vjp_only_k(spv_s_ref, dhct_ref, dgu_ct_ref):
    sp_v = pl.load(spv_s_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    s = pl.load(spv_s_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    dh = dhct_ref[...].astype(jnp.float32)
    pl.store(dgu_ct_ref, (slice(None), 0, slice(None)), (dh * sp_v).astype(dgu_ct_ref.dtype))
    pl.store(dgu_ct_ref, (slice(None), 1, slice(None)), (dh * s).astype(dgu_ct_ref.dtype))


def swiglu_vjp_only(spv_s, dh_ct, B, T, F, out_bf16=True):
    """Transposed JVP of SwiGLU at the operating point: [dh_ct * sp_v, dh_ct * s_act]."""
    K = dh_ct.shape[0]
    N = B * T
    KB = K * B
    bf = 256 if (F % 256 == 0) else 128
    bt = 4 if (T % 4 == 0) else 1
    dt = jnp.bfloat16 if out_bf16 else jnp.float32
    gu_spec = pl.BlockSpec((None, bt, 2, bf), lambda kb, ti, fi: (kb, ti, 0, fi))
    dh_spec = pl.BlockSpec((None, bt, bf), lambda kb, ti, fi: (kb, ti, fi))
    out = pl.pallas_call(
        _swiglu_vjp_only_k,
        grid=(KB, T // bt, F // bf),
        in_specs=[gu_spec, dh_spec],
        out_specs=gu_spec,
        out_shape=jax.ShapeDtypeStruct((KB, T, 2, F), dt),
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_swiglu_vjp_{int(out_bf16)}",
    )(spv_s, dh_ct.reshape(KB, T, F))
    return out.reshape(K, N, 2 * F)


# ==============================================================================
# 5. Errors and heavy-ball updates
# ==============================================================================

def _swiglu_tan_hb_bf16_k(spv_s_ref, dgu_ref, uh_ref, uhp_ref, dhf_ref, r_ref, al_ref, mu_ref,
                          dgu_ct_ref, uh_new_ref, uh_new16_ref):
    """SwiGLU edge a -> h: error e_h, its transposed JVP, and the heavy-ball update of u_h (fp32 and bf16)."""
    sp_v = pl.load(spv_s_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    s = pl.load(spv_s_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    dg = pl.load(dgu_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    dv = pl.load(dgu_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    uh = uh_ref[...].astype(jnp.float32)
    uhp = uhp_ref[...].astype(jnp.float32)
    dhf = dhf_ref[...].astype(jnp.float32)
    r = pl.load(r_ref, (0,)).astype(jnp.float32)
    al = pl.load(al_ref, (0,)).astype(jnp.float32)
    mu = pl.load(mu_ref, (0,)).astype(jnp.float32)

    eh = uh - r * (sp_v * dg + s * dv)
    reh = r * eh
    pl.store(dgu_ct_ref, (slice(None), 0, slice(None)), (reh * sp_v).astype(dgu_ct_ref.dtype))
    pl.store(dgu_ct_ref, (slice(None), 1, slice(None)), (reh * s).astype(dgu_ct_ref.dtype))
    un = uh + mu * (uh - uhp) - al * (eh - dhf)
    uh_new_ref[...] = un
    uh_new16_ref[...] = un.astype(jnp.bfloat16)


def _swiglu_tan_hb_bf16_probe_k(spv_s_ref, dgu_ref, uh_ref, uhp_ref, dhf_ref, r_ref, al_ref, mu_ref,
                                dgu_ct_ref, uh_new_ref, uh_new16_ref, eh_ref):
    """As _swiglu_tan_hb_bf16_k, and also writes e_h."""
    sp_v = pl.load(spv_s_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    s = pl.load(spv_s_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    dg = pl.load(dgu_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    dv = pl.load(dgu_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    uh = uh_ref[...].astype(jnp.float32)
    uhp = uhp_ref[...].astype(jnp.float32)
    dhf = dhf_ref[...].astype(jnp.float32)
    r = pl.load(r_ref, (0,)).astype(jnp.float32)
    al = pl.load(al_ref, (0,)).astype(jnp.float32)
    mu = pl.load(mu_ref, (0,)).astype(jnp.float32)

    eh = uh - r * (sp_v * dg + s * dv)
    reh = r * eh
    pl.store(dgu_ct_ref, (slice(None), 0, slice(None)), (reh * sp_v).astype(dgu_ct_ref.dtype))
    pl.store(dgu_ct_ref, (slice(None), 1, slice(None)), (reh * s).astype(dgu_ct_ref.dtype))
    un = uh + mu * (uh - uhp) - al * (eh - dhf)
    uh_new_ref[...] = un
    uh_new16_ref[...] = un.astype(jnp.bfloat16)
    eh_ref[...] = eh


def swiglu_tan_hb_fused(spv_s, dgu, u_h, u_h_prev, dh_f, r_a2h, al_h, mu, out_bf16=True, emit_eh=False, kb_off=0):
    """SwiGLU edge a -> h at the cached operating point and heavy-ball update of u_h.
    dgu: JVP of the gate/up projections; dh_f: the h-part of the gradient from the edge h -> f; mu: momentum,
    scalar or (B,). Returns (dgu_ct, new u_h, new u_h in bf16[, e_h]). kb_off: offset (layers * B) into spv_s.
    """
    K, B, T, F = u_h.shape
    N = B * T
    KB = K * B
    bf = 256 if (F % 256 == 0) else 128
    bt = 4 if (T % 4 == 0) else 1
    dgu_r = dgu.reshape(KB, T, 2, F)
    uh_r = u_h.reshape(KB, T, F)
    uhp_r = u_h_prev.reshape(KB, T, F)
    dhf_r = dh_f.reshape(KB, T, F)
    r_r = r_a2h.reshape(KB)
    al_r = al_h.reshape(KB)
    mu_arr = jnp.broadcast_to(jnp.asarray(mu, jnp.float32), (B,))
    ct_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    spv_spec = pl.BlockSpec((None, bt, 2, bf), lambda kb, ti, fi: (kb + kb_off, ti, 0, fi))
    gu_spec = pl.BlockSpec((None, bt, 2, bf), lambda kb, ti, fi: (kb, ti, 0, fi))
    uh_spec = pl.BlockSpec((None, bt, bf), lambda kb, ti, fi: (kb, ti, fi))
    r_spec = pl.BlockSpec((1,), lambda kb, ti, fi: (kb,))
    smu = pl.BlockSpec((1,), lambda kb, ti, fi: (kb % B,))

    if emit_eh:
        dgu_ct_r, uh_new_r, uh_new16_r, eh_r = pl.pallas_call(
            _swiglu_tan_hb_bf16_probe_k,
            grid=(KB, T // bt, F // bf),
            in_specs=[spv_spec, gu_spec, uh_spec, uh_spec, uh_spec, r_spec, r_spec, smu],
            out_specs=[gu_spec, uh_spec, uh_spec, uh_spec],
            out_shape=[jax.ShapeDtypeStruct((KB, T, 2, F), ct_dt),
                       jax.ShapeDtypeStruct((KB, T, F), jnp.float32),
                       jax.ShapeDtypeStruct((KB, T, F), jnp.bfloat16),
                       jax.ShapeDtypeStruct((KB, T, F), jnp.float32)],
            compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
            name=f"tan_swiglu_hb16_p_{int(out_bf16)}_{kb_off}",
        )(spv_s, dgu_r, uh_r, uhp_r, dhf_r, r_r, al_r, mu_arr)
        return (dgu_ct_r.reshape(K, N, 2 * F), uh_new_r.reshape(K, B, T, F),
                uh_new16_r.reshape(K, B, T, F), eh_r.reshape(K, B, T, F))

    dgu_ct_r, uh_new_r, uh_new16_r = pl.pallas_call(
        _swiglu_tan_hb_bf16_k,
        grid=(KB, T // bt, F // bf),
        in_specs=[spv_spec, gu_spec, uh_spec, uh_spec, uh_spec, r_spec, r_spec, smu],
        out_specs=[gu_spec, uh_spec, uh_spec],
        out_shape=[jax.ShapeDtypeStruct((KB, T, 2, F), ct_dt),
                   jax.ShapeDtypeStruct((KB, T, F), jnp.float32),
                   jax.ShapeDtypeStruct((KB, T, F), jnp.bfloat16)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_swiglu_hb16_{int(out_bf16)}_{kb_off}",
    )(spv_s, dgu_r, uh_r, uhp_r, dhf_r, r_r, al_r, mu_arr)
    return dgu_ct_r.reshape(K, N, 2 * F), uh_new_r.reshape(K, B, T, F), uh_new16_r.reshape(K, B, T, F)


# ==============================================================================
# 6. Errors of the attention and MLP-output edges, RMSNorm backward fused with the heavy-ball updates
# ==============================================================================

def _attn_err_compact_k(ua_ref, up_ref, dub_ref, r_ref, ea_ref, cto_ref, *, br):
    """e_a = u_a - r (u_prev + br du_branch) and ct_o_in = br r e_a."""
    ua = ua_ref[...].astype(jnp.float32)
    up = up_ref[...].astype(jnp.float32)
    dub = dub_ref[...].astype(jnp.float32)
    r = pl.load(r_ref, (0,)).astype(jnp.float32)
    ea = ua - r * (up + br * dub)
    ea_ref[...] = ea
    cto_ref[...] = ((br * r) * ea).astype(cto_ref.dtype)


def attn_err_compact(u_a, u_prev, du_branch, r_f2a, branch_scale=1.0, ct_bf16=True, ua_off=0, up_off=0):
    """Error at the a vertices and the cotangent of the attention output (times r_f2a and the branch scale).
    ua_off, up_off: layer offsets into u_a and u_prev, so that no slice is copied."""
    K, B, T, D = du_branch.shape
    K_ua, K_up = u_a.shape[0], u_prev.shape[0]
    N = B * T
    KB = K * B
    bd = 256 if (D % 256 == 0) else 128
    bt = 4 if (T % 4 == 0) else 1
    dt_ct = jnp.bfloat16 if ct_bf16 else jnp.float32
    s_ua = pl.BlockSpec((None, bt, bd), lambda kb, ti, di: (kb + ua_off * B, ti, di))
    s_up = pl.BlockSpec((None, bt, bd), lambda kb, ti, di: (kb + up_off * B, ti, di))
    s3 = pl.BlockSpec((None, bt, bd), lambda kb, ti, di: (kb, ti, di))
    sr = pl.BlockSpec((1,), lambda kb, ti, di: (kb,))
    ea_r, cto_r = pl.pallas_call(
        functools.partial(_attn_err_compact_k, br=float(branch_scale)),
        grid=(KB, T // bt, D // bd),
        in_specs=[s_ua, s_up, s3, sr],
        out_specs=[s3, s3],
        out_shape=[jax.ShapeDtypeStruct((KB, T, D), jnp.float32),
                   jax.ShapeDtypeStruct((KB, T, D), dt_ct)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_attn_err_c_{int(ct_bf16)}_{ua_off}_{up_off}",
    )(u_a.reshape(K_ua * B, T, D), u_prev.reshape(K_up * B, T, D), du_branch.reshape(KB, T, D), r_f2a.reshape(KB))
    return ea_r.reshape(K, B, T, D), cto_r.reshape(K, N, D)


def _mlp_out_err_compact_k(uf_ref, ua_ref, dfb_ref, raf_ref, rhf_ref, ef_ref, refh_ref, *, br):
    """e_f = u_f - raf u_a - rhf br df_branch and re_fh_in = rhf br e_f."""
    uf = uf_ref[...].astype(jnp.float32)
    ua = ua_ref[...].astype(jnp.float32)
    dfb = dfb_ref[...].astype(jnp.float32)
    raf = pl.load(raf_ref, (0,)).astype(jnp.float32)
    rhf = pl.load(rhf_ref, (0,)).astype(jnp.float32)
    ef = uf - raf * ua - (rhf * br) * dfb
    ef_ref[...] = ef
    refh_ref[...] = ((rhf * br) * ef).astype(refh_ref.dtype)


def mlp_out_err_compact(u_f, u_a, df_branch, r_a2f, r_h2f, branch_scale=1.0, ct_bf16=True):
    """Error at the f vertices and the cotangent of the MLP output (times r_h2f and the branch scale)."""
    K, B, T, D = u_f.shape
    N = B * T
    KB = K * B
    bd = 256 if (D % 256 == 0) else 128
    bt = 4 if (T % 4 == 0) else 1
    dt_ct = jnp.bfloat16 if ct_bf16 else jnp.float32
    s3 = pl.BlockSpec((None, bt, bd), lambda kb, ti, di: (kb, ti, di))
    sr = pl.BlockSpec((1,), lambda kb, ti, di: (kb,))
    ef_r, refh_r = pl.pallas_call(
        functools.partial(_mlp_out_err_compact_k, br=float(branch_scale)),
        grid=(KB, T // bt, D // bd),
        in_specs=[s3, s3, s3, sr, sr],
        out_specs=[s3, s3],
        out_shape=[jax.ShapeDtypeStruct((KB, T, D), jnp.float32),
                   jax.ShapeDtypeStruct((KB, T, D), dt_ct)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_mlp_err_c_{int(ct_bf16)}",
    )(u_f.reshape(KB, T, D), u_a.reshape(KB, T, D), df_branch.reshape(KB, T, D),
      r_a2f.reshape(KB), r_h2f.reshape(KB))
    return ef_r.reshape(K, B, T, D), refh_r.reshape(K, N, D)


def _rmsnorm_bwd_hb_ua_k(dct_ref, uraw_ref, rstd_ref, g_ref, ua_ref, upa_ref, ear_ref, ef_ref,
                         raf_ref, al_ref, mu_ref, out_ref, *, D_real):
    """Gradient at a: e_a - (RMSNorm backward of the SwiGLU cotangent) - r_a2f e_f, and the heavy-ball update.
    Layer 0 has no attention error stored (e_a = u_a there)."""
    k = pl.program_id(0)
    dct = dct_ref[...].astype(jnp.float32)
    u_raw = uraw_ref[...].astype(jnp.float32)
    rstd = rstd_ref[...].astype(jnp.float32)
    g = g_ref[...].astype(jnp.float32)
    invD = jnp.float32(1.0 / D_real)
    d = dct * g
    da_h = rstd * (d - u_raw * (jnp.sum(d * u_raw) * invD))

    ua = ua_ref[...].astype(jnp.float32)
    upa = upa_ref[...].astype(jnp.float32)
    ear = ear_ref[...].astype(jnp.float32)
    ef = ef_ref[...].astype(jnp.float32)
    raf = pl.load(raf_ref, (0,)).astype(jnp.float32)
    al = pl.load(al_ref, (0,)).astype(jnp.float32)
    mu = pl.load(mu_ref, (0,)).astype(jnp.float32)

    ea = jnp.where(k == 0, ua, ear)
    ga = ea - da_h - raf * ef
    out_ref[...] = ua + mu * (ua - upa) - al * ga


def rmsnorm_bwd_hb_ua_fused(du2_ct, u2_raw, rstd2, ln2_g, ua, upa, e_a_rest, e_f,
                            r_a2f, al_a, mu, k_off=0):
    """Heavy-ball update of u_a on layers [k_off, k_off + K) at the cached operating point."""
    K, B, T, D = ua.shape
    N = B * T
    mu_b = jnp.broadcast_to(jnp.asarray(mu, jnp.float32), (B,))
    if K == 1:
        # Single active layer (first wavefront stage): no attention edge, e_a = u_a
        da_h = triton_rmsnorm_bwd_frozen(du2_ct, u2_raw, rstd2, ln2_g, k_off=k_off)
        da_f = r_a2f[:, :, None, None] * e_f
        mu4 = mu_b[None, :, None, None]
        return ua + mu4 * (ua - upa) - al_a[:, :, None, None] * (ua - da_h - da_f)

    L_full = u2_raw.shape[0]
    d2 = du2_ct.reshape(K, N, D)
    ur2 = u2_raw.reshape(L_full, N, D)
    r2 = rstd2.reshape(L_full, N)
    ua2 = ua.reshape(K, N, D)
    upa2 = upa.reshape(K, N, D)
    ear2 = e_a_rest.reshape(K - 1, N, D)
    ef2 = e_f.reshape(K, N, D)
    raf2 = r_a2f.reshape(K * B)
    al2 = al_a.reshape(K * B)

    s_k = pl.BlockSpec((None, None, D), lambda k, n: (k, n, 0))
    s_c = pl.BlockSpec((None, None, D), lambda k, n: (k + k_off, n, 0))
    s_ear = pl.BlockSpec((None, None, D), lambda k, n: (jnp.maximum(k - 1, 0), n, 0))
    s_g = pl.BlockSpec((None, D), lambda k, n: (k, 0))
    s_rs = pl.BlockSpec((None, None), lambda k, n: (k + k_off, n))
    s_kb = pl.BlockSpec((1,), lambda k, n: (k * B + (n // T),))
    s_b = pl.BlockSpec((1,), lambda k, n: (n // T,))

    out = pl.pallas_call(
        functools.partial(_rmsnorm_bwd_hb_ua_k, D_real=D),
        grid=(K, N),
        in_specs=[s_k, s_c, s_rs, s_g, s_k, s_k, s_ear, s_k, s_kb, s_kb, s_b],
        out_specs=s_k,
        out_shape=jax.ShapeDtypeStruct((K, N, D), jnp.float32),
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_rmsbwd_hb_ua_{K}_{k_off}",
    )(d2, ur2, r2, ln2_g, ua2, upa2, ear2, ef2, raf2, al2, mu_b)
    return out.reshape(K, B, T, D)


def _rmsnorm_bwd_hb_uf_k(dct_ref, uraw_ref, rstd_ref, g_ref, uf_ref, upf_ref, ef_ref, ear_ref,
                         rf2a_ref, gc_ref, al_ref, mu_ref, out_ref, *, K_last, D_real):
    """Gradient at f: e_f - r_f2a e_a(next layer) - (RMSNorm backward of the attention cotangent), or e_f + the
    cost gradient at the last layer, and the heavy-ball update."""
    k = pl.program_id(0)
    dct = dct_ref[...].astype(jnp.float32)
    u_raw = uraw_ref[...].astype(jnp.float32)
    rstd = rstd_ref[...].astype(jnp.float32)
    g = g_ref[...].astype(jnp.float32)
    invD = jnp.float32(1.0 / D_real)
    d = dct * g
    dv_ct = rstd * (d - u_raw * (jnp.sum(d * u_raw) * invD))

    uf = uf_ref[...].astype(jnp.float32)
    upf = upf_ref[...].astype(jnp.float32)
    ef = ef_ref[...].astype(jnp.float32)
    ear = ear_ref[...].astype(jnp.float32)
    rf2a = pl.load(rf2a_ref, (0,)).astype(jnp.float32)
    gc = gc_ref[...].astype(jnp.float32)
    al = pl.load(al_ref, (0,)).astype(jnp.float32)
    mu = pl.load(mu_ref, (0,)).astype(jnp.float32)

    g_prev = rf2a * ear + dv_ct
    gf = jnp.where(k == K_last, ef + gc, ef - g_prev)
    out_ref[...] = uf + mu * (uf - upf) - al * gf


def rmsnorm_bwd_hb_uf_fused(du1_ct, u1_raw, rstd1, ln1_g_a, uf, upf, e_f, e_a_rest,
                            r_f2a_a, gC_scaled, al_f, mu, a_off=1):
    """Heavy-ball update of u_f on K >= 2 layers at the cached operating point.
    du1_ct, ln1_g_a, e_a_rest, r_f2a_a cover the K - 1 attention edges (layers [a_off, L)); u1_raw and rstd1 are
    full depth.
    """
    K, B, T, D = uf.shape
    N = B * T
    mu_b = jnp.broadcast_to(jnp.asarray(mu, jnp.float32), (B,))

    Km1 = K - 1
    L_full = u1_raw.shape[0]
    d2 = du1_ct.reshape(Km1, N, D)
    ur2 = u1_raw.reshape(L_full, N, D)
    r2 = rstd1.reshape(L_full, N)
    uf2 = uf.reshape(K, N, D)
    upf2 = upf.reshape(K, N, D)
    ef2 = e_f.reshape(K, N, D)
    ear2 = e_a_rest.reshape(Km1, N, D)
    rf2 = r_f2a_a.reshape(Km1 * B)
    gc2 = gC_scaled.reshape(N, D)
    al2 = al_f.reshape(K * B)

    s_k = pl.BlockSpec((None, None, D), lambda k, n: (k, n, 0))
    s_km1 = pl.BlockSpec((None, None, D), lambda k, n: (jnp.minimum(k, Km1 - 1), n, 0))
    s_c = pl.BlockSpec((None, None, D), lambda k, n: (jnp.minimum(k, Km1 - 1) + a_off, n, 0))
    s_rs = pl.BlockSpec((None, None), lambda k, n: (jnp.minimum(k, Km1 - 1) + a_off, n))
    s_ga = pl.BlockSpec((None, D), lambda k, n: (jnp.minimum(k, Km1 - 1), 0))
    s_rf = pl.BlockSpec((1,), lambda k, n: (jnp.minimum(k, Km1 - 1) * B + (n // T),))
    s_gc = pl.BlockSpec((None, D), lambda k, n: (n, 0))
    s_kb = pl.BlockSpec((1,), lambda k, n: (k * B + (n // T),))
    s_b = pl.BlockSpec((1,), lambda k, n: (n // T,))

    out = pl.pallas_call(
        functools.partial(_rmsnorm_bwd_hb_uf_k, K_last=Km1, D_real=D),
        grid=(K, N),
        in_specs=[s_km1, s_c, s_rs, s_ga, s_k, s_k, s_k, s_km1, s_rf, s_gc, s_kb, s_b],
        out_specs=s_k,
        out_shape=jax.ShapeDtypeStruct((K, N, D), jnp.float32),
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"tan_rmsbwd_hb_uf_{K}_{a_off}",
    )(d2, ur2, r2, ln1_g_a, uf2, upf2, ef2, ear2, rf2, gc2, al2, mu_b)
    return out.reshape(K, B, T, D)
