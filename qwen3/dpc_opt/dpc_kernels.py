"""Pallas/Triton kernels for ΔPC on Qwen3-0.6B (Appendix E).

Unlike TanPC, nothing from the forward pass is stored: each kernel recomputes the forward activations it needs
(RMSNorm, attention, SwiGLU) at the current vertex values z. The kernels shared with TanPC are in
../tanpc_opt/tanpc_kernels.py. Layer offsets (z_off, u_off) index full-depth arrays inside the kernels, so that no
slice is copied.
"""
import functools
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

LOG2E = 1.4426950408889634
MASK_VAL = -1.0e9


# ==============================================================================
# 1. RMSNorm forward and JVP at the current z
# ==============================================================================

def _tri_rmsnorm_fj_off_k(z_ref, u_ref, g_ref, uo_ref, duo_ref, rstd_ref, *, eps, D_real):
    z = z_ref[...].astype(jnp.float32)
    u = u_ref[...].astype(jnp.float32)
    g = g_ref[...].astype(jnp.float32)
    invD = jnp.float32(1.0 / D_real)
    rstd = lax.rsqrt(jnp.sum(z * z) * invD + jnp.float32(eps))
    xhat = z * rstd
    dxhat = rstd * (u - xhat * (jnp.sum(u * xhat) * invD))
    uo_ref[...] = (xhat * g).astype(uo_ref.dtype)
    duo_ref[...] = (dxhat * g).astype(duo_ref.dtype)
    rstd_ref[...] = rstd


def triton_rmsnorm_fwd_jvp_off(z, u, g, eps=1e-6, u_bf16=False, du_bf16=False,
                               n_layers=None, z_off=0, u_off=0):
    """RMSNorm (times the gain g (K, D)) and its JVP, on layers [z_off, z_off + K) of z and [u_off, u_off + K)
    of u. Returns u_in, du_in of shape (K, B*T, D) and rstd (K, B, T, 1)."""
    Lz, B, T, D = z.shape
    Lu = u.shape[0]
    K = Lz if n_layers is None else n_layers
    N = B * T
    z2 = z.reshape(Lz, N, D)
    u2 = u.reshape(Lu, N, D)
    sz = pl.BlockSpec((None, None, D), lambda k, n: (k + z_off, n, 0))
    su = pl.BlockSpec((None, None, D), lambda k, n: (k + u_off, n, 0))
    sg = pl.BlockSpec((None, D), lambda k, n: (k, 0))
    so = pl.BlockSpec((None, None, D), lambda k, n: (k, n, 0))
    sr = pl.BlockSpec((None, None), lambda k, n: (k, n))
    udt = jnp.bfloat16 if u_bf16 else jnp.float32
    dudt = jnp.bfloat16 if du_bf16 else jnp.float32

    u_in, du_in, rstd = pl.pallas_call(
        functools.partial(_tri_rmsnorm_fj_off_k, eps=float(eps), D_real=D),
        grid=(K, N),
        in_specs=[sz, su, sg],
        out_specs=[so, so, sr],
        out_shape=[jax.ShapeDtypeStruct((K, N, D), udt),
                   jax.ShapeDtypeStruct((K, N, D), dudt),
                   jax.ShapeDtypeStruct((K, N), jnp.float32)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"live_rmsnorm_fj_{K}_{z_off}_{u_off}_{int(u_bf16)}_{int(du_bf16)}",
    )(z2, u2, g)
    return u_in.reshape(K, N, D), du_in.reshape(K, N, D), rstd.reshape(K, B, T, 1)


# ==============================================================================
# 2. Attention forward and JVP at the current z
# ==============================================================================

def _fwd_jvp_hybrid_zt_k(q_ref, k_ref, v_ref, dq_ref, dk_ref, dv_ref, o_ref, lse2_ref, do_ref,
                         *, causal, block_q, block_k, block_d):
    """Attention forward and JVP: q k^T inside the exponential in TF32, the other products in bf16."""
    start_q = pl.program_id(0)
    dot = functools.partial(pl.dot, allow_tf32=True)
    q_f32 = q_ref[...].astype(jnp.float32)
    q_log2_f32 = q_f32 * jnp.float32(LOG2E)
    q_16 = q_f32.astype(jnp.bfloat16)
    dq_16 = dq_ref[...].astype(jnp.bfloat16)
    m_i = jnp.full((block_q,), -float("inf"), jnp.float32)
    l_i = jnp.zeros((block_q,), jnp.float32)
    acc_o = jnp.zeros((block_q, block_d), jnp.float32)
    acc_do = jnp.zeros((block_q, block_d), jnp.float32)
    acc_r = jnp.zeros((block_q,), jnp.float32)
    span_q = start_q * block_q + jnp.arange(block_q)

    def step(sk, carry, masked):
        m_p, l_p, ao, ado, ar = carry
        ks = pl.dslice(sk * block_k, block_k)
        k_f32 = pl.load(k_ref, (ks, slice(None))).astype(jnp.float32)
        k_16 = k_f32.astype(jnp.bfloat16)
        v_16 = pl.load(v_ref, (ks, slice(None))).astype(jnp.bfloat16)
        dk_16 = pl.load(dk_ref, (ks, slice(None))).astype(jnp.bfloat16)
        dv_16 = pl.load(dv_ref, (ks, slice(None))).astype(jnp.bfloat16)

        # q k^T in TF32
        s = dot(q_log2_f32, k_f32.T)
        # tangent of q k^T in bf16
        ds = dot(dq_16, k_16.T) + dot(q_16, dk_16.T)
        if masked:
            mask = span_q[:, None] >= (sk * block_k + jnp.arange(block_k))[None, :]
            s = jnp.where(mask, s, MASK_VAL)
        m_n = jnp.maximum(m_p, jnp.max(s, axis=-1))
        corr = jnp.exp2(m_p - m_n)
        p = jnp.exp2(s - m_n[:, None])
        if masked:
            p = jnp.where(mask, p, 0.0)
        pds = p * ds
        l_n = corr * l_p + jnp.sum(p, axis=-1)
        p_16 = p.astype(jnp.bfloat16)
        ao = corr[:, None] * ao + dot(p_16, v_16)
        ado = corr[:, None] * ado + dot(pds.astype(jnp.bfloat16), v_16) + dot(p_16, dv_16)
        ar = corr * ar + jnp.sum(pds, axis=-1)
        return m_n, l_n, ao, ado, ar

    c = (m_i, l_i, acc_o, acc_do, acc_r)
    total_k = pl.cdiv(k_ref.shape[0], block_k)
    if causal:
        nf = lax.div(start_q * block_q, block_k)
        up = jnp.minimum(lax.div((start_q + 1) * block_q + block_k - 1, block_k), total_k)
        c = lax.fori_loop(0, nf, lambda sk, cc: step(sk, cc, False), c)
        c = lax.fori_loop(nf, up, lambda sk, cc: step(sk, cc, True), c)
    else:
        c = lax.fori_loop(0, total_k, lambda sk, cc: step(sk, cc, False), c)
    m_i, l_i, acc_o, acc_do, acc_r = c
    inv_l = 1.0 / l_i
    o = acc_o * inv_l[:, None]
    o_ref[...] = o.astype(o_ref.dtype)
    lse2_ref[...] = m_i + jnp.log2(l_i)
    do_ref[...] = ((acc_do - acc_r[:, None] * o) * inv_l[:, None]).astype(do_ref.dtype)


def attn_fwd_jvp_hybrid_gqa_zt(q, k, v, dq, dk, dv, causal=True, do_bf16=True):
    """Attention forward and JVP on (LB, H, T, Dh) inputs, with q k^T in TF32 and the other products in bf16:
    q, k arrive in fp32 (exact TF32 q@k^T in exp2); v, dq, dk, dv cast to bf16 for linear dots.
    Returns: o (LB, T, Hq, Dh) fp32, lse2 (LB, Hq, T) fp32, do (LB, T, Hq, Dh) bf16/fp32.
    """
    LB, Hq, T, D = q.shape
    Hkv = k.shape[1]
    assert Hq % Hkv == 0
    g = Hq // Hkv
    q = q.astype(jnp.float32) if q.dtype != jnp.float32 else q
    k = k.astype(jnp.float32) if k.dtype != jnp.float32 else k
    v16 = v.astype(jnp.bfloat16) if v.dtype != jnp.bfloat16 else v
    dq16 = dq.astype(jnp.bfloat16) if dq.dtype != jnp.bfloat16 else dq
    dk16 = dk.astype(jnp.bfloat16) if dk.dtype != jnp.bfloat16 else dk
    dv16 = dv.astype(jnp.bfloat16) if dv.dtype != jnp.bfloat16 else dv

    bq = min(64 if D <= 128 else 32, T)
    bk = min(32, T)
    n_stages = 1 if D >= 128 else 2
    do_dt = jnp.bfloat16 if do_bf16 else jnp.float32

    qspec = pl.BlockSpec((None, None, bq, D), lambda i, j, h: (j, h, i, 0))
    kspec = pl.BlockSpec((None, None, T, D), lambda i, j, h: (j, h // g, 0, 0))
    ospec = pl.BlockSpec((None, bq, None, D), lambda i, j, h: (j, i, h, 0))
    lspec = pl.BlockSpec((None, None, bq), lambda i, j, h: (j, h, i))

    return pl.pallas_call(
        functools.partial(_fwd_jvp_hybrid_zt_k, causal=causal, block_q=bq, block_k=bk, block_d=D),
        grid=(pl.cdiv(T, bq), LB, Hq),
        in_specs=[qspec, kspec, kspec, qspec, kspec, kspec],
        out_specs=[ospec, lspec, ospec],
        out_shape=[jax.ShapeDtypeStruct((LB, T, Hq, D), jnp.float32),
                   jax.ShapeDtypeStruct((LB, Hq, T), jnp.float32),
                   jax.ShapeDtypeStruct((LB, T, Hq, D), do_dt)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=n_stages)),
        name=f"live_attn_fj_hyb_zt_{int(do_bf16)}",
    )(q, k, v16, dq16, dk16, dv16)


# ==============================================================================
# 3. SwiGLU edge a -> h and heavy-ball update of u_h
# ==============================================================================

def _swiglu_live_hb_bf16_k(gu_ref, dgu_ref, uh_ref, uhp_ref, dhf_ref, r_ref, al_ref, mu_ref,
                           dgu_ct_ref, uh_new_ref, uh_new16_ref):
    """SwiGLU at the current gate/up activations gu: error e_h, its transposed JVP, and the heavy-ball update of
    u_h (fp32 and bf16)."""
    g = pl.load(gu_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    v = pl.load(gu_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    dg = pl.load(dgu_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    dv = pl.load(dgu_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    uh = uh_ref[...].astype(jnp.float32)
    uhp = uhp_ref[...].astype(jnp.float32)
    dhf = dhf_ref[...].astype(jnp.float32)
    r = pl.load(r_ref, (0,)).astype(jnp.float32)
    al = pl.load(al_ref, (0,)).astype(jnp.float32)
    mu = pl.load(mu_ref, (0,)).astype(jnp.float32)

    sig = 1.0 / (1.0 + jnp.exp(-g))
    s = g * sig
    sp_v = sig * (1.0 + g * (1.0 - sig)) * v
    eh = uh - r * (sp_v * dg + s * dv)
    reh = r * eh
    pl.store(dgu_ct_ref, (slice(None), 0, slice(None)), (reh * sp_v).astype(dgu_ct_ref.dtype))
    pl.store(dgu_ct_ref, (slice(None), 1, slice(None)), (reh * s).astype(dgu_ct_ref.dtype))
    un = uh + mu * (uh - uhp) - al * (eh - dhf)
    uh_new_ref[...] = un
    uh_new16_ref[...] = un.astype(jnp.bfloat16)


def _swiglu_live_hb_bf16_probe_k(gu_ref, dgu_ref, uh_ref, uhp_ref, dhf_ref, r_ref, al_ref, mu_ref,
                                 dgu_ct_ref, uh_new_ref, uh_new16_ref, eh_ref):
    """As _swiglu_live_hb_bf16_k, and also writes e_h."""
    g = pl.load(gu_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    v = pl.load(gu_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    dg = pl.load(dgu_ref, (slice(None), 0, slice(None))).astype(jnp.float32)
    dv = pl.load(dgu_ref, (slice(None), 1, slice(None))).astype(jnp.float32)
    uh = uh_ref[...].astype(jnp.float32)
    uhp = uhp_ref[...].astype(jnp.float32)
    dhf = dhf_ref[...].astype(jnp.float32)
    r = pl.load(r_ref, (0,)).astype(jnp.float32)
    al = pl.load(al_ref, (0,)).astype(jnp.float32)
    mu = pl.load(mu_ref, (0,)).astype(jnp.float32)

    sig = 1.0 / (1.0 + jnp.exp(-g))
    s = g * sig
    sp_v = sig * (1.0 + g * (1.0 - sig)) * v
    eh = uh - r * (sp_v * dg + s * dv)
    reh = r * eh
    pl.store(dgu_ct_ref, (slice(None), 0, slice(None)), (reh * sp_v).astype(dgu_ct_ref.dtype))
    pl.store(dgu_ct_ref, (slice(None), 1, slice(None)), (reh * s).astype(dgu_ct_ref.dtype))
    un = uh + mu * (uh - uhp) - al * (eh - dhf)
    uh_new_ref[...] = un
    uh_new16_ref[...] = un.astype(jnp.bfloat16)
    eh_ref[...] = eh


def swiglu_live_hb_fused(gu, dgu, u_h, u_h_prev, dh_f, r_a2h, al_h, mu, out_bf16=True, emit_eh=False):
    """SwiGLU edge a -> h at the current gu and heavy-ball update of u_h.
    dgu: JVP of the gate/up projections; dh_f: the h-part of the gradient from the edge h -> f; mu: momentum,
    scalar or (B,). Returns (dgu_ct, new u_h, new u_h in bf16[, e_h]).
    """
    K, B, T, F = u_h.shape
    N = B * T
    KB = K * B
    bf = 256 if (F % 256 == 0) else 128
    bt = 4 if (T % 4 == 0) else 1
    gu_r = gu.reshape(KB, T, 2, F)
    dgu_r = dgu.reshape(KB, T, 2, F)
    uh_r = u_h.reshape(KB, T, F)
    uhp_r = u_h_prev.reshape(KB, T, F)
    dhf_r = dh_f.reshape(KB, T, F)
    r_r = r_a2h.reshape(KB)
    al_r = al_h.reshape(KB)
    mu_arr = jnp.broadcast_to(jnp.asarray(mu, jnp.float32), (B,))
    ct_dt = jnp.bfloat16 if out_bf16 else jnp.float32

    gu_spec = pl.BlockSpec((None, bt, 2, bf), lambda kb, ti, fi: (kb, ti, 0, fi))
    uh_spec = pl.BlockSpec((None, bt, bf), lambda kb, ti, fi: (kb, ti, fi))
    r_spec = pl.BlockSpec((1,), lambda kb, ti, fi: (kb,))
    smu = pl.BlockSpec((1,), lambda kb, ti, fi: (kb % B,))

    if emit_eh:
        dgu_ct_r, uh_new_r, uh_new16_r, eh_r = pl.pallas_call(
            _swiglu_live_hb_bf16_probe_k,
            grid=(KB, T // bt, F // bf),
            in_specs=[gu_spec, gu_spec, uh_spec, uh_spec, uh_spec, r_spec, r_spec, smu],
            out_specs=[gu_spec, uh_spec, uh_spec, uh_spec],
            out_shape=[jax.ShapeDtypeStruct((KB, T, 2, F), ct_dt),
                       jax.ShapeDtypeStruct((KB, T, F), jnp.float32),
                       jax.ShapeDtypeStruct((KB, T, F), jnp.bfloat16),
                       jax.ShapeDtypeStruct((KB, T, F), jnp.float32)],
            compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
            name=f"live_swiglu_hb16_p_{int(out_bf16)}",
        )(gu_r, dgu_r, uh_r, uhp_r, dhf_r, r_r, al_r, mu_arr)
        return (dgu_ct_r.reshape(K, N, 2 * F), uh_new_r.reshape(K, B, T, F),
                uh_new16_r.reshape(K, B, T, F), eh_r.reshape(K, B, T, F))

    dgu_ct_r, uh_new_r, uh_new16_r = pl.pallas_call(
        _swiglu_live_hb_bf16_k,
        grid=(KB, T // bt, F // bf),
        in_specs=[gu_spec, gu_spec, uh_spec, uh_spec, uh_spec, r_spec, r_spec, smu],
        out_specs=[gu_spec, uh_spec, uh_spec],
        out_shape=[jax.ShapeDtypeStruct((KB, T, 2, F), ct_dt),
                   jax.ShapeDtypeStruct((KB, T, F), jnp.float32),
                   jax.ShapeDtypeStruct((KB, T, F), jnp.bfloat16)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"live_swiglu_hb16_{int(out_bf16)}",
    )(gu_r, dgu_r, uh_r, uhp_r, dhf_r, r_r, al_r, mu_arr)
    return dgu_ct_r.reshape(K, N, 2 * F), uh_new_r.reshape(K, B, T, F), uh_new16_r.reshape(K, B, T, F)


# ==============================================================================
# 4. RMSNorm backward at the current z fused with the heavy-ball updates of u and z
# ==============================================================================

def _rmsnorm_bwd_hb_live_ua_k(dct_ref, za_ref, rstd_ref, g_ref, ua_ref, upa_ref, ear_ref, ef_ref,
                              raf_ref, al_ref, mu_ref, zstep_ref, uo_ref, zo_ref, *, D_real):
    """Gradient at a: e_a - (RMSNorm backward at z_a of the SwiGLU cotangent) - r_a2f e_f; heavy-ball step du_a,
    u_a += du_a, z_a += zstep_a du_a. Layer 0 has no attention error stored (e_a = u_a there)."""
    k = pl.program_id(0)
    dct = dct_ref[...].astype(jnp.float32)
    za = za_ref[...].astype(jnp.float32)
    rstd = rstd_ref[...].astype(jnp.float32)
    g = g_ref[...].astype(jnp.float32)
    invD = jnp.float32(1.0 / D_real)
    u_raw = za * rstd
    d = dct * g
    da_h = rstd * (d - u_raw * (jnp.sum(d * u_raw) * invD))

    ua = ua_ref[...].astype(jnp.float32)
    upa = upa_ref[...].astype(jnp.float32)
    ear = ear_ref[...].astype(jnp.float32)
    ef = ef_ref[...].astype(jnp.float32)
    raf = pl.load(raf_ref, (0,)).astype(jnp.float32)
    al = pl.load(al_ref, (0,)).astype(jnp.float32)
    mu = pl.load(mu_ref, (0,)).astype(jnp.float32)
    zs = pl.load(zstep_ref, (0,)).astype(jnp.float32)

    ea = jnp.where(k == 0, ua, ear)
    ga = ea - da_h - raf * ef
    du_a = mu * (ua - upa) - al * ga
    uo_ref[...] = ua + du_a
    zo_ref[...] = za + zs * du_a


def rmsnorm_bwd_hb_live_ua_fused(du2_ct, z_a, rstd2, ln2_g, ua, upa, e_a_rest, e_f,
                                 r_a2f, al_a, mu, zstep_a):
    """Heavy-ball update of u_a and z_a; returns (new u_a, new z_a)."""
    K, B, T, D = ua.shape
    N = B * T
    mu_b = jnp.broadcast_to(jnp.asarray(mu, jnp.float32), (B,))
    if K == 1:
        # Single active layer (first wavefront stage): no attention edge, e_a = u_a
        u_raw = z_a * rstd2
        d = du2_ct.astype(jnp.float32) * ln2_g[:, None, None, :]
        da_h = rstd2 * (d - u_raw * jnp.mean(d * u_raw, axis=-1, keepdims=True))
        da_f = r_a2f[:, :, None, None] * e_f
        ga = ua - da_h - da_f
        du_a = mu_b[None, :, None, None] * (ua - upa) - al_a[:, :, None, None] * ga
        return ua + du_a, z_a + zstep_a[:, :, None, None] * du_a

    d2 = du2_ct.reshape(K, N, D)
    za2 = z_a.reshape(K, N, D)
    r2 = rstd2.reshape(K, N)
    ua2 = ua.reshape(K, N, D)
    upa2 = upa.reshape(K, N, D)
    ear2 = e_a_rest.reshape(K - 1, N, D)
    ef2 = e_f.reshape(K, N, D)
    raf2 = r_a2f.reshape(K * B)
    al2 = al_a.reshape(K * B)
    zs2 = zstep_a.reshape(K * B)

    s_k = pl.BlockSpec((None, None, D), lambda k, n: (k, n, 0))
    s_ear = pl.BlockSpec((None, None, D), lambda k, n: (jnp.maximum(k - 1, 0), n, 0))
    s_g = pl.BlockSpec((None, D), lambda k, n: (k, 0))
    s_rs = pl.BlockSpec((None, None), lambda k, n: (k, n))
    s_kb = pl.BlockSpec((1,), lambda k, n: (k * B + (n // T),))
    s_b = pl.BlockSpec((1,), lambda k, n: (n // T,))

    u_out, z_out = pl.pallas_call(
        functools.partial(_rmsnorm_bwd_hb_live_ua_k, D_real=D),
        grid=(K, N),
        in_specs=[s_k, s_k, s_rs, s_g, s_k, s_k, s_ear, s_k, s_kb, s_kb, s_b, s_kb],
        out_specs=[s_k, s_k],
        out_shape=[jax.ShapeDtypeStruct((K, N, D), jnp.float32),
                   jax.ShapeDtypeStruct((K, N, D), jnp.float32)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"live_rmsbwd_hb_ua_{K}",
    )(d2, za2, r2, ln2_g, ua2, upa2, ear2, ef2, raf2, al2, mu_b, zs2)
    return u_out.reshape(K, B, T, D), z_out.reshape(K, B, T, D)


def _rmsnorm_bwd_hb_live_uf_k(dct_ref, zf_ref, rstd_ref, g_ref, uf_ref, upf_ref, ef_ref, ear_ref,
                              rf2a_ref, gc_ref, al_ref, mu_ref, zstep_ref, uo_ref, zo_ref, *, K_last, D_real):
    """Gradient at f: e_f - r_f2a e_a(next layer) - (RMSNorm backward at z_f of the attention cotangent), or
    e_f + the cost gradient at the last layer; heavy-ball step du_f, u_f += du_f, z_f += zstep_f du_f."""
    k = pl.program_id(0)
    dct = dct_ref[...].astype(jnp.float32)
    zf = zf_ref[...].astype(jnp.float32)
    rstd = rstd_ref[...].astype(jnp.float32)
    g = g_ref[...].astype(jnp.float32)
    invD = jnp.float32(1.0 / D_real)
    u_raw = zf * rstd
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
    zs = pl.load(zstep_ref, (0,)).astype(jnp.float32)

    g_prev = rf2a * ear + dv_ct
    gf = jnp.where(k == K_last, ef + gc, ef - g_prev)
    du_f = mu * (uf - upf) - al * gf
    uo_ref[...] = uf + du_f
    zo_ref[...] = zf + zs * du_f


def rmsnorm_bwd_hb_live_uf_fused(du1_ct, z_f, rstd1, ln1_g_a, uf, upf, e_f, e_a_rest,
                                 r_f2a_a, gC_scaled, al_f, mu, zstep_f):
    """Heavy-ball update of u_f and z_f on K >= 2 layers; returns (new u_f, new z_f).
    du1_ct, rstd1, ln1_g_a, e_a_rest, r_f2a_a cover the K - 1 attention edges (inputs z_f[0 : K-1]).
    """
    K, B, T, D = uf.shape
    N = B * T
    mu_b = jnp.broadcast_to(jnp.asarray(mu, jnp.float32), (B,))

    Km1 = K - 1
    d2 = du1_ct.reshape(Km1, N, D)
    zf2 = z_f.reshape(K, N, D)
    r2 = rstd1.reshape(Km1, N)
    uf2 = uf.reshape(K, N, D)
    upf2 = upf.reshape(K, N, D)
    ef2 = e_f.reshape(K, N, D)
    ear2 = e_a_rest.reshape(Km1, N, D)
    rf2 = r_f2a_a.reshape(Km1 * B)
    gc2 = gC_scaled.reshape(N, D)
    al2 = al_f.reshape(K * B)
    zs2 = zstep_f.reshape(K * B)

    s_k = pl.BlockSpec((None, None, D), lambda k, n: (k, n, 0))
    s_km1 = pl.BlockSpec((None, None, D), lambda k, n: (jnp.minimum(k, Km1 - 1), n, 0))
    s_rs = pl.BlockSpec((None, None), lambda k, n: (jnp.minimum(k, Km1 - 1), n))
    s_ga = pl.BlockSpec((None, D), lambda k, n: (jnp.minimum(k, Km1 - 1), 0))
    s_rf = pl.BlockSpec((1,), lambda k, n: (jnp.minimum(k, Km1 - 1) * B + (n // T),))
    s_gc = pl.BlockSpec((None, D), lambda k, n: (n, 0))
    s_kb = pl.BlockSpec((1,), lambda k, n: (k * B + (n // T),))
    s_b = pl.BlockSpec((1,), lambda k, n: (n // T,))

    u_out, z_out = pl.pallas_call(
        functools.partial(_rmsnorm_bwd_hb_live_uf_k, K_last=Km1, D_real=D),
        grid=(K, N),
        in_specs=[s_km1, s_k, s_rs, s_ga, s_k, s_k, s_k, s_km1, s_rf, s_gc, s_kb, s_b, s_kb],
        out_specs=[s_k, s_k],
        out_shape=[jax.ShapeDtypeStruct((K, N, D), jnp.float32),
                   jax.ShapeDtypeStruct((K, N, D), jnp.float32)],
        compiler_params=dict(triton=dict(num_warps=4, num_stages=2)),
        name=f"live_rmsbwd_hb_uf_{K}",
    )(d2, zf2, r2, ln1_g_a, uf2, upf2, ef2, ear2, rf2, gc2, al2, mu_b, zs2)
    return u_out.reshape(K, B, T, D), z_out.reshape(K, B, T, D)
