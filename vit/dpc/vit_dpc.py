"""ΔPC for ViT-Ti/16: equilibrated precisions, heavy-ball relaxation and Hebbian readout.

The vertices are relaxed from the feedforward state, each edge error being evaluated at the current state of the
network. Numerics: fp32 state, errors, normalisations, softmax, GELU and head; bf16 inputs (fp32 accumulation) for
every matrix product of the equilibration and of the relaxation; fp32 products in the readout.
"""
import math
import jax
import jax.numpy as jnp
from jax import lax

import vit_model as VM


INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


# ------------------------------------------------------------------ primitives (layer-batched, fp32 accumulation)

def _bmm(x, w, bf16: bool):
    """(K, N, D_in) @ (K, D_in, D_out) -> (K, N, D_out)."""
    if bf16:
        xb = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
        wb = w if w.dtype == jnp.bfloat16 else w.astype(jnp.bfloat16)
        return lax.dot_general(xb, wb, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32)
    return lax.dot_general(x.astype(jnp.float32), w.astype(jnp.float32), (((2,), (1,)), ((0,), (0,))),
                           preferred_element_type=jnp.float32)


def _bmm_nt(x, w, bf16: bool):
    """(K, N, D_out) @ (K, D_in, D_out)^T -> (K, N, D_in)."""
    if bf16:
        xb = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
        wb = w if w.dtype == jnp.bfloat16 else w.astype(jnp.bfloat16)
        return lax.dot_general(xb, wb, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32)
    return lax.dot_general(x.astype(jnp.float32), w.astype(jnp.float32), (((2,), (2,)), ((0,), (0,))),
                           preferred_element_type=jnp.float32)


def _bmm_tn(a, b, bf16: bool):
    """(K, N, D1)^T @ (K, N, D2) -> (K, D1, D2), for the weight updates."""
    if bf16:
        ab = a if a.dtype == jnp.bfloat16 else a.astype(jnp.bfloat16)
        bb = b if b.dtype == jnp.bfloat16 else b.astype(jnp.bfloat16)
        return lax.dot_general(ab, bb, (((1,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32)
    return lax.dot_general(a.astype(jnp.float32), b.astype(jnp.float32), (((1,), (1,)), ((0,), (0,))),
                           preferred_element_type=jnp.float32)


def _att_dot(a, b, dims, bf16: bool):
    """Batched product of the attention (over layers, samples and heads)."""
    if bf16:
        ab = a if a.dtype == jnp.bfloat16 else a.astype(jnp.bfloat16)
        bb = b if b.dtype == jnp.bfloat16 else b.astype(jnp.bfloat16)
        return lax.dot_general(ab, bb, dims, preferred_element_type=jnp.float32)
    return lax.dot_general(a.astype(jnp.float32), b.astype(jnp.float32), dims, preferred_element_type=jnp.float32)


def _ln_fwd(x, eps: float):
    """LayerNorm without parameters in fp32: returns (u, rstd)."""
    x32 = x.astype(jnp.float32)
    xc = x32 - jnp.mean(x32, axis=-1, keepdims=True)
    rstd = lax.rsqrt(jnp.mean(xc * xc, axis=-1, keepdims=True) + jnp.float32(eps))
    return xc * rstd, rstd


def _ln_fwd_jvp(x, dx, eps: float):
    """LayerNorm and its Jacobian applied to dx: returns (u, du, rstd)."""
    u, rstd = _ln_fwd(x, eps)
    dx32 = dx.astype(jnp.float32)
    dxc = dx32 - jnp.mean(dx32, axis=-1, keepdims=True)
    du = rstd * (dxc - u * jnp.mean(u * dxc, axis=-1, keepdims=True))
    return u, du, rstd


def _ln_bwd(g, u, rstd):
    """Transposed Jacobian of the LayerNorm (it is symmetric) applied to g."""
    g32 = g.astype(jnp.float32)
    gc = g32 - jnp.mean(g32, axis=-1, keepdims=True)
    return rstd * (gc - u * jnp.mean(u * gc, axis=-1, keepdims=True))


def _qkn_fwd(q, eps: float):
    """L2 normalisation of queries or keys per head: returns (qn, rq)."""
    q32 = q.astype(jnp.float32)
    rq = lax.rsqrt(jnp.sum(q32 * q32, axis=-1, keepdims=True) + jnp.float32(eps))
    return q32 * rq, rq


def _qkn_fwd_jvp(q, dq, eps: float):
    """L2 normalisation and its Jacobian applied to dq: returns (qn, dqn, rq)."""
    qn, rq = _qkn_fwd(q, eps)
    dq32 = dq.astype(jnp.float32)
    dqn = rq * (dq32 - qn * jnp.sum(qn * dq32, axis=-1, keepdims=True))
    return qn, dqn, rq


def _qkn_bwd(g, qn, rq):
    """Transposed Jacobian of the L2 normalisation (it is symmetric) applied to g."""
    g32 = g.astype(jnp.float32)
    return rq * (g32 - qn * jnp.sum(qn * g32, axis=-1, keepdims=True))


def _gelu_fwd_deriv(x):
    """Exact GELU and its derivative, in fp32."""
    x32 = x.astype(jnp.float32)
    cdf = jnp.float32(0.5) * (jnp.float32(1.0) + lax.erf(x32 * jnp.float32(INV_SQRT2)))
    pdf = jnp.float32(INV_SQRT2PI) * jnp.exp(jnp.float32(-0.5) * x32 * x32)
    return x32 * cdf, cdf + x32 * pdf


def _gelu_deriv_only(x):
    """Derivative of the exact GELU, in fp32."""
    x32 = x.astype(jnp.float32)
    cdf = jnp.float32(0.5) * (jnp.float32(1.0) + lax.erf(x32 * jnp.float32(INV_SQRT2)))
    pdf = jnp.float32(INV_SQRT2PI) * jnp.exp(jnp.float32(-0.5) * x32 * x32)
    return cdf + x32 * pdf


def _gnorm_safe(g_ahf, B: int):
    """Per-sample L2 norm over (g_a, g_h, g_f), rescaled by the largest entry to avoid overflow."""
    m0 = jnp.max(jnp.abs(g_ahf[0]).reshape(g_ahf[0].shape[0], B, -1), axis=(0, 2))
    m1 = jnp.max(jnp.abs(g_ahf[1]).reshape(g_ahf[1].shape[0], B, -1), axis=(0, 2))
    m2 = jnp.max(jnp.abs(g_ahf[2]).reshape(g_ahf[2].shape[0], B, -1), axis=(0, 2))
    mx = jnp.maximum(jnp.maximum(m0, m1), m2)
    inv_mx = jnp.where(mx > 0.0, 1.0 / mx, 0.0)
    s2 = sum(
        jnp.sum((a * inv_mx[None, :, None, None]).reshape(a.shape[0], B, -1) ** 2, axis=(0, 2))
        for a in g_ahf
    )
    return mx * jnp.sqrt(s2)


def _norm_safe_b(a, B: int):
    """Per-sample L2 norm of a (B, ...) tensor, rescaled by the largest entry to avoid overflow."""
    a2 = a.astype(jnp.float32).reshape(B, -1)
    mx = jnp.max(jnp.abs(a2), axis=-1)
    inv = jnp.where(mx > 0.0, 1.0 / mx, 0.0)
    return mx * jnp.sqrt(jnp.sum((a2 * inv[:, None]) ** 2, axis=-1))


def _e_rel_change_lmax(e, e_prev):
    """Largest relative change of the errors (e_a, e_h, e_f) over the blocks, used to stop the relaxation."""
    L = e[0].shape[0]
    mxs = [
        jnp.maximum(jnp.max(jnp.abs(a).reshape(L, -1), axis=-1),
                    jnp.max(jnp.abs(b).reshape(L, -1), axis=-1))
        for a, b in zip(e, e_prev)
    ]
    mx = jnp.maximum(jnp.maximum(mxs[0], mxs[1]), mxs[2])
    inv = jnp.where(mx > 0.0, 1.0 / mx, 0.0)[:, None, None, None]
    d2 = sum(jnp.sum(((a - b) * inv) ** 2, axis=(1, 2, 3)) for a, b in zip(e, e_prev))
    n2 = sum(jnp.sum((a * inv) ** 2, axis=(1, 2, 3)) for a in e)
    return jnp.max(jnp.sqrt(d2) / (jnp.sqrt(n2) + 1e-30))


def _slice_dict(d: dict, lo: int, hi: int) -> dict:
    return {k: v[lo:hi] for k, v in d.items()}


def pack_blocks_vit(theta: dict, cfg: VM.ViTConfig) -> dict:
    """Block weights stacked along the layer axis, in bf16 for the relaxation."""
    th_st = VM.stack_blocks(theta, cfg.n_block)
    bf = lambda w: w.astype(jnp.float32).astype(jnp.bfloat16)
    return dict(
        Wqkv=bf(jnp.concatenate([th_st["Wq"], th_st["Wk"], th_st["Wv"]], axis=2)),
        Wo=bf(th_st["Wo"]),
        W1=bf(th_st["W1"]),
        b1=th_st["b1"].astype(jnp.float32),
        W2=bf(th_st["W2"]),
        qk_t=th_st["qk_t"].astype(jnp.float32),
    )


def _split_qkv_heads(qkv, K: int, B: int, T: int, H: int, Dh: int):
    """(K, B*T, 3*D) -> Q, K, V, each (K*B*H, T, Dh)."""
    D = H * Dh
    def _to_m(a):
        return a.reshape(K, B, T, H, Dh).transpose(0, 1, 3, 2, 4).reshape(K * B * H, T, Dh)
    return _to_m(qkv[:, :, :D]), _to_m(qkv[:, :, D:2 * D]), _to_m(qkv[:, :, 2 * D:])


def _merge_heads(a, K: int, B: int, T: int, H: int, Dh: int):
    """(K*B*H, T, Dh) -> (K, B*T, D)."""
    return a.reshape(K, B, H, T, Dh).transpose(0, 1, 3, 2, 4).reshape(K, B * T, H * Dh)


# ------------------------------------------------------------------ edges, evaluated at the current state

def _attn_slice_live(z_prev, u_prev, u_a, r_f2a, bp_s, cfg: VM.ViTConfig):
    """Attention edges f_{l-1} -> a_l of K blocks: error e_a and the gradient it sends to f_{l-1}.

    The Jacobian is taken at the current state z_prev; the value P @ V is not needed.
    """
    K, B, T, D = z_prev.shape
    N = B * T
    H, Dh = cfg.n_head, cfg.head_dim
    M = K * B * H
    br = jnp.float32(cfg.branch_scale)

    u1, du1, rstd1 = _ln_fwd_jvp(z_prev, u_prev, cfg.norm_eps)
    qkv = _bmm(u1.reshape(K, N, D), bp_s["Wqkv"], True)
    dqkv = _bmm(du1.reshape(K, N, D), bp_s["Wqkv"], True)

    q, k, v = _split_qkv_heads(qkv, K, B, T, H, Dh)
    dq, dk, dv = _split_qkv_heads(dqkv, K, B, T, H, Dh)

    qn, dqn, rq = _qkn_fwd_jvp(q, dq, cfg.qkn_eps)
    kn, dkn, rk = _qkn_fwd_jvp(k, dk, cfg.qkn_eps)
    tau = jnp.broadcast_to(bp_s["qk_t"][:, None, :, :, :], (K, B, H, 1, 1)).reshape(M, 1, 1)

    S = _att_dot(qn, kn, (((2,), (2,)), ((0,), (0,))), True)
    P = jax.nn.softmax(S * tau, axis=-1)

    dS = (_att_dot(dqn, kn, (((2,), (2,)), ((0,), (0,))), True)
          + _att_dot(qn, dkn, (((2,), (2,)), ((0,), (0,))), True)) * tau
    dP = P * (dS - jnp.sum(P * dS, axis=-1, keepdims=True))
    dO = (_att_dot(P, dv, (((2,), (1,)), ((0,), (0,))), True)
          + _att_dot(dP, v, (((2,), (1,)), ((0,), (0,))), True))

    dO_flat = _merge_heads(dO, K, B, T, H, Dh)
    du_branch = br * _bmm(dO_flat, bp_s["Wo"], True).reshape(K, B, T, D)

    r4 = r_f2a[:, :, None, None]
    e_a = u_a - r4 * (u_prev + du_branch)
    re_a = r4 * e_a

    ct_o_in = (br * re_a).reshape(K, N, D)
    ct_o_flat = _bmm_nt(ct_o_in, bp_s["Wo"], True)
    ct_o = ct_o_flat.reshape(K, B, T, H, Dh).transpose(0, 1, 3, 2, 4).reshape(M, T, Dh)

    gV = _att_dot(P, ct_o, (((1,), (1,)), ((0,), (0,))), True)
    gP = _att_dot(ct_o, v, (((2,), (2,)), ((0,), (0,))), True)
    g_S = P * (gP - jnp.sum(P * gP, axis=-1, keepdims=True)) * tau
    gQn = _att_dot(g_S, kn, (((2,), (1,)), ((0,), (0,))), True)
    gKn = _att_dot(g_S, qn, (((1,), (1,)), ((0,), (0,))), True)
    gQ = _qkn_bwd(gQn, qn, rq)
    gK = _qkn_bwd(gKn, kn, rk)

    g_qkv = jnp.concatenate([
        _merge_heads(gQ, K, B, T, H, Dh),
        _merge_heads(gK, K, B, T, H, Dh),
        _merge_heads(gV, K, B, T, H, Dh),
    ], axis=-1)
    du1_ct = _bmm_nt(g_qkv, bp_s["Wqkv"], True).reshape(K, B, T, D)
    dv_ct = _ln_bwd(du1_ct, u1, rstd1)
    return e_a, re_a + dv_ct


def _mlp_slice_live(z_a, u_a, u_h, u_f, r_a2h, r_a2f, r_h2f, bp_s, cfg: VM.ViTConfig):
    """MLP edges of K blocks: hidden edge a -> h (GELU) and output edge (a, h) -> f."""
    K, B, T, D = z_a.shape
    N = B * T
    F = cfg.d_ffn
    br = jnp.float32(cfg.branch_scale)

    # hidden edge: h = gelu(LN(a) @ W1 + b1)
    u2, du2, rstd2 = _ln_fwd_jvp(z_a, u_a, cfg.norm_eps)
    pre = _bmm(u2.reshape(K, N, D), bp_s["W1"], True).reshape(K, B, T, F) + bp_s["b1"][:, None, None, :]
    dpre = _bmm(du2.reshape(K, N, D), bp_s["W1"], True).reshape(K, B, T, F)
    gprime = _gelu_deriv_only(pre)

    r_ah = r_a2h[:, :, None, None]
    e_h = u_h - r_ah * (gprime * dpre)
    re_h = r_ah * e_h
    dpre_ct = (re_h * gprime).reshape(K, N, F)
    du2_ct = _bmm_nt(dpre_ct, bp_s["W1"], True).reshape(K, B, T, D)
    da_from_h = _ln_bwd(du2_ct, u2, rstd2)

    # output edge: f = a + br * (h @ W2 + b2)
    df_branch = br * _bmm(u_h.reshape(K, N, F), bp_s["W2"], True).reshape(K, B, T, D)

    r_af = r_a2f[:, :, None, None]
    r_hf = r_h2f[:, :, None, None]
    e_f = u_f - r_af * u_a - r_hf * df_branch
    da_from_f = r_af * e_f

    re_fh_in = (br * (r_hf * e_f)).reshape(K, N, D)
    dh_from_f = _bmm_nt(re_fh_in, bp_s["W2"], True).reshape(K, B, T, F)
    return e_h, da_from_h, e_f, da_from_f, dh_from_f


def live_grad_vit(bp_a, bp_m, psi, z_af, u_ahf, y, c_beta, ratios, cfg: VM.ViTConfig, *,
                  l_start: int = 0, return_e: bool = False):
    """Energy gradient with respect to the displacements u = (u_a, u_h, u_f) of the blocks [l_start : L].

    bp_a and bp_m are the packed weights of the attention edges (blocks l_start+1 .. L-1) and of the MLP edges
    (blocks l_start .. L-1). The nudge is the gradient of the cost at the current output.
    """
    za, zf = z_af
    ua, uh, uf = u_ahf
    r_f2a, r_a2h, r_a2f, r_h2f = ratios
    L = cfg.n_block

    a_lo = l_start + 1
    if a_lo < L:
        e_a_rest, g_prev_rest = _attn_slice_live(zf[:-1], uf[:-1], ua[1:], r_f2a[a_lo - 1:], bp_a, cfg)
        e_a = jnp.concatenate([ua[0:1], e_a_rest], axis=0)
    else:
        e_a = ua
        g_prev_rest = None

    e_h, da_h, e_f, da_f, dh_f = _mlp_slice_live(
        za, ua, uh, uf, r_a2h[l_start:], r_a2f[l_start:], r_h2f[l_start:], bp_m, cfg,
    )

    gC_last = VM.head_grad_z(psi, zf[-1], y, cfg)
    gf_last = e_f[-1] + c_beta[:, None, None] * gC_last

    ga = e_a - da_h - da_f
    gh = e_h - dh_f
    if g_prev_rest is not None:
        gf = jnp.concatenate([e_f[:-1] - g_prev_rest, gf_last[None]], axis=0)
    else:
        gf = gf_last[None]

    if return_e:
        return (ga, gh, gf), (e_a, e_h, e_f)
    return (ga, gh, gf)


# ------------------------------------------------------------------ equilibrated precisions (shared with TanPC)

def _psd_eigmax_power(A, iters: int = 20):
    """Largest eigenvalue of symmetric PSD matrices A (..., k, k), by power iteration."""
    k = A.shape[-1]
    v = jnp.ones(A.shape[:-1], jnp.float32) / jnp.float32(math.sqrt(k))

    def body(_, v_):
        w = jnp.einsum("...ij,...j->...i", A, v_)
        nm = jnp.linalg.norm(w, axis=-1, keepdims=True)
        return jnp.where(nm > 1e-30, w / (nm + 1e-30), v_)

    v = lax.fori_loop(0, iters, body, v)
    w = jnp.einsum("...ij,...j->...i", A, v)
    return jnp.maximum(jnp.sum(v * w, axis=-1), jnp.float32(0.0))


def _mat_op_norm_batched(W, iters: int = 16):
    """Largest singular value of every W[l] of W (L, F, D), by power iteration."""
    L, _F, D = W.shape
    v = jax.random.normal(jax.random.PRNGKey(2), (L, D), jnp.float32)
    v = v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30)

    def body(_, v_):
        u = jnp.einsum("lfd,ld->lf", W, v_)
        v_n = jnp.einsum("lfd,lf->ld", W, u)
        return v_n / (jnp.linalg.norm(v_n, axis=-1, keepdims=True) + 1e-30)

    v = lax.fori_loop(0, iters, body, v)
    return jnp.linalg.norm(jnp.einsum("lfd,ld->lf", W, v), axis=-1)


def lanczos_gain(op, shape, iters: int):
    """Gain (largest singular value) of an edge Jacobian J, per block and sample, from `iters` Lanczos steps on
    op(v) = J^T J v. shape = (L, B, T, D) of v."""
    L, B = shape[:2]
    nrm_lb = lambda a: jnp.sqrt(jnp.sum(a.reshape(L, B, -1) ** 2, axis=-1))
    u0 = jax.random.normal(jax.random.PRNGKey(0), shape, jnp.float32)
    q0 = u0 / (nrm_lb(u0)[:, :, None, None] + 1e-30)
    qp0 = jnp.zeros_like(q0)
    b0 = jnp.zeros((L, B), jnp.float32)

    def step(c, _):
        q, qp, bp = c
        w = op(q) - bp[:, :, None, None] * qp
        al = jnp.sum((q * w).reshape(L, B, -1), axis=-1)
        w = w - al[:, :, None, None] * q
        bn = nrm_lb(w)
        qn = jnp.where(bn[:, :, None, None] > 1e-12, w / (bn[:, :, None, None] + 1e-30), 0.0)
        bn_safe = jnp.where(bn > 1e-12, bn, 0.0)
        return (qn, q, bn_safe), (al, bn_safe)

    _, (als, bns) = lax.scan(step, (q0, qp0, b0), None, length=iters)
    als_t = jnp.transpose(als, (1, 2, 0))       # (L, B, iters)
    bns_t = jnp.transpose(bns[:-1], (1, 2, 0))  # (L, B, iters - 1)
    eye_idx = jnp.arange(iters)
    off_idx = jnp.arange(iters - 1)
    T_mat = jnp.zeros((L, B, iters, iters), jnp.float32)
    T_mat = T_mat.at[:, :, eye_idx, eye_idx].set(als_t)
    T_mat = T_mat.at[:, :, off_idx, off_idx + 1].set(bns_t)
    T_mat = T_mat.at[:, :, off_idx + 1, off_idx].set(bns_t)
    lmax_lb = _psd_eigmax_power(T_mat, iters=20)
    return jnp.sqrt(jnp.maximum(lmax_lb, jnp.float32(0.0)))


def scales_from_gains(g_atts, g_hids, g_hfs, *, equil_rho: float, max_ladder: float, local_cap: bool) -> dict:
    """Scales of the vertices from the per-edge rule, in log space, and the quantities derived from them.

    Every rescaled edge, the residual edge a -> f included, has gain at most equil_rho, as long as the range of
    the scales stays below max_ladder decades. The output vertex has scale 1. Returns the ratios of the scales
    across every edge, the state steps zstep, the readout factors ro, the centring log_C, the log scales, and,
    with local_cap, the inverse diagonal (Jacobi) preconditioner 1 / D of every vertex.
    """
    L, B = g_hids.shape
    lg_nat = lambda g: jnp.log(jnp.maximum(g, jnp.float32(1.0)))
    lg_pos = lambda g: jnp.log(jnp.maximum(g, jnp.float32(1e-3)))

    def _build_ladder(extra):
        ls_a, ls_h, ls_f = [], [], []
        l_stream = jnp.zeros((B,), jnp.float32)
        for l in range(L):
            l_a = l_stream + lg_nat(g_atts[l]) + extra
            l_h = l_a + lg_pos(g_hids[l]) + extra
            l_f = jnp.maximum(l_h + lg_pos(g_hfs[l]) + extra, l_a + extra)
            ls_a.append(l_a)
            ls_h.append(l_h)
            ls_f.append(l_f)
            l_stream = l_f
        return jnp.stack(ls_a, 0), jnp.stack(ls_h, 0), jnp.stack(ls_f, 0)

    # margin log(1 / rho) per edge, reduced if the range of the scales would exceed max_ladder decades
    la0, lh0, lf0 = _build_ladder(jnp.zeros((B,), jnp.float32))
    span0 = (jnp.maximum(jnp.maximum(jnp.max(la0, 0), jnp.max(lh0, 0)), jnp.max(lf0, 0))
             - jnp.minimum(jnp.minimum(jnp.min(la0, 0), jnp.min(lh0, 0)), jnp.min(lf0, 0))) / jnp.float32(math.log(10.0))
    n_edges = float(3 * L)
    want_extra = jnp.float32(math.log(1.0 / equil_rho))
    max_extra = jnp.maximum(jnp.float32(max_ladder) - span0, jnp.float32(0.0)) * jnp.float32(math.log(10.0) / n_edges)
    extra_per_edge = jnp.minimum(want_extra, max_extra)

    ls_a, ls_h, ls_f = _build_ladder(extra_per_edge)
    ref = ls_f[-1]
    log_sa = ls_a - ref[None, :]
    log_sh = ls_h - ref[None, :]
    log_sf = ls_f - ref[None, :]

    # the state is stored divided by exp(log_C), centring the scales in the fp32 range
    log_min = jnp.minimum(jnp.minimum(jnp.min(log_sa, 0), jnp.min(log_sh, 0)), jnp.min(log_sf, 0))
    log_max = jnp.maximum(jnp.maximum(jnp.max(log_sa, 0), jnp.max(log_sh, 0)), jnp.max(log_sf, 0))
    log_C = jnp.clip(-0.5 * (log_min + log_max), 0.0, 76.0)

    r_f2a = jnp.exp(log_sf[:-1] - log_sa[1:])
    r_a2h = jnp.exp(log_sa - log_sh)
    r_a2f = jnp.exp(log_sa - log_sf)
    r_h2f = jnp.exp(log_sh - log_sf)
    ratios = (r_f2a, r_a2h, r_a2f, r_h2f)
    zstep = (
        jnp.exp(log_sa - log_C[None, :]),
        jnp.exp(log_sh - log_C[None, :]),
        jnp.exp(log_sf - log_C[None, :]),
    )
    ro = (
        jnp.exp(-log_sa - log_C[None, :]),
        jnp.exp(-log_sh - log_C[None, :]),
        jnp.exp(-log_sf - log_C[None, :]),
    )
    if local_cap:
        D_a = 1.0 + (r_a2h * g_hids) ** 2 + r_a2f ** 2
        D_h = 1.0 + (r_h2f * g_hfs) ** 2
        D_f = jnp.concatenate([1.0 + (r_f2a * g_atts[1:]) ** 2, jnp.ones((1, B), jnp.float32)], axis=0)
        inv_D = (1.0 / D_a, 1.0 / D_h, 1.0 / D_f)
    else:
        inv_D = None

    return dict(
        ratios=ratios, zstep=zstep, ro=ro, log_C=log_C,
        log_s=(log_sa, log_sh, log_sf), inv_D=inv_D,
        gains=(g_atts, g_hids, g_hfs),
    )


def equilibrate_vit(theta, z_af, x_inj, cfg: VM.ViTConfig, *,
                    iters: int = 6, equil_rho: float = 0.60, max_ladder: float = 62.0, local_cap: bool = True):
    """Gains of the edges at the feedforward state (Lanczos, bf16 products) and the scales they give."""
    za, zf = z_af
    L, B, T, D = za.shape
    N = B * T
    H, Dh, F = cfg.n_head, cfg.head_dim, cfg.d_ffn
    M = L * B * H
    br = jnp.float32(cfg.branch_scale)

    th_st = VM.stack_blocks(theta, L)
    c_w = lambda w: w.astype(jnp.bfloat16)
    Wqkv = c_w(jnp.concatenate([th_st["Wq"], th_st["Wk"], th_st["Wv"]], axis=2))
    Wo = c_w(th_st["Wo"])
    W1 = c_w(th_st["W1"])
    b1 = th_st["b1"].astype(jnp.float32)
    W2_f32 = th_st["W2"].astype(jnp.float32)

    # hidden edges a -> h
    u2, rstd2 = _ln_fwd(za, cfg.norm_eps)
    pre = _bmm(u2.reshape(L, N, D), W1, True).reshape(L, B, T, F) + b1[:, None, None, :]
    gprime = _gelu_deriv_only(pre)
    gprime2 = gprime * gprime

    def hid_jtj(uv):
        du = _ln_bwd(uv, u2, rstd2)
        dpre = _bmm(du.reshape(L, N, D), W1, True).reshape(L, B, T, F)
        dpre_ct = (dpre * gprime2).reshape(L, N, F)
        du_ct = _bmm_nt(dpre_ct, W1, True).reshape(L, B, T, D)
        return _ln_bwd(du_ct, u2, rstd2)

    g_hids = lanczos_gain(hid_jtj, (L, B, T, D), iters)

    # output edges h -> f: the gain is |br| * sigma_max(W2)
    sig_w2 = _mat_op_norm_batched(W2_f32, iters=16)
    g_hfs = jnp.broadcast_to((jnp.float32(abs(cfg.branch_scale)) * sig_w2)[:, None], (L, B))

    # attention edges f_{l-1} -> a_l (residual included)
    prevs = jnp.concatenate([x_inj[None], zf[:-1]], axis=0)
    u1, rstd1 = _ln_fwd(prevs, cfg.norm_eps)
    qkv = _bmm(u1.reshape(L, N, D), Wqkv, True)
    q, k, v = _split_qkv_heads(qkv, L, B, T, H, Dh)
    qn, rq = _qkn_fwd(q, cfg.qkn_eps)
    kn, rk = _qkn_fwd(k, cfg.qkn_eps)
    tau = jnp.broadcast_to(th_st["qk_t"].astype(jnp.float32)[:, None, :, :, :], (L, B, H, 1, 1)).reshape(M, 1, 1)
    S = _att_dot(qn, kn, (((2,), (2,)), ((0,), (0,))), True)
    P = jax.nn.softmax(S * tau, axis=-1)

    def att_jtj(uv):
        du = _ln_bwd(uv, u1, rstd1)
        dqkv = _bmm(du.reshape(L, N, D), Wqkv, True)
        dq, dk, dv = _split_qkv_heads(dqkv, L, B, T, H, Dh)
        dqn = _qkn_bwd(dq, qn, rq)
        dkn = _qkn_bwd(dk, kn, rk)
        dS = (_att_dot(dqn, kn, (((2,), (2,)), ((0,), (0,))), True)
              + _att_dot(qn, dkn, (((2,), (2,)), ((0,), (0,))), True)) * tau
        dP = P * (dS - jnp.sum(P * dS, axis=-1, keepdims=True))
        dO = (_att_dot(P, dv, (((2,), (1,)), ((0,), (0,))), True)
              + _att_dot(dP, v, (((2,), (1,)), ((0,), (0,))), True))
        y_br = _bmm(_merge_heads(dO, L, B, T, H, Dh), Wo, True).reshape(L, B, T, D)
        y_vec = uv + br * y_br
        ct_o_in = (br * y_vec).reshape(L, N, D)
        ct_o_flat = _bmm_nt(ct_o_in, Wo, True)
        ct_o = ct_o_flat.reshape(L, B, T, H, Dh).transpose(0, 1, 3, 2, 4).reshape(M, T, Dh)
        gV = _att_dot(P, ct_o, (((1,), (1,)), ((0,), (0,))), True)
        gP = _att_dot(ct_o, v, (((2,), (2,)), ((0,), (0,))), True)
        g_S = P * (gP - jnp.sum(P * gP, axis=-1, keepdims=True)) * tau
        gQn = _att_dot(g_S, kn, (((2,), (1,)), ((0,), (0,))), True)
        gKn = _att_dot(g_S, qn, (((1,), (1,)), ((0,), (0,))), True)
        gQ = _qkn_bwd(gQn, qn, rq)
        gK = _qkn_bwd(gKn, kn, rk)
        g_qkv = jnp.concatenate([
            _merge_heads(gQ, L, B, T, H, Dh),
            _merge_heads(gK, L, B, T, H, Dh),
            _merge_heads(gV, L, B, T, H, Dh),
        ], axis=-1)
        du_ct = _bmm_nt(g_qkv, Wqkv, True).reshape(L, B, T, D)
        return y_vec + _ln_bwd(du_ct, u1, rstd1)

    g_atts = lanczos_gain(att_jtj, (L, B, T, D), iters)

    return scales_from_gains(g_atts, g_hids, g_hfs, equil_rho=equil_rho, max_ladder=max_ladder, local_cap=local_cap)


def lmax_analytic_vit(eq: dict):
    """Per-sample upper bound on the largest eigenvalue of the preconditioned Hessian, from the edge gains.

    The bound is the squared largest singular value of the (3L, 3L) matrix of the rescaled edge gains,
    computed by power iteration.
    """
    r_f2a, r_a2h, r_a2f, r_h2f = eq["ratios"]
    g_atts, g_hids, g_hfs = eq["gains"]
    inv_D = eq["inv_D"]
    L, B = g_hids.shape
    M = 3 * L
    if inv_D is not None:
        sd_a = jnp.sqrt(inv_D[0]).T  # (B, L)
        sd_h = jnp.sqrt(inv_D[1]).T
        sd_f = jnp.sqrt(inv_D[2]).T
    else:
        sd_a = sd_h = sd_f = jnp.ones((B, L), jnp.float32)

    S = jnp.zeros((B, M, M), jnp.float32)
    idx = jnp.arange(L)
    S = S.at[:, 3 * idx, 3 * idx].set(sd_a)
    S = S.at[:, 3 * idx + 1, 3 * idx + 1].set(sd_h)
    S = S.at[:, 3 * idx + 2, 3 * idx + 2].set(sd_f)
    S = S.at[:, 3 * idx + 1, 3 * idx].set((r_a2h * g_hids).T * sd_a)
    S = S.at[:, 3 * idx + 2, 3 * idx].set(r_a2f.T * sd_a)
    S = S.at[:, 3 * idx + 2, 3 * idx + 1].set((r_h2f * g_hfs).T * sd_h)
    if L > 1:
        idx1 = jnp.arange(1, L)
        S = S.at[:, 3 * idx1, 3 * (idx1 - 1) + 2].set((r_f2a * g_atts[1:]).T * sd_f[:, :-1])
    v = jnp.ones((B, M), jnp.float32) / jnp.float32(math.sqrt(M))

    def _pf_step(_, v_):
        u = jnp.einsum("bij,bj->bi", S, v_)
        v_n = jnp.einsum("bij,bi->bj", S, u)
        nm = jnp.linalg.norm(v_n, axis=-1, keepdims=True)
        return jnp.where(nm > 1e-30, v_n / (nm + 1e-30), v_)

    v = lax.fori_loop(0, 24, _pf_step, v)
    u = jnp.einsum("bij,bj->bi", S, v)
    return jnp.sum(u * u, axis=-1)


# ------------------------------------------------------------------ Hebbian readout

def live_readout_vit(theta, x, pos, z_af, e_hat_ahf, beta, ro_ahf, zstep_h, cfg: VM.ViTConfig):
    """Weight updates of all blocks and of the patch embedding, from the errors at the end of the relaxation (fp32)."""
    za, zf = z_af
    ea, eh, ef = e_hat_ahf
    roa, roh, rof = ro_ahf
    L, B, T, D = za.shape
    N = B * T
    H, Dh, F = cfg.n_head, cfg.head_dim, cfg.d_ffn
    M = L * B * H
    br = jnp.float32(cfg.branch_scale)
    inv_bB = jnp.float32(-1.0 / (beta * B))

    cot_a = (roa[:, :, None, None] * inv_bB) * ea
    cot_h = (roh[:, :, None, None] * inv_bB) * eh
    cot_f = (rof[:, :, None, None] * inv_bB) * ef

    th_st = VM.stack_blocks(theta, L)
    W1 = th_st["W1"].astype(jnp.float32)
    b1 = th_st["b1"].astype(jnp.float32)
    Wqkv = jnp.concatenate([th_st["Wq"], th_st["Wk"], th_st["Wv"]], axis=2).astype(jnp.float32)
    Wo = th_st["Wo"].astype(jnp.float32)

    # MLP (the hidden vertex is rebuilt from a: z_h = gelu(pre(z_a)) + zstep_h * e_h)
    u2, _ = _ln_fwd(za, cfg.norm_eps)
    pre = _bmm(u2.reshape(L, N, D), W1, False).reshape(L, B, T, F) + b1[:, None, None, :]
    h_pred, gprime = _gelu_fwd_deriv(pre)
    z_h = h_pred + zstep_h[:, :, None, None] * eh

    cot_f_br = br * cot_f
    g_W2 = _bmm_tn(z_h.reshape(L, N, F), cot_f_br.reshape(L, N, D), False)
    g_b2 = jnp.sum(cot_f_br, axis=(1, 2))

    dpre_ct = cot_h * gprime
    g_W1 = _bmm_tn(u2.reshape(L, N, D), dpre_ct.reshape(L, N, F), False)
    g_b1 = jnp.sum(dpre_ct, axis=(1, 2))

    # attention
    x_inj = VM.embed(theta, x, pos, cfg).astype(jnp.float32)
    prevs = jnp.concatenate([x_inj[None], zf[:-1]], axis=0)
    u1, rstd1 = _ln_fwd(prevs, cfg.norm_eps)
    qkv = _bmm(u1.reshape(L, N, D), Wqkv, False)
    q, k, v = _split_qkv_heads(qkv, L, B, T, H, Dh)

    qn, rq = _qkn_fwd(q, cfg.qkn_eps)
    kn, rk = _qkn_fwd(k, cfg.qkn_eps)
    tau = jnp.broadcast_to(th_st["qk_t"].astype(jnp.float32)[:, None, :, :, :], (L, B, H, 1, 1)).reshape(M, 1, 1)

    S = _att_dot(qn, kn, (((2,), (2,)), ((0,), (0,))), False)
    P = jax.nn.softmax(S * tau, axis=-1)
    O = _att_dot(P, v, (((2,), (1,)), ((0,), (0,))), False)
    O_flat = _merge_heads(O, L, B, T, H, Dh)

    cot_a_br = (br * cot_a).reshape(L, N, D)
    g_Wo = _bmm_tn(O_flat, cot_a_br, False)

    ct_o_flat = _bmm_nt(cot_a_br, Wo, False)
    ct_o = ct_o_flat.reshape(L, B, T, H, Dh).transpose(0, 1, 3, 2, 4).reshape(M, T, Dh)

    gV = _att_dot(P, ct_o, (((1,), (1,)), ((0,), (0,))), False)
    gP = _att_dot(ct_o, v, (((2,), (2,)), ((0,), (0,))), False)
    g_logits = P * (gP - jnp.sum(P * gP, axis=-1, keepdims=True))
    g_qk_t = jnp.sum((g_logits * S).reshape(L, B, H, T, T), axis=(1, 3, 4)).reshape(L, H, 1, 1)

    g_S = g_logits * tau
    gQn = _att_dot(g_S, kn, (((2,), (1,)), ((0,), (0,))), False)
    gKn = _att_dot(g_S, qn, (((1,), (1,)), ((0,), (0,))), False)
    gQ = _qkn_bwd(gQn, qn, rq)
    gK = _qkn_bwd(gKn, kn, rk)

    g_qkv = jnp.concatenate([
        _merge_heads(gQ, L, B, T, H, Dh),
        _merge_heads(gK, L, B, T, H, Dh),
        _merge_heads(gV, L, B, T, H, Dh),
    ], axis=-1)
    g_Wqkv = _bmm_tn(u1.reshape(L, N, D), g_qkv, False)
    g_Wq = g_Wqkv[:, :, :D]
    g_Wk = g_Wqkv[:, :, D:2 * D]
    g_Wv = g_Wqkv[:, :, 2 * D:]

    # patch embedding, from the cotangent of the input of block 0
    du0_ct = _bmm_nt(g_qkv[0:1], Wqkv[0:1], False).reshape(B, T, D)
    g_xi = cot_a[0] + _ln_bwd(du0_ct, u1[0], rstd1[0])
    _, vjp_emb = jax.vjp(lambda pw, pb: VM.embed_from_wb(pw, pb, x, pos, cfg), theta["patch_W"], theta["patch_b"])
    g_patch_W, g_patch_b = vjp_emb(g_xi)

    g_blks = dict(Wq=g_Wq, Wk=g_Wk, Wv=g_Wv, Wo=g_Wo, W1=g_W1, b1=g_b1, W2=g_W2, b2=g_b2, qk_t=g_qk_t)
    return VM.unstack_blocks(g_blks, g_patch_W, g_patch_b, L)


# ------------------------------------------------------------------ full step

def wavefront_schedule(L: int):
    """Stages (k, n) of the start of the relaxation, after the first step: n steps on the last k blocks only.

    The error enters at the output and moves back by one vertex per step, so the blocks before the last k are
    still at their feedforward state, with zero displacement and zero error, and skipping them is exact.
    For L = 12: [(1, 1), (2, 2), (4, 4), (6, 4), (8, 4), (10, 4)], 20 steps in total.
    """
    assert L >= 3
    sched = [(1, 1)]
    t_done = 2
    for k in range(2, L, 2):
        n_st = 2 if k == 2 else 4
        sched.append((k, n_st))
        t_done += n_st
    return sched, t_done


def ep_live_vit(params: dict, x: jnp.ndarray, y: jnp.ndarray, pos: jnp.ndarray,
                cfg: VM.ViTConfig = VM.VIT_TI_112, *,
                beta: float = 0.05, ticks: int = 300, lmin: float = 0.28, lmax_mult: float = 0.90,
                equil_iters: int = 6, equil_rho: float = 0.60, max_ladder: float = 62.0, local_cap: bool = True,
                stop_tol: float = 1e-2, stop_every: int = 4, min_ticks: int = 32,
                wavefront: bool = True, gate_tol: float = 1.0):
    """One ΔPC update for ViT-Ti/16.

    Returns grads = {'theta', 'psi'}, the batch-mean loss of the feedforward pass, and diagnostics
    (lmax, lmax_med, ladder in decades, gated fraction, ratio_max, ticks = relaxation steps).
    """
    theta, psi = params["theta"], params["psi"]
    L = cfg.n_block
    B = x.shape[0]
    T, D, F = cfg.T, cfg.d_model, cfg.d_ffn

    # feedforward state and loss
    z0_af, x_inj = VM.free_phase(theta, x, pos, cfg)
    loss = VM.ce_loss_at_z(psi, z0_af[1][-1], y, cfg)

    # scales, preconditioner and heavy-ball band [lmin, lmax_mult * lmax]
    eq = equilibrate_vit(theta, z0_af, x_inj, cfg,
                         iters=equil_iters, equil_rho=equil_rho, max_ladder=max_ladder, local_cap=local_cap)
    ratios = eq["ratios"]
    zstep_a, zstep_h, zstep_f = eq["zstep"]
    ro = eq["ro"]
    log_C = eq["log_C"]
    inv_D = eq["inv_D"]
    c_beta = jnp.exp(log_C) * jnp.float32(beta)

    bpack = pack_blocks_vit(theta, cfg)

    lmax_eff = jnp.float32(lmax_mult) * lmax_analytic_vit(eq)
    alpha_b, mu_b = VM.heavy_ball(jnp.float32(lmin), lmax_eff)
    mu4 = mu_b[None, :, None, None]
    if inv_D is not None:
        al_ahf = tuple(alpha_b[None, :] * d for d in inv_D)
    else:
        al_ahf = (jnp.broadcast_to(alpha_b[None, :], (L, B)),) * 3

    # nudge at the first step, and its norm r0 for the divergence gate
    gC_last_0 = VM.head_grad_z(psi, z0_af[1][-1], y, cfg)
    g_f_last_0 = c_beta[:, None, None] * gC_last_0
    r0 = _norm_safe_b(g_f_last_0, B)

    bp_a0 = _slice_dict(bpack, 1, L) if L > 1 else None

    def _hb_update(z_cur, u, u_prev, g, al_s, zs_a_s, zs_f_s):
        du_a = mu4 * (u[0] - u_prev[0]) - al_s[0][:, :, None, None] * g[0]
        du_h = mu4 * (u[1] - u_prev[1]) - al_s[1][:, :, None, None] * g[1]
        du_f = mu4 * (u[2] - u_prev[2]) - al_s[2][:, :, None, None] * g[2]
        u_new = (u[0] + du_a, u[1] + du_h, u[2] + du_f)
        z_new = (
            z_cur[0] + zs_a_s[:, :, None, None] * du_a,
            z_cur[1] + zs_f_s[:, :, None, None] * du_f,
        )
        return z_new, u_new, u

    def _run_stage(z_cur, u, u_prev, l_start: int, n_steps: int):
        """n_steps heavy-ball steps on the blocks [l_start : L], two per scan iteration."""
        if n_steps <= 0:
            return z_cur, u, u_prev
        al_s = tuple(a[l_start:] for a in al_ahf)
        zs_a_s = zstep_a[l_start:]
        zs_f_s = zstep_f[l_start:]
        a_lo = l_start + 1
        bp_a_s = bp_a0 if l_start == 0 else (_slice_dict(bpack, a_lo, L) if a_lo < L else None)
        bp_m_s = bpack if l_start == 0 else _slice_dict(bpack, l_start, L)

        def relax_step(zc, uu, uup):
            g = live_grad_vit(bp_a_s, bp_m_s, psi, zc, uu, y, c_beta, ratios, cfg, l_start=l_start)
            return _hb_update(zc, uu, uup, g, al_s, zs_a_s, zs_f_s)

        def pair(c, _):
            return relax_step(*relax_step(*c)), None

        pairs, rem = divmod(n_steps, 2)
        c = (z_cur, u, u_prev)
        if pairs > 0:
            c, _ = lax.scan(pair, c, None, length=pairs)
        if rem == 1:
            c = relax_step(*c)
        return c

    def _probe_step(z_cur, u, u_prev):
        """One step on all blocks that also returns the gradient norm, the state before the step and its errors."""
        g, e_ahf = live_grad_vit(bp_a0, bpack, psi, z_cur, u, y, c_beta, ratios, cfg, l_start=0, return_e=True)
        r = _gnorm_safe(g, B)
        zn, un, upn = _hb_update(z_cur, u, u_prev, g, al_ahf, zstep_a, zstep_f)
        return zn, un, upn, r, z_cur, e_ahf

    use_wf = bool(wavefront and L >= 4)
    if use_wf:
        wf_sched, wf_t_done = wavefront_schedule(L)
        if not (ticks > wf_t_done and (stop_tol <= 0 or min_ticks >= wf_t_done)):
            use_wf = False

    if use_wf:
        # first step: only the output vertex f_{L-1} moves
        uf_1 = -al_ahf[2][L - 1:L, :, None, None] * g_f_last_0[None]
        ua_1 = jnp.zeros((1, B, T, D), jnp.float32)
        uh_1 = jnp.zeros((1, B, T, F), jnp.float32)
        za_1 = z0_af[0][L - 1:L]
        zf_1 = z0_af[1][L - 1:L] + zstep_f[L - 1:L, :, None, None] * uf_1
        z_s = (za_1, zf_1)
        u_s = (ua_1, uh_1, uf_1)
        up_s = (jnp.zeros_like(ua_1), jnp.zeros_like(uh_1), jnp.zeros_like(uf_1))

        def _grow(z_c, u_c, up_c, cur_k: int, new_k: int):
            """Add blocks [L - new_k : L - cur_k] at their feedforward state, with zero displacement."""
            if new_k == cur_k:
                return z_c, u_c, up_c
            lo_new, lo_old = L - new_k, L - cur_k
            pad_k = new_k - cur_k
            z_g = (
                jnp.concatenate([z0_af[0][lo_new:lo_old], z_c[0]], axis=0),
                jnp.concatenate([z0_af[1][lo_new:lo_old], z_c[1]], axis=0),
            )
            pz = lambda a: jnp.concatenate([jnp.zeros((pad_k,) + a.shape[1:], a.dtype), a], axis=0)
            return z_g, tuple(pz(a) for a in u_c), tuple(pz(a) for a in up_c)

        cur_k = 1
        for new_k, n_st in wf_sched:
            z_s, u_s, up_s = _grow(z_s, u_s, up_s, cur_k, new_k)
            cur_k = new_k
            z_s, u_s, up_s = _run_stage(z_s, u_s, up_s, l_start=L - new_k, n_steps=n_st)
        z_cur, u_cur, up_cur = _grow(z_s, u_s, up_s, cur_k, L)
        t_done = wf_t_done
    else:
        z_cur = z0_af
        u_cur = (
            jnp.zeros((L, B, T, D), jnp.float32),
            jnp.zeros((L, B, T, F), jnp.float32),
            jnp.zeros((L, B, T, D), jnp.float32),
        )
        up_cur = u_cur
        t_done = 0

    # relaxation of all blocks; every stop_every steps, stop once the errors change by less than stop_tol
    if stop_tol > 0:
        first_check = max(stop_every, min_ticks - stop_every, ((t_done + stop_every) // stop_every) * stop_every)
        rem_to_first = first_check - t_done
        z_cur, u_cur, up_cur = _run_stage(z_cur, u_cur, up_cur, l_start=0, n_steps=rem_to_first - 1)
        z_cur, u_cur, up_cur, r_last, z_ro0, e_ro0 = _probe_step(z_cur, u_cur, up_cur)

        def chunk(c):
            zc, uc, upc, t, _rl, _ch, _zro, e_prev = c
            zc, uc, upc = _run_stage(zc, uc, upc, l_start=0, n_steps=stop_every - 1)
            zc, uc, upc, rl, z_ro, e_ro = _probe_step(zc, uc, upc)
            change = _e_rel_change_lmax(e_ro, e_prev)
            return zc, uc, upc, t + stop_every, rl, change, z_ro, e_ro

        def cond(c):
            t, change = c[3], c[5]
            return (t < ticks) & ((t < min_ticks) | (change >= stop_tol))

        init_c = (z_cur, u_cur, up_cur, jnp.int32(first_check), r_last, jnp.float32(jnp.inf), z_ro0, e_ro0)
        _, u_fin, _, used, r1, change, z_ro_fin, e_ro_fin = lax.while_loop(cond, chunk, init_c)
    else:
        rem = ticks - t_done
        z_cur, u_cur, up_cur = _run_stage(z_cur, u_cur, up_cur, l_start=0, n_steps=rem - 1)
        _, u_fin, _, r1, z_ro_fin, e_ro_fin = _probe_step(z_cur, u_cur, up_cur)
        used = jnp.int32(ticks)

    # gate: drop the samples whose gradient norm grew (ratio >= gate_tol) or became non-finite
    ratio = r1 / (r0 + 1e-30)
    keep = (
        jnp.isfinite(ratio)
        & jnp.all(jnp.stack([jnp.all(jnp.isfinite(a.reshape(a.shape[0], B, -1)), axis=(0, 2)) for a in u_fin]), 0)
        & jnp.all(jnp.stack([jnp.all(jnp.isfinite(a.reshape(a.shape[0], B, -1)), axis=(0, 2)) for a in z_ro_fin]), 0)
        & jnp.all(jnp.stack([jnp.all(jnp.isfinite(a.reshape(a.shape[0], B, -1)), axis=(0, 2)) for a in e_ro_fin]), 0)
    )
    if gate_tol > 0:
        keep = keep & (ratio < gate_tol)

    keep4 = keep.reshape(1, B, 1, 1)
    z_safe = tuple(jnp.where(keep4, z_, 0.0) for z_ in z_ro_fin)
    e_masked = tuple(jnp.where(keep4, e_, 0.0) for e_ in e_ro_fin)

    g_theta = live_readout_vit(theta, x, pos, z_safe, e_masked, beta, ro, zstep_h, cfg)

    # head: gradient of the loss at the relaxed output
    z_last_live = z_ro_fin[1][-1]
    if gate_tol > 0:
        g_psi = lax.cond(
            jnp.all(keep),
            lambda: VM.head_grad_psi(psi, z_last_live, y, cfg),
            lambda: VM.head_grad_psi(psi, z_last_live, y, cfg, keep=keep),
        )
    else:
        g_psi = VM.head_grad_psi(psi, z_last_live, y, cfg)

    grads = {"theta": g_theta, "psi": g_psi}

    log_sa, log_sh, log_sf = eq["log_s"]
    all_log10 = jnp.concatenate([log_sa, log_sh, log_sf], axis=0) / jnp.float32(math.log(10.0))
    mean_log10 = jnp.mean(all_log10, axis=1)
    info = dict(
        lmax=jnp.max(lmax_eff).astype(jnp.float32),
        lmax_med=jnp.median(lmax_eff).astype(jnp.float32),
        ladder=jnp.max(mean_log10) - jnp.min(mean_log10),
        gated=1.0 - jnp.mean(keep.astype(jnp.float32)),
        ratio_max=jnp.max(jnp.where(jnp.isfinite(ratio), ratio, jnp.inf)),
        ticks=jnp.asarray(used, jnp.float32),
    )
    return grads, loss, info
