"""TanPC for ViT-Ti/16: the tangent model at the feedforward state, equilibrated precisions and heavy ball.

Every quantity of the operating point (normalisations, attention probabilities, GELU derivatives, head gradients)
is computed once per update by the feedforward pass and reused by the equilibration, every relaxation step and the
Hebbian readout. Numerics: feedforward pass and readout in fp32; the operating point is stored in bf16 for the
equilibration and the relaxation, whose matrix products take bf16 inputs (fp32 accumulation); fp32 state.
"""
import math
import jax
import jax.numpy as jnp
from jax import lax

import vit_model as VM
import vit_dpc as VL


def _mm16(x, w):
    """(K, N, I) @ (K, I, O) with bf16 inputs and output."""
    return VL._bmm(x, w, True).astype(jnp.bfloat16)


def _mm16_nt(x, w):
    """(K, N, O) @ (K, I, O)^T with bf16 inputs and output."""
    return VL._bmm_nt(x, w, True).astype(jnp.bfloat16)


def _ln_bwd_c(g, u, rstd):
    """Transposed LayerNorm Jacobian at a stored (bf16) operating point, computed in fp32."""
    return VL._ln_bwd(g, u.astype(jnp.float32), rstd)


def _qkn_bwd_c(g, qn, rq):
    """Transposed Jacobian of the query-key normalisation at a stored (bf16) operating point, computed in fp32."""
    return VL._qkn_bwd(g, qn.astype(jnp.float32), rq)


def pack_blocks_tan(theta: dict, cfg: VM.ViTConfig) -> dict:
    """Block weights stacked along the layer axis: fp32 for the feedforward pass and readout, bf16 for relaxation."""
    th_st = VM.stack_blocks(theta, cfg.n_block)
    Wqkv_f32 = jnp.concatenate([th_st["Wq"], th_st["Wk"], th_st["Wv"]], axis=2).astype(jnp.float32)
    Wo_f32 = th_st["Wo"].astype(jnp.float32)
    W1_f32 = th_st["W1"].astype(jnp.float32)
    W2_f32 = th_st["W2"].astype(jnp.float32)
    return dict(
        Wqkv_f32=Wqkv_f32,
        Wo_f32=Wo_f32,
        W1_f32=W1_f32,
        W2_f32=W2_f32,
        b1=th_st["b1"].astype(jnp.float32),
        Wqkv=Wqkv_f32.astype(jnp.bfloat16),
        Wo=Wo_f32.astype(jnp.bfloat16),
        W1=W1_f32.astype(jnp.bfloat16),
        W2=W2_f32.astype(jnp.bfloat16),
        qk_t=th_st["qk_t"].astype(jnp.float32),
    )


def _slice_attn(bp: dict, cache: dict, lo: int, hi: int, B: int, H: int):
    """Weights and bf16 operating point of the attention edges of blocks [lo : hi]."""
    m_lo, m_hi = lo * B * H, hi * B * H
    w = dict(Wqkv=bp["Wqkv"][lo:hi], Wo=bp["Wo"][lo:hi])
    c = dict(
        u1=cache["u1_bf"][lo:hi],
        rstd1=cache["rstd1"][lo:hi],
        qn=cache["qn_bf"][m_lo:m_hi],
        kn=cache["kn_bf"][m_lo:m_hi],
        v=cache["v_bf"][m_lo:m_hi],
        rq=cache["rq"][m_lo:m_hi],
        rk=cache["rk"][m_lo:m_hi],
        P=cache["P_bf"][m_lo:m_hi],
        tau=cache["tau"][m_lo:m_hi],
    )
    return w, c


def _slice_mlp(bp: dict, cache: dict, lo: int, hi: int):
    """Weights and bf16 operating point of the MLP edges of blocks [lo : hi]."""
    w = dict(W1=bp["W1"][lo:hi], W2=bp["W2"][lo:hi])
    c = dict(u2=cache["u2_bf"][lo:hi], rstd2=cache["rstd2"][lo:hi], gprime=cache["gprime_bf"][lo:hi])
    return w, c


# ------------------------------------------------------------------ operating point

def build_tan_cache(params: dict, bpack: dict, x: jnp.ndarray, y: jnp.ndarray,
                    pos: jnp.ndarray, cfg: VM.ViTConfig) -> dict:
    """Feedforward pass (fp32) and every quantity of the operating point, in fp32 and in bf16."""
    theta, psi = params["theta"], params["psi"]
    L = cfg.n_block
    B = x.shape[0]
    T, D, F = cfg.T, cfg.d_model, cfg.d_ffn
    H, Dh = cfg.n_head, cfg.head_dim
    N = B * T
    M = L * B * H

    (za, zf), x_inj = VM.free_phase(theta, x, pos, cfg)
    prevs = jnp.concatenate([x_inj[None], zf[:-1]], axis=0)

    # attention of all blocks
    u1, rstd1 = VL._ln_fwd(prevs, cfg.norm_eps)
    qkv = VL._bmm(u1.reshape(L, N, D), bpack["Wqkv_f32"], False)
    q, k, v = VL._split_qkv_heads(qkv, L, B, T, H, Dh)
    qn, rq = VL._qkn_fwd(q, cfg.qkn_eps)
    kn, rk = VL._qkn_fwd(k, cfg.qkn_eps)
    tau = jnp.broadcast_to(bpack["qk_t"][:, None, :, :, :], (L, B, H, 1, 1)).reshape(M, 1, 1)
    S = VL._att_dot(qn, kn, (((2,), (2,)), ((0,), (0,))), False)
    P = jax.nn.softmax(S * tau, axis=-1)
    O_att = VL._att_dot(P, v, (((2,), (1,)), ((0,), (0,))), False)

    # MLP of all blocks
    u2, rstd2 = VL._ln_fwd(za, cfg.norm_eps)
    pre = VL._bmm(u2.reshape(L, N, D), bpack["W1_f32"], False).reshape(L, B, T, F) + bpack["b1"][:, None, None, :]
    z_h, gprime = VL._gelu_fwd_deriv(pre)

    # head: loss, nudge direction and head gradient at the output
    z_last = zf[-1]
    loss = VM.ce_loss_at_z(psi, z_last, y, cfg)
    gC_last = VM.head_grad_z(psi, z_last, y, cfg)
    g_psi_free = VM.head_grad_psi(psi, z_last, y, cfg)

    bf = lambda a: a.astype(jnp.bfloat16)
    return dict(
        u1=u1, rstd1=rstd1, qn=qn, kn=kn, v=v, rq=rq, rk=rk, S=S, P=P, O_att=O_att, tau=tau,
        u2=u2, rstd2=rstd2, z_h=z_h, gprime=gprime,
        u1_bf=bf(u1), qn_bf=bf(qn), kn_bf=bf(kn), v_bf=bf(v), P_bf=bf(P), u2_bf=bf(u2), gprime_bf=bf(gprime),
        z_last=z_last, loss=loss, gC_last=gC_last, g_psi_free=g_psi_free,
    )


# ------------------------------------------------------------------ edges of the tangent model

def _attn_slice_tan(u_prev, u_a, r_f2a, w, c, cfg: VM.ViTConfig):
    """Attention edges f_{l-1} -> a_l of K blocks: error e_a and the gradient it sends to f_{l-1}."""
    K, B, T, D = u_prev.shape
    N = B * T
    H, Dh = cfg.n_head, cfg.head_dim
    M = K * B * H
    br = jnp.float32(cfg.branch_scale)

    u1, rstd1 = c["u1"], c["rstd1"]
    qn, kn, v, rq, rk = c["qn"], c["kn"], c["v"], c["rq"], c["rk"]
    P_bf, tau = c["P"], c["tau"]
    P_f32 = P_bf.astype(jnp.float32)

    du1 = _ln_bwd_c(u_prev, u1, rstd1)
    dqkv = _mm16(du1.reshape(K, N, D), w["Wqkv"])
    dq, dk, dv = VL._split_qkv_heads(dqkv, K, B, T, H, Dh)
    dqn = _qkn_bwd_c(dq, qn, rq)
    dkn = _qkn_bwd_c(dk, kn, rk)

    dS = (VL._att_dot(dqn, kn, (((2,), (2,)), ((0,), (0,))), True)
          + VL._att_dot(qn, dkn, (((2,), (2,)), ((0,), (0,))), True)) * tau
    dP = P_f32 * (dS - jnp.sum(P_f32 * dS, axis=-1, keepdims=True))
    dO = (VL._att_dot(P_bf, dv, (((2,), (1,)), ((0,), (0,))), True)
          + VL._att_dot(dP, v, (((2,), (1,)), ((0,), (0,))), True))

    dO_flat = VL._merge_heads(dO, K, B, T, H, Dh)
    du_branch = br * _mm16(dO_flat, w["Wo"]).astype(jnp.float32).reshape(K, B, T, D)

    r4 = r_f2a[:, :, None, None]
    e_a = u_a - r4 * (u_prev + du_branch)
    re_a = r4 * e_a

    ct_o_in = (br * re_a).reshape(K, N, D)
    ct_o_flat = _mm16_nt(ct_o_in, w["Wo"])
    ct_o = ct_o_flat.reshape(K, B, T, H, Dh).transpose(0, 1, 3, 2, 4).reshape(M, T, Dh)

    gV = VL._att_dot(P_bf, ct_o, (((1,), (1,)), ((0,), (0,))), True)
    gP = VL._att_dot(ct_o, v, (((2,), (2,)), ((0,), (0,))), True)
    g_S = P_f32 * (gP - jnp.sum(P_f32 * gP, axis=-1, keepdims=True)) * tau
    gQn = VL._att_dot(g_S, kn, (((2,), (1,)), ((0,), (0,))), True)
    gKn = VL._att_dot(g_S, qn, (((1,), (1,)), ((0,), (0,))), True)
    gQ = _qkn_bwd_c(gQn, qn, rq)
    gK = _qkn_bwd_c(gKn, kn, rk)

    g_qkv = jnp.concatenate([
        VL._merge_heads(gQ, K, B, T, H, Dh),
        VL._merge_heads(gK, K, B, T, H, Dh),
        VL._merge_heads(gV, K, B, T, H, Dh),
    ], axis=-1)
    du1_ct = _mm16_nt(g_qkv, w["Wqkv"]).reshape(K, B, T, D)
    dv_ct = _ln_bwd_c(du1_ct, u1, rstd1)
    return e_a, re_a + dv_ct


def _mlp_slice_tan(u_a, u_h, u_f, r_a2h, r_a2f, r_h2f, w, c, cfg: VM.ViTConfig):
    """MLP edges of K blocks: hidden edge a -> h (GELU) and output edge (a, h) -> f."""
    K, B, T, D = u_a.shape
    N = B * T
    F = cfg.d_ffn
    br = jnp.float32(cfg.branch_scale)

    u2, rstd2 = c["u2"], c["rstd2"]
    gprime = c["gprime"].astype(jnp.float32)

    du2 = _ln_bwd_c(u_a, u2, rstd2)
    dpre = _mm16(du2.reshape(K, N, D), w["W1"]).astype(jnp.float32).reshape(K, B, T, F)

    r_ah = r_a2h[:, :, None, None]
    e_h = u_h - r_ah * (gprime * dpre)
    re_h = r_ah * e_h
    dpre_ct = (re_h * gprime).reshape(K, N, F)
    du2_ct = _mm16_nt(dpre_ct, w["W1"]).reshape(K, B, T, D)
    da_from_h = _ln_bwd_c(du2_ct, u2, rstd2)

    df_branch = br * _mm16(u_h.reshape(K, N, F), w["W2"]).astype(jnp.float32).reshape(K, B, T, D)

    r_af = r_a2f[:, :, None, None]
    r_hf = r_h2f[:, :, None, None]
    e_f = u_f - r_af * u_a - r_hf * df_branch
    da_from_f = r_af * e_f

    re_fh_in = (br * (r_hf * e_f)).reshape(K, N, D)
    dh_from_f = _mm16_nt(re_fh_in, w["W2"]).astype(jnp.float32).reshape(K, B, T, F)
    return e_h, da_from_h, e_f, da_from_f, dh_from_f


def tan_grad_tail(w_a, c_a, w_m, c_m, u_ahf, gC_scaled, ratios, cfg: VM.ViTConfig, *,
                  l_start: int = 0, return_e: bool = False):
    """Energy gradient with respect to the displacements u = (u_a, u_h, u_f) of the blocks [l_start : L]."""
    ua, uh, uf = u_ahf
    r_f2a, r_a2h, r_a2f, r_h2f = ratios
    L = cfg.n_block

    a_lo = l_start + 1
    if a_lo < L:
        e_a_rest, g_prev_rest = _attn_slice_tan(uf[:-1], ua[1:], r_f2a[a_lo - 1:], w_a, c_a, cfg)
        e_a = jnp.concatenate([ua[0:1], e_a_rest], axis=0)
    else:
        e_a = ua
        g_prev_rest = None

    e_h, da_h, e_f, da_f, dh_f = _mlp_slice_tan(
        ua, uh, uf, r_a2h[l_start:], r_a2f[l_start:], r_h2f[l_start:], w_m, c_m, cfg,
    )

    gf_last = e_f[-1] + gC_scaled
    ga = e_a - da_h - da_f
    gh = e_h - dh_f
    if g_prev_rest is not None:
        gf = jnp.concatenate([e_f[:-1] - g_prev_rest, gf_last[None]], axis=0)
    else:
        gf = gf_last[None]

    if return_e:
        return (ga, gh, gf), (e_a, e_h, e_f)
    return (ga, gh, gf)


# ------------------------------------------------------------------ equilibrated precisions

def equilibrate_tan(bpack: dict, cache: dict, cfg: VM.ViTConfig, *,
                    iters: int = 6, equil_rho: float = 0.60, max_ladder: float = 62.0, local_cap: bool = True) -> dict:
    """Gains of the edges at the stored operating point (Lanczos, bf16) and the scales they give."""
    u2, rstd2, gprime = cache["u2_bf"], cache["rstd2"], cache["gprime_bf"]
    u1, rstd1 = cache["u1_bf"], cache["rstd1"]
    qn, kn, v, rq, rk = cache["qn_bf"], cache["kn_bf"], cache["v_bf"], cache["rq"], cache["rk"]
    P_bf, tau = cache["P_bf"], cache["tau"]
    L, B, T, D = u2.shape
    N = B * T
    H, Dh, F = cfg.n_head, cfg.head_dim, cfg.d_ffn
    M = L * B * H
    br = jnp.float32(cfg.branch_scale)
    Wqkv, Wo, W1 = bpack["Wqkv"], bpack["Wo"], bpack["W1"]

    def hid_jtj(uv):
        gp = gprime.astype(jnp.float32)
        du = _ln_bwd_c(uv, u2, rstd2)
        dpre = _mm16(du.reshape(L, N, D), W1).astype(jnp.float32).reshape(L, B, T, F)
        dpre_ct = (dpre * (gp * gp)).reshape(L, N, F)
        du_ct = _mm16_nt(dpre_ct, W1).reshape(L, B, T, D)
        return _ln_bwd_c(du_ct, u2, rstd2)

    def att_jtj(uv):
        P_f32 = P_bf.astype(jnp.float32)
        du = _ln_bwd_c(uv, u1, rstd1)
        dqkv = _mm16(du.reshape(L, N, D), Wqkv)
        dq, dk, dv = VL._split_qkv_heads(dqkv, L, B, T, H, Dh)
        dqn = _qkn_bwd_c(dq, qn, rq)
        dkn = _qkn_bwd_c(dk, kn, rk)
        dS = (VL._att_dot(dqn, kn, (((2,), (2,)), ((0,), (0,))), True)
              + VL._att_dot(qn, dkn, (((2,), (2,)), ((0,), (0,))), True)) * tau
        dP = P_f32 * (dS - jnp.sum(P_f32 * dS, axis=-1, keepdims=True))
        dO = (VL._att_dot(P_bf, dv, (((2,), (1,)), ((0,), (0,))), True)
              + VL._att_dot(dP, v, (((2,), (1,)), ((0,), (0,))), True))
        y_br = _mm16(VL._merge_heads(dO, L, B, T, H, Dh), Wo).astype(jnp.float32).reshape(L, B, T, D)
        y_vec = uv + br * y_br
        ct_o_in = (br * y_vec).reshape(L, N, D)
        ct_o_flat = _mm16_nt(ct_o_in, Wo)
        ct_o = ct_o_flat.reshape(L, B, T, H, Dh).transpose(0, 1, 3, 2, 4).reshape(M, T, Dh)
        gV = VL._att_dot(P_bf, ct_o, (((1,), (1,)), ((0,), (0,))), True)
        gP = VL._att_dot(ct_o, v, (((2,), (2,)), ((0,), (0,))), True)
        g_S = P_f32 * (gP - jnp.sum(P_f32 * gP, axis=-1, keepdims=True)) * tau
        gQn = VL._att_dot(g_S, kn, (((2,), (1,)), ((0,), (0,))), True)
        gKn = VL._att_dot(g_S, qn, (((1,), (1,)), ((0,), (0,))), True)
        gQ = _qkn_bwd_c(gQn, qn, rq)
        gK = _qkn_bwd_c(gKn, kn, rk)
        g_qkv = jnp.concatenate([
            VL._merge_heads(gQ, L, B, T, H, Dh),
            VL._merge_heads(gK, L, B, T, H, Dh),
            VL._merge_heads(gV, L, B, T, H, Dh),
        ], axis=-1)
        du_ct = _mm16_nt(g_qkv, Wqkv).reshape(L, B, T, D)
        return y_vec + _ln_bwd_c(du_ct, u1, rstd1)

    g_hids = VL.lanczos_gain(hid_jtj, (L, B, T, D), iters)
    sig_w2 = VL._mat_op_norm_batched(bpack["W2_f32"], iters=16)
    g_hfs = jnp.broadcast_to((jnp.float32(abs(cfg.branch_scale)) * sig_w2)[:, None], (L, B))
    g_atts = VL.lanczos_gain(att_jtj, (L, B, T, D), iters)
    return VL.scales_from_gains(g_atts, g_hids, g_hfs, equil_rho=equil_rho, max_ladder=max_ladder, local_cap=local_cap)


# ------------------------------------------------------------------ Hebbian readout

def tan_readout_vit(theta: dict, bpack: dict, cache: dict, x: jnp.ndarray, pos: jnp.ndarray,
                    e_hat_ahf, beta: float, ro_ahf, cfg: VM.ViTConfig) -> dict:
    """Weight updates of all blocks and of the patch embedding at the operating point (fp32)."""
    ea, eh, ef = e_hat_ahf
    roa, roh, rof = ro_ahf
    L, B, T, D = ea.shape
    N = B * T
    H, Dh, F = cfg.n_head, cfg.head_dim, cfg.d_ffn
    M = L * B * H
    br = jnp.float32(cfg.branch_scale)
    inv_bB = jnp.float32(-1.0 / (beta * B))

    cot_a = (roa[:, :, None, None] * inv_bB) * ea
    cot_h = (roh[:, :, None, None] * inv_bB) * eh
    cot_f = (rof[:, :, None, None] * inv_bB) * ef

    # MLP
    cot_f_br = br * cot_f
    g_W2 = VL._bmm_tn(cache["z_h"].reshape(L, N, F), cot_f_br.reshape(L, N, D), False)
    g_b2 = jnp.sum(cot_f_br, axis=(1, 2))

    dpre_ct = cot_h * cache["gprime"]
    g_W1 = VL._bmm_tn(cache["u2"].reshape(L, N, D), dpre_ct.reshape(L, N, F), False)
    g_b1 = jnp.sum(dpre_ct, axis=(1, 2))

    # attention
    O_flat = VL._merge_heads(cache["O_att"], L, B, T, H, Dh)
    cot_a_br = (br * cot_a).reshape(L, N, D)
    g_Wo = VL._bmm_tn(O_flat, cot_a_br, False)

    ct_o_flat = VL._bmm_nt(cot_a_br, bpack["Wo_f32"], False)
    ct_o = ct_o_flat.reshape(L, B, T, H, Dh).transpose(0, 1, 3, 2, 4).reshape(M, T, Dh)

    P = cache["P"]
    v = cache["v"]
    qn, kn, rq, rk = cache["qn"], cache["kn"], cache["rq"], cache["rk"]
    tau = cache["tau"]

    gV = VL._att_dot(P, ct_o, (((1,), (1,)), ((0,), (0,))), False)
    gP = VL._att_dot(ct_o, v, (((2,), (2,)), ((0,), (0,))), False)
    g_logits = P * (gP - jnp.sum(P * gP, axis=-1, keepdims=True))
    g_qk_t = jnp.sum((g_logits * cache["S"]).reshape(L, B, H, T, T), axis=(1, 3, 4)).reshape(L, H, 1, 1)

    g_S = g_logits * tau
    gQn = VL._att_dot(g_S, kn, (((2,), (1,)), ((0,), (0,))), False)
    gKn = VL._att_dot(g_S, qn, (((1,), (1,)), ((0,), (0,))), False)
    gQ = VL._qkn_bwd(gQn, qn, rq)
    gK = VL._qkn_bwd(gKn, kn, rk)

    g_qkv = jnp.concatenate([
        VL._merge_heads(gQ, L, B, T, H, Dh),
        VL._merge_heads(gK, L, B, T, H, Dh),
        VL._merge_heads(gV, L, B, T, H, Dh),
    ], axis=-1)
    g_Wqkv = VL._bmm_tn(cache["u1"].reshape(L, N, D), g_qkv, False)
    g_Wq = g_Wqkv[:, :, :D]
    g_Wk = g_Wqkv[:, :, D:2 * D]
    g_Wv = g_Wqkv[:, :, 2 * D:]

    # patch embedding, from the cotangent of the input of block 0
    du0_ct = VL._bmm_nt(g_qkv[0:1], bpack["Wqkv_f32"][0:1], False).reshape(B, T, D)
    g_xi = cot_a[0] + VL._ln_bwd(du0_ct, cache["u1"][0], cache["rstd1"][0])
    _, vjp_emb = jax.vjp(lambda pw, pb: VM.embed_from_wb(pw, pb, x, pos, cfg), theta["patch_W"], theta["patch_b"])
    g_patch_W, g_patch_b = vjp_emb(g_xi)

    g_blks = dict(Wq=g_Wq, Wk=g_Wk, Wv=g_Wv, Wo=g_Wo, W1=g_W1, b1=g_b1, W2=g_W2, b2=g_b2, qk_t=g_qk_t)
    return VM.unstack_blocks(g_blks, g_patch_W, g_patch_b, L)


# ------------------------------------------------------------------ full step

def ep_tanpc_vit(params: dict, x: jnp.ndarray, y: jnp.ndarray, pos: jnp.ndarray,
                 cfg: VM.ViTConfig = VM.VIT_TI_112, *,
                 beta: float = 0.05, ticks: int = 300, lmin: float = 0.28, lmax_mult: float = 0.90,
                 equil_iters: int = 6, equil_rho: float = 0.60, max_ladder: float = 62.0, local_cap: bool = True,
                 stop_tol: float = 1e-2, stop_every: int = 4, min_ticks: int = 32,
                 wavefront: bool = True, gate_tol: float = 1.0):
    """One TanPC update for ViT-Ti/16.

    Returns grads = {'theta', 'psi'}, the batch-mean loss of the feedforward pass, and diagnostics
    (lmax, lmax_med, ladder in decades, gated fraction, ratio_max, ticks = relaxation steps).
    """
    theta, psi = params["theta"], params["psi"]
    L = cfg.n_block
    B = x.shape[0]
    T, D, F, H = cfg.T, cfg.d_model, cfg.d_ffn, cfg.n_head

    bpack = pack_blocks_tan(theta, cfg)
    cache = build_tan_cache(params, bpack, x, y, pos, cfg)

    # scales, preconditioner and heavy-ball band [lmin, lmax_mult * lmax]
    eq = equilibrate_tan(bpack, cache, cfg,
                         iters=equil_iters, equil_rho=equil_rho, max_ladder=max_ladder, local_cap=local_cap)
    ratios = eq["ratios"]
    ro = eq["ro"]
    log_C = eq["log_C"]
    inv_D = eq["inv_D"]
    c_beta = jnp.exp(log_C) * jnp.float32(beta)
    gC_scaled = c_beta[:, None, None] * cache["gC_last"]

    lmax_eff = jnp.float32(lmax_mult) * VL.lmax_analytic_vit(eq)
    alpha_b, mu_b = VM.heavy_ball(jnp.float32(lmin), lmax_eff)
    mu4 = mu_b[None, :, None, None]
    if inv_D is not None:
        al_ahf = tuple(alpha_b[None, :] * d for d in inv_D)
    else:
        al_ahf = (jnp.broadcast_to(alpha_b[None, :], (L, B)),) * 3

    r0 = VL._norm_safe_b(gC_scaled, B)

    w_a0, c_a0 = _slice_attn(bpack, cache, 1, L, B, H) if L > 1 else (None, None)
    w_m0, c_m0 = _slice_mlp(bpack, cache, 0, L)

    def _run_stage(u, u_prev, l_start: int, n_steps: int):
        """n_steps heavy-ball steps on the blocks [l_start : L], two per scan iteration."""
        if n_steps <= 0:
            return u, u_prev
        al_s = tuple(a[l_start:] for a in al_ahf)
        a_lo = l_start + 1
        if l_start == 0:
            w_a, c_a, w_m, c_m = w_a0, c_a0, w_m0, c_m0
        else:
            w_a, c_a = _slice_attn(bpack, cache, a_lo, L, B, H) if a_lo < L else (None, None)
            w_m, c_m = _slice_mlp(bpack, cache, l_start, L)

        def relax_step(uu, uup):
            g = tan_grad_tail(w_a, c_a, w_m, c_m, uu, gC_scaled, ratios, cfg, l_start=l_start)
            un = tuple(a + mu4 * (a - b) - al[:, :, None, None] * gg for a, b, al, gg in zip(uu, uup, al_s, g))
            return un, uu

        def pair(c, _):
            return relax_step(*relax_step(*c)), None

        pairs, rem = divmod(n_steps, 2)
        c = (u, u_prev)
        if pairs > 0:
            c, _ = lax.scan(pair, c, None, length=pairs)
        if rem == 1:
            c = relax_step(*c)
        return c

    def _probe_step(u, u_prev):
        """One step on all blocks that also returns the gradient norm and the errors before the step."""
        g, e_ahf = tan_grad_tail(w_a0, c_a0, w_m0, c_m0, u, gC_scaled, ratios, cfg, l_start=0, return_e=True)
        r = VL._gnorm_safe(g, B)
        un = tuple(a + mu4 * (a - b) - al[:, :, None, None] * gg for a, b, al, gg in zip(u, u_prev, al_ahf, g))
        return un, u, r, e_ahf

    # start of the relaxation on the last blocks only (see vit_dpc.wavefront_schedule)
    use_wf = bool(wavefront and L >= 4)
    if use_wf:
        wf_sched, wf_t_done = VL.wavefront_schedule(L)
        if not (ticks > wf_t_done and (stop_tol <= 0 or min_ticks >= wf_t_done)):
            use_wf = False

    if use_wf:
        uf_1 = -al_ahf[2][L - 1:L, :, None, None] * gC_scaled[None]
        ua_1 = jnp.zeros((1, B, T, D), jnp.float32)
        uh_1 = jnp.zeros((1, B, T, F), jnp.float32)
        u_s = (ua_1, uh_1, uf_1)
        up_s = (jnp.zeros_like(ua_1), jnp.zeros_like(uh_1), jnp.zeros_like(uf_1))

        def _grow(u_c, up_c, cur_k: int, new_k: int):
            if new_k == cur_k:
                return u_c, up_c
            pad_k = new_k - cur_k
            pz = lambda a: jnp.concatenate([jnp.zeros((pad_k,) + a.shape[1:], a.dtype), a], axis=0)
            return tuple(pz(a) for a in u_c), tuple(pz(a) for a in up_c)

        cur_k = 1
        for new_k, n_st in wf_sched:
            u_s, up_s = _grow(u_s, up_s, cur_k, new_k)
            cur_k = new_k
            u_s, up_s = _run_stage(u_s, up_s, l_start=L - new_k, n_steps=n_st)
        u_cur, up_cur = _grow(u_s, up_s, cur_k, L)
        t_done = wf_t_done
    else:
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
        u_cur, up_cur = _run_stage(u_cur, up_cur, l_start=0, n_steps=rem_to_first - 1)
        u_cur, up_cur, r_last, e_ro0 = _probe_step(u_cur, up_cur)

        def chunk(c):
            uc, upc, t, _rl, _ch, e_prev = c
            uc, upc = _run_stage(uc, upc, l_start=0, n_steps=stop_every - 1)
            uc, upc, rl, e_ro = _probe_step(uc, upc)
            change = VL._e_rel_change_lmax(e_ro, e_prev)
            return uc, upc, t + stop_every, rl, change, e_ro

        def cond(c):
            t, change = c[2], c[4]
            return (t < ticks) & ((t < min_ticks) | (change >= stop_tol))

        init_c = (u_cur, up_cur, jnp.int32(first_check), r_last, jnp.float32(jnp.inf), e_ro0)
        u_fin, _, used, r1, _, e_ro_fin = lax.while_loop(cond, chunk, init_c)
    else:
        rem = ticks - t_done
        u_cur, up_cur = _run_stage(u_cur, up_cur, l_start=0, n_steps=rem - 1)
        u_fin, _, r1, e_ro_fin = _probe_step(u_cur, up_cur)
        used = jnp.int32(ticks)

    # gate: drop the samples whose gradient norm grew (ratio >= gate_tol) or became non-finite
    ratio = r1 / (r0 + 1e-30)
    keep = (
        jnp.isfinite(ratio)
        & jnp.all(jnp.stack([jnp.all(jnp.isfinite(a.reshape(a.shape[0], B, -1)), axis=(0, 2)) for a in u_fin]), 0)
        & jnp.all(jnp.stack([jnp.all(jnp.isfinite(a.reshape(a.shape[0], B, -1)), axis=(0, 2)) for a in e_ro_fin]), 0)
    )
    if gate_tol > 0:
        keep = keep & (ratio < gate_tol)

    keep4 = keep.reshape(1, B, 1, 1)
    e_masked = tuple(jnp.where(keep4, e_, 0.0) for e_ in e_ro_fin)

    g_theta = tan_readout_vit(theta, bpack, cache, x, pos, e_masked, beta, ro, cfg)

    if gate_tol > 0:
        g_psi = lax.cond(
            jnp.all(keep),
            lambda: cache["g_psi_free"],
            lambda: VM.head_grad_psi(psi, cache["z_last"], y, cfg, keep=keep),
        )
    else:
        g_psi = cache["g_psi_free"]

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
    return grads, cache["loss"], info
