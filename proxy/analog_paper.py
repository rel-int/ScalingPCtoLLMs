"""Analog non-idealities (the physical-hardware section and its appendix, Table 6): the reference transformer trained
for 1000 steps on a simulated chip, following the non-ideality models of Jeong et al. (2026). Every phase runs on the
chip: the free phase, every relaxation step and the readout of the update. Reported: the validation perplexity of the
network on the chip, and the cosine of each update with the backpropagation gradient of that network's loss with
respect to the stored weights.

Learners (--trainer): pc, TanPC or ΔPC (--form tg | lv), with equilibrated precisions and heavy ball on [0.1, 8];
pat, physics-aware training: forward pass on the chip, backward pass through the ideal network; bp, the digital twin:
backpropagation on the ideal network, deployed on the chip.

Non-idealities, on the crossbar weights (the attention and MLP matrices; embeddings and head are digital):
  --mismatch s      static mismatch W (1 + s xi), xi ~ N(0, 1) fixed per weight, clipped at >= 0.01
  --branches c      the signed weight as two non-negative branches with a common-mode conductance c mean|W| (per
                    matrix), each with its own mismatch: (W+ + cm)(1 + s xi+) - (W- + cm)(1 + s xi-)
  --sat_q q         per-synapse saturation in the two MLP matrices: sum_j phi(x_j W_ij), phi(u) = phi_max tanh(u /
                    phi_max), phi_max per matrix set at initialisation so that a fraction 1 - q of the products exceeds it
  --wq_bits N       N bits per non-negative branch: 2 (2^N - 1) + 1 levels on [-max|W|, max|W|] per matrix, with a
                    full-precision copy of the weights and the straight-through estimator
  --ptq 1           after training, also evaluate the network with its weights rounded to 2, 3, 4, 8, 16 bits per branch
  --dyn_noise s     weight noise: every crossbar weight times max(1 + s zeta, 0), zeta drawn anew at every use (free
                    phase, every relaxation step, readout, every evaluation). Both TanPC and ΔPC compute their errors as
                    a Jacobian-vector product with the displacement, with the weights of each step.

    python analog_paper.py --name tg_M_gauss0.5_r0 --mismatch 0.5 --form tg --seed 100 --init_seed 100
appends one JSON record to OUT/results.jsonl (and a log line to OUT/analog_paper.txt).
"""
import os, time, math, json, argparse
import jax, jax.numpy as jnp, numpy as np, optax
import common as P
import transformer as M, data as D

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--trainer", default="pc", choices=["pc", "pat", "bp"])
ap.add_argument("--form", default="tg", choices=["tg", "lv"], help="tg: TanPC, lv: ΔPC")
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--ticks", type=int, default=100, help="relaxation steps")
ap.add_argument("--beta", type=float, default=0.05)
ap.add_argument("--mismatch", type=float, default=0.0)
ap.add_argument("--branches", type=float, default=-1.0, help="common-mode conductance c; < 0: one signed device per weight")
ap.add_argument("--sat_q", type=float, default=0.0)
ap.add_argument("--wq_bits", type=int, default=0)
ap.add_argument("--ptq", type=int, default=0)
ap.add_argument("--dyn_noise", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=0, help="data, chip and relaxation noise")
ap.add_argument("--init_seed", type=int, default=0, help="weight initialisation")
ap.add_argument("--out", default=os.path.join(HERE, "results", "analog"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
LOG = open(os.path.join(a.out, "analog_paper.txt"), "a")


def say(*s):
    msg = " ".join(str(t) for t in s); print(msg, flush=True); LOG.write(msg + "\n"); LOG.flush()


params, stream, valid = P.build(n_block=6, seed=a.init_seed)
params = P.tmap(lambda t: t.astype(jnp.float32), params)
ALPHA, MU = P.ALPHA_HB, P.MU_HB
tl = jax.tree_util
XBAR = ("Wq", "Wk", "Wv", "Wo", "W1", "W2")


def on_xbar(f, other, tree, *rest):
    """f(t, *r) on the crossbar weights of tree, other(t, *r) on every other leaf."""
    return tl.tree_map_with_path(lambda path, t, *r: f(t, *r) if path[-1].key in XBAR else other(t, *r), tree, *rest)


def tsplit(key, tree):
    return tl.tree_unflatten(tl.tree_structure(tree), list(jax.random.split(key, len(tl.tree_leaves(tree)))))


# ---------------------------------------------------------------------------------------------------- saturation
PHI = {}                                                  # (block, "W1" | "W2") -> phi_max, fixed at initialisation


def sat_mm(x, W, phi):
    """sum_j phi_max tanh(x_j W_ij / phi_max): per-synapse saturating response, summed on the output line."""
    return phi * jnp.sum(jnp.tanh(x[..., :, None] * W / phi), axis=-2)


def sat_mlp(l):
    """The MLP predictions of block l with saturating synapses (passed as `mlp` to the model's functions)."""
    hid = lambda th, x: jax.nn.gelu(sat_mm(M.norm(x), th["W1"], PHI[(l, "W1")]) + th["b1"])
    out = lambda th, x, h: x + sat_mm(h, th["W2"], PHI[(l, "W2")]) + th["b2"]
    return hid, out


MLP = None
if a.sat_q > 0:
    MLP = sat_mlp
    # calibrate phi_max on one batch at initialisation: the (1 - q) quantile of |x_j W_ij| saturates
    xb0 = jnp.asarray(D.sample_batch(stream, np.random.default_rng(12345), 8, 64)[0])
    th0 = params["theta"]; prev = M.embed(th0, xb0)
    for l in range(M.N_BLOCK):
        th = th0[f"b{l}"]
        a_ = M.pred_a(th, prev)
        inp = M.norm(a_)
        u = (inp.reshape(-1, inp.shape[-1])[:256, :, None] * th["W1"]).ravel()
        PHI[(l, "W1")] = max(float(jnp.quantile(jnp.abs(u), a.sat_q)), 1e-12)
        h = M.pred_h(th, a_)                                     # unsaturated h for the calibration of W2
        u = (h.reshape(-1, h.shape[-1])[:256, :, None] * th["W2"]).ravel()
        PHI[(l, "W2")] = max(float(jnp.quantile(jnp.abs(u), a.sat_q)), 1e-12)
        prev = M.pred_f(th, a_, h)
    say(f"  phi_max (q={a.sat_q}): " + " ".join(f"{k[0]}{k[1]}={v:.2e}" for k, v in sorted(PHI.items())))

predictions = lambda theta, z, x_inj: M.predictions(theta, z, x_inj, MLP)


def free_phase(theta, x):
    x_inj = M.embed(theta, x)
    return M.forward(theta, x_inj, MLP), x_inj


# ---------------------------------------------------------------------------------------------------- the chip
def quant_branch(t, N):
    """N bits per non-negative branch: signed grid k A / (2^N - 1), |k| <= 2^N - 1, A = max|t|; straight-through."""
    if N <= 0:
        return t
    L = 2.0 ** N - 1; A = jnp.max(jnp.abs(t)) + 1e-30
    q = jnp.round(t / A * L) / L * A
    return t + jax.lax.stop_gradient(q - t)


def init_mask(theta, key):
    """The static mismatch factors of the chip: {"p": m+, "n": m-} (m- only with --branches)."""
    kp, kn = jax.random.split(key)

    def draw(t, k):
        if a.mismatch <= 0:
            return jnp.ones_like(t)
        return jnp.maximum(1 + a.mismatch * jax.random.normal(k, t.shape, t.dtype), 0.01)
    ones = lambda t, k: jnp.ones_like(t)
    return {"p": on_xbar(draw, ones, theta, tsplit(kp, theta)), "n": on_xbar(draw, ones, theta, tsplit(kn, theta))}


def phys_map(theta, mask, wq=None):
    """The weights on the chip: branches and mismatch, then the conductance grid of each branch."""
    wq = a.wq_bits if wq is None else wq

    def one(t, mp, mn):
        if a.branches >= 0:
            cm = a.branches * jnp.mean(jnp.abs(t))
            wp, wn = jax.nn.relu(t) + cm, jax.nn.relu(-t) + cm
            if wq > 0:
                wp, wn = quant_branch(wp, wq), quant_branch(wn, wq)
            return wp * mp - wn * mn
        w = t * mp
        return quant_branch(w, wq) if wq > 0 else w
    return on_xbar(one, lambda t, mp, mn: t, theta, mask["p"], mask["n"])


def dyn(theta_phys, key):
    """Weight noise: a fresh multiplicative factor on every crossbar weight at every use."""
    if a.dyn_noise <= 0:
        return theta_phys
    return on_xbar(lambda t, k: t * jnp.maximum(1 + a.dyn_noise * jax.random.normal(k, t.shape, t.dtype), 0.0),
                   lambda t, k: t, theta_phys, tsplit(key, theta_phys))


def equilibrate(theta, z_free, x_inj):
    return P.equilibrate(theta, z_free, x_inj, MLP)


# ---------------------------------------------------------------------------------------------------- TanPC
def tan_err(theta_t, z_free, x_inj, d):
    """The TanPC error at displacement d with the weights theta_t of this step: e = d - J_t d."""
    Jd = jax.jvp(lambda z: predictions(theta_t, z, x_inj), (z_free,), (d,))[1]
    return P.tmap(jnp.subtract, d, Jd)


def relax(theta, psi, z_free, x_inj, y, prec, scale, beta, key):
    """Heavy ball on the TanPC energy; under weight noise the Jacobian is that of the weights of each step.
    Returns d and the norm of the gradient per sample at the first and the last step."""
    S = P.scaling(scale)
    gC = jax.grad(lambda z: P.cost(psi, z, y))(z_free)
    B = z_free[0].shape[0]
    if a.dyn_noise <= 0:
        _, J = jax.linearize(lambda z: predictions(theta, z, x_inj), z_free)
        efn = lambda d, k: P.tmap(jnp.subtract, d, J(d))
    else:
        efn = lambda d, k: tan_err(dyn(theta, k), z_free, x_inj, d)

    def tick(c, k):
        u, u_prev = c
        gradF = jax.grad(lambda uu: P.quad(efn(S(uu), k), prec) + beta * sum(jnp.vdot(g, t) for g, t in zip(gC, S(uu))))
        g = gradF(u)
        r = jnp.sqrt(sum(jnp.sum(t.reshape(B, -1) ** 2, 1) for t in g))
        return (P.hb_update(u, u_prev, g, ALPHA, MU), u), r
    u0 = P.tmap(jnp.zeros_like, z_free)
    (u, _), r = jax.lax.scan(tick, (u0, u0), jax.random.split(key, a.ticks))
    return S(u), r[0], r[-1]


def hebb(theta_r, z, x, e, prec):
    """-(dG/dtheta)^T Pi e at the state z (embedding included), summed over the batch."""
    _, vjp = jax.vjp(lambda th: predictions(th, z, M.embed(th, x)), theta_r)
    return vjp(tuple(-P.bc(p, t) * t for p, t in zip(prec, e)))[0]


def ep_tangent(theta_phys, psi, x, y, key):
    k1, k2, k3 = jax.random.split(key, 5)[:3]           # five-way split: the random streams of the paper's runs
    th_f = dyn(theta_phys, k1)                          # the weights of the free phase
    z_free, x_inj = free_phase(th_f, x)
    prec, scale = equilibrate(theta_phys, z_free, x_inj)
    d, r0, r1 = relax(theta_phys, psi, z_free, x_inj, y, prec, scale, a.beta, k2)
    th_r = dyn(theta_phys, k3)                          # the weights of the readout
    g = P.tmap(lambda t: t / (a.beta * x.shape[0]), hebb(th_r, z_free, x, tan_err(th_r, z_free, x_inj, d), prec))
    return g, jnp.median(r1 / (r0 + 1e-30)).astype(jnp.float32)


# ---------------------------------------------------------------------------------------------------- ΔPC
def live_err(theta_t, z, d, x_inj):
    """The ΔPC error at the live state z with the weights theta_t of this step: e = d - J_t(z) d; returns e and J_t(z)."""
    _, Jz = jax.linearize(lambda zz: predictions(theta_t, zz, x_inj), z)
    return P.tmap(jnp.subtract, d, Jz(d)), Jz


def relax_live(theta, psi, z_free, x_inj, y, prec, scale, beta, key):
    S = P.scaling(scale)
    B = z_free[0].shape[0]

    def force(z, d, th_t):
        e, Jz = live_err(th_t, z, d, x_inj)
        pe = tuple(P.bc(p, t) * t for p, t in zip(prec, e))
        JTpe = jax.linear_transpose(Jz, z)(pe)[0]
        gC = jax.grad(lambda zz: P.cost(psi, zz, y))(z)
        return P.tmap(lambda a_, b_, c_: a_ - b_ + beta * c_, pe, JTpe, gC)

    def tick(c, k):
        z, u, u_prev = c
        g = S(force(z, S(u), dyn(theta, k)))
        r = jnp.sqrt(sum(jnp.sum(t.reshape(B, -1) ** 2, 1) for t in g))
        u_new = P.hb_update(u, u_prev, g, ALPHA, MU)
        return (P.live_step(S, z, u, u_new), u_new, u), r
    u0 = P.tmap(jnp.zeros_like, z_free)
    (z, u, _), r = jax.lax.scan(tick, (z_free, u0, u0), jax.random.split(key, a.ticks))
    return z, S(u), r[0], r[-1]


def ep_live(theta_phys, psi, x, y, key):
    k1, k2, k3 = jax.random.split(key, 5)[:3]
    th_f = dyn(theta_phys, k1)
    z_free, x_inj = free_phase(th_f, x)
    prec, scale = equilibrate(theta_phys, z_free, x_inj)
    z, d, r0, r1 = relax_live(theta_phys, psi, z_free, x_inj, y, prec, scale, a.beta, k2)
    th_r = dyn(theta_phys, k3)
    g = hebb(th_r, z, x, live_err(th_r, z, d, x_inj)[0], prec)
    g = P.tmap(lambda t: t / (a.beta * x.shape[0]), g)
    return g, jnp.median(r1 / (r0 + 1e-30)).astype(jnp.float32)


# ---------------------------------------------------------------------------------------------------- PAT
# Physics-aware training (Wright et al. 2022), simulated: forward pass on the chip (same weights, mismatch, grid,
# noise and saturation as the deployed network), backward pass through the ideal product y = x W at the chip's
# actual input, g_x = g W^T and g_W = x^T g. The weight gradient is applied to the stored W.
def _pat_mm_impl(phi, u, Wp, Wn):
    return sat_mm(u, Wp, phi) if phi is not None else u @ Wp


_pat_mm = jax.custom_vjp(_pat_mm_impl, nondiff_argnums=(0,))


def _pat_fwd(phi, u, Wp, Wn):
    return _pat_mm_impl(phi, u, Wp, Wn), (u, Wn)


def _pat_bwd(phi, res, g):
    u, Wn = res
    gW = jnp.einsum("...i,...j->ij", u, g)
    return g @ Wn.T, gW, jnp.zeros_like(Wn)


_pat_mm.defvjp(_pat_fwd, _pat_bwd)


def pat_forward(tp, tn, x_inj):
    """tp: the weights on the chip (crossbar leaves as deployed, with noise); tn: the ideal weights (backward only)."""
    out, prev = [], x_inj
    for l in range(M.N_BLOCK):
        thp, thn = tp[f"b{l}"], tn[f"b{l}"]
        th_att = dict(thp, **{"B" + n[1:]: jax.lax.stop_gradient(thn[n]) for n in ("Wq", "Wk", "Wv", "Wo")})
        a_ = M.pred_a(th_att, prev)
        p1 = PHI.get((l, "W1")) if a.sat_q > 0 else None
        p2 = PHI.get((l, "W2")) if a.sat_q > 0 else None
        h = jax.nn.gelu(_pat_mm(p1, M.norm(a_), thp["W1"], jax.lax.stop_gradient(thn["W1"])) + thp["b1"])
        f = a_ + _pat_mm(p2, h, thp["W2"], jax.lax.stop_gradient(thn["W2"])) + thp["b2"]
        out += [a_, h, f]; prev = f
    return tuple(out)


def pat_grad(th, psi, thp_noisy, x, y):
    tp0 = on_xbar(lambda t, p: jax.lax.stop_gradient(p), lambda t, p: t, th, thp_noisy)
    return jax.grad(lambda tp: M.ce_loss(psi, pat_forward(tp, th, M.embed(tp, x)), y))(tp0)


# ---------------------------------------------------------------------------------------------------- training
lr, warmup, clip, wd, bs, T = 2.5e-4, 200, 0.25, 0.01, 32, 64
sched = optax.warmup_cosine_decay_schedule(0.0, lr, min(warmup, a.steps // 2), a.steps)
opt = optax.chain(optax.clip_by_global_norm(clip), optax.adamw(sched, weight_decay=wd))


def deployed_loss(th, ps, mask, x, y, wq=None):
    return M.ce_loss(ps, free_phase(phys_map(th, mask, wq), x)[0], y)


true_grad = lambda th, ps, mask, x, y: jax.grad(lambda t: deployed_loss(t, ps, mask, x, y))(th)


@jax.jit
def step(params, st, mask, key, x, y):
    k_ep, k_fw = jax.random.split(key)
    th, psi = params["theta"], params["psi"]
    thp = phys_map(th, mask)
    thp_noisy = dyn(thp, k_fw)
    z, _ = free_phase(thp_noisy, x)
    if a.trainer == "pat":
        g_th, floor = pat_grad(th, psi, thp_noisy, x, y), jnp.zeros((), jnp.float32)
    elif a.trainer == "bp":
        g_th, floor = P.bp_grad(th, psi, x, y), jnp.zeros((), jnp.float32)      # the twin: ideal network
    else:
        g_th, floor = (ep_live if a.form == "lv" else ep_tangent)(thp, psi, x, y, k_ep)
    g = {"theta": g_th, "psi": jax.grad(lambda ps: M.ce_loss(ps, z, y))(psi)}
    upd, st = opt.update(g, st, params)
    params = optax.apply_updates(params, upd)
    cos = P.cosine(g_th, true_grad(th, psi, mask, x, y))
    return params, st, cos, floor


def evaluate(params, mask, key, wq=None):
    """Validation loss of the network on the chip; under weight noise every batch sees a fresh draw."""
    thp = phys_map(params["theta"], mask, wq)
    ks = jax.random.split(key, len(valid))
    return jnp.mean(jnp.stack([M.ce_loss(params["psi"], free_phase(dyn(thp, k), jnp.asarray(xx))[0], jnp.asarray(yy))
                               for (xx, yy), k in zip(valid, ks)]))


evaluate_j = jax.jit(evaluate, static_argnums=(3,))

key, k_mask = jax.random.split(jax.random.PRNGKey(a.seed), 3)[:2]   # three-way split: the streams of the paper's runs
mask = init_mask(params["theta"], k_mask)
st, rng, log = opt.init(params), np.random.default_rng(a.seed), []
cfg = {k: v for k, v in vars(a).items() if k not in ("out", "name")}
say(f"\n===== {a.name}  {time.strftime('%Y-%m-%d %H:%M:%S')}  {json.dumps(cfg)}")
t0 = time.time(); coss, floors = [], []
for s in range(1, a.steps + 1):
    xb, yb = (jnp.asarray(t) for t in D.sample_batch(stream, rng, bs, T))
    key, ks = jax.random.split(key)
    params, st, cos, floor = step(params, st, mask, ks, xb, yb)
    coss.append(float(cos)); floors.append(float(floor))
    if s % 100 == 0 or s == a.steps:
        key, ke = jax.random.split(key)
        val = float(evaluate_j(params, mask, ke, None))
        log.append(dict(step=s, val=val, ppl=math.exp(val), cos=float(np.mean(coss[-100:])), floor=float(np.median(floors[-100:]))))
        print(f"  step {s:5d}  ppl {math.exp(val):8.2f}  cos {log[-1]['cos']:.4f}  floor {log[-1]['floor']:.1e}  {time.time() - t0:.0f} s", flush=True)
res = dict(name=a.name, cfg=cfg, ppl=log[-1]["ppl"], cos_mean=float(np.mean(coss)), cos_last=float(np.mean(coss[-100:])),
           floor=float(np.median(floors[-500:])), log=log, seconds=time.time() - t0, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
if a.ptq:
    res["ptq"] = {}
    for N in (2, 3, 4, 8, 16):
        key, ke = jax.random.split(key)
        res["ptq"][N] = math.exp(float(evaluate_j(params, mask, ke, N)))
    say("  PTQ ppl " + "  ".join(f"{N}b {v:.2f}" for N, v in res["ptq"].items()))
say(f"  RESULT {a.name:28s} deployed ppl {res['ppl']:8.2f}   cos mean {res['cos_mean']:.4f} last100 {res['cos_last']:.4f}   "
    f"resid floor {res['floor']:.1e}   {res['seconds']:.0f} s")
with open(os.path.join(a.out, "results.jsonl"), "a") as f:
    f.write(json.dumps(res) + "\n")
