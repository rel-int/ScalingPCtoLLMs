"""Simulation behind the method animation: PC-EP on a small 6-block transformer, as the reference model of the paper.

Every block has three vertices (Appendix C): the stream after attention a_l, the MLP hidden layer h_l and the stream
after the MLP f_l, with predictions

    a_l = f_{l-1} + attn(LN(f_{l-1}))        h_l = gelu(LN(a_l) W1)        f_l = a_l + h_l W2

so L = 3 B vertices, f_0 = the (clamped) embedded input, and the cost C is the cross-entropy of a linear head on
LN(f_B). The weight update is compared with the backpropagation gradient of the block weights.

Methods (curve keys), all with T relaxation steps from the free state x*:
    std    uniform precisions, gradient descent with step 1/(1.3 lambda_max), +/- beta nudges, fp64
    eq     equilibrated precisions (10), gradient descent with step 1/8, +/- beta, fp64
    hb     equilibrated precisions, heavy ball (13) on the band BAND, +/- beta, fp64
    fp32   as hb, in fp32, storing the activity x = x* + dx
    tan    TanPC (Fix 3), fp32: dx stored on its own, eps_i = dx_i - sum_j J_ij(x*_j) dx_j, one-sided nudge
    dpc    Delta-PC (Fix 4), fp32: x and dx both stored, eps_i = dx_i - sum_j J_ij(x_j) dx_j, one-sided nudge

For each method and step: 1 - cos(update, -grad L), and per vertex the cosine between its precision-weighted error and
its backprop error -beta delta_i (Observation 2), which colours the vertices of the animation.

    python pc_transformer_sim.py        # prints kappa, the scales and the curves
Needs jax (CPU is enough).
"""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

CFG = dict(
    B=6,            # blocks
    N=4,            # tokens
    d=8,            # width of the stream
    m=16,           # width of the MLP
    V=16,           # vocabulary of the head
    s_mlp=4.0,      # spectral norm of W1 and W2: sets the gains of the blocks
    s_att=1.5,      # scale of the attention weights
    beta=0.05,      # nudge, as in the paper
    T=50,           # relaxation steps, as in Figure 3
    BAND=(0.1, 8.0),  # heavy-ball band, as in the paper (checked against the spectrum below)
    seed=0,
)


# ------------------------------------------------------------------------------------------------ model
def ln(x, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps)


def gelu(z):
    return 0.5 * z * (1 + jnp.tanh(0.7978845608 * (z + 0.044715 * z ** 3)))


def attn(p, x):
    N, d = x.shape
    q, k, v = x @ p["Wq"], x @ p["Wk"], x @ p["Wv"]
    s = q @ k.T / jnp.sqrt(d)
    s = jnp.where(jnp.tril(jnp.ones((N, N), bool)), s, -1e9)
    return jax.nn.softmax(s, axis=-1) @ v @ p["Wo"]


def pred_a(p, f):          # f_{l-1} -> a_l
    return f + attn(p, ln(f))


def pred_h(p, a):          # a_l -> h_l
    return gelu(ln(a) @ p["W1"])


def pred_f(p, a, h):       # (a_l, h_l) -> f_l
    return a + h @ p["W2"]


def cost(head, fB, y):
    logits = ln(fB) @ head
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits, -1), y[:, None], 1))


def init(cfg):
    rng = np.random.default_rng(cfg["seed"])
    d, m, N, V = cfg["d"], cfg["m"], cfg["N"], cfg["V"]

    def spec(shape, s):
        W = rng.standard_normal(shape)
        return W / np.linalg.norm(W, 2) * s

    blocks = []
    for _ in range(cfg["B"]):
        blocks.append(dict(Wq=spec((d, d), cfg["s_att"]), Wk=spec((d, d), cfg["s_att"]), Wv=spec((d, d), cfg["s_att"]),
                           Wo=spec((d, d), cfg["s_att"]), W1=spec((d, m), cfg["s_mlp"]), W2=spec((m, d), cfg["s_mlp"])))
    head = rng.standard_normal((d, V)) / np.sqrt(d) * 2
    u = rng.standard_normal((N, d))
    y = rng.integers(0, V, N)
    return blocks, head, u, y


# ------------------------------------------------------------------------------------- graph of vertices
# vertex k = 3 l + r, r = 0 (a), 1 (h), 2 (f); f of block -1 is the input u
def predictions(blocks, xs, u):
    """x_hat for every vertex, given the values xs of all vertices (list of 3B arrays)."""
    out = []
    for l, p in enumerate(blocks):
        f_prev = u if l == 0 else xs[3 * l - 1]
        a, h = xs[3 * l], xs[3 * l + 1]
        out += [pred_a(p, f_prev), pred_h(p, a), pred_f(p, a, h)]
    return out


def forward(blocks, u):
    xs = []
    for l, p in enumerate(blocks):
        f_prev = u if l == 0 else xs[-1]
        a = pred_a(p, f_prev)
        h = pred_h(p, a)
        xs += [a, h, pred_f(p, a, h)]
    return xs


def run(cfg=CFG):
    blocks, head, u, y = init(cfg)
    B, beta, T = cfg["B"], cfg["beta"], cfg["T"]
    L = 3 * B
    xstar = forward(blocks, u)
    shapes = [x.shape for x in xstar]
    sizes = [int(np.prod(s)) for s in shapes]

    # ---- backprop: gradient of the block weights and errors delta_i = dC/dx_i (perturbation added at vertex i)
    def loss_w(bl):
        return cost(head, forward(bl, u)[-1], y)
    g_bp = jax.grad(loss_w)(blocks)
    g_bp_flat = np.concatenate([np.ravel(g_bp[l][k]) for l in range(B) for k in sorted(g_bp[l])])

    def loss_pert(ps):
        xs = []
        for l, p in enumerate(blocks):
            f_prev = u if l == 0 else xs[-1]
            a = pred_a(p, f_prev) + ps[3 * l]
            h = pred_h(p, a) + ps[3 * l + 1]
            xs += [a, h, pred_f(p, a, h) + ps[3 * l + 2]]
        return cost(head, xs[-1], y)
    delta = jax.grad(loss_pert)([jnp.zeros(s) for s in shapes])

    # ---- edge Jacobians at x* (dense, small), gains and scales (10)
    def jac(fn, x):
        return np.asarray(jax.jacfwd(lambda z: fn(z.reshape(x.shape)).ravel())(x.ravel()))
    Jd = {}   # (i, j) -> dense Jacobian of x_hat_i w.r.t. x_j, j = -1 is the input
    for l, p in enumerate(blocks):
        ia, ih, iff = 3 * l, 3 * l + 1, 3 * l + 2
        f_prev = u if l == 0 else xstar[ia - 1]
        Jd[(ia, ia - 1)] = jac(lambda z: pred_a(p, z), f_prev)
        Jd[(ih, ia)] = jac(lambda z: pred_h(p, z), xstar[ia])
        Jd[(iff, ia)] = np.eye(sizes[iff])
        Jd[(iff, ih)] = jac(lambda z: pred_f(p, xstar[ia], z), xstar[ih])
    gain = {e: np.linalg.norm(J, 2) for e, J in Jd.items()}
    sig = np.zeros(L)
    for i in range(L):
        sig[i] = sum(gain[(ii, j)] * (1.0 if j < 0 else sig[j]) for (ii, j) in gain if ii == i)
    sig = sig / sig[-1]

    # ---- Hessian H = D^T Pi D (uniform and rescaled) for the condition numbers
    off = np.concatenate([[0], np.cumsum(sizes)])
    n = off[-1]
    D = np.eye(n)
    for (i, j), J in Jd.items():
        if j >= 0:
            D[off[i]:off[i + 1], off[j]:off[j + 1]] -= J
    ev_u = np.linalg.eigvalsh(D.T @ D)
    S = np.concatenate([np.full(sizes[i], sig[i]) for i in range(L)])
    Dt = D * S[None, :] / S[:, None]
    ev_e = np.linalg.eigvalsh(Dt.T @ Dt)
    kappa = dict(uniform=ev_u[-1] / ev_u[0], eq=ev_e[-1] / ev_e[0])
    spec = dict(uniform=(ev_u[0], ev_u[-1]), eq=(ev_e[0], ev_e[-1]))

    # ---- one relaxation
    pnames = [k for k in sorted(blocks[0])]

    @jax.jit
    def _readout(pe, xs_at):
        def S_(bl):
            xh = predictions(bl, xs_at, u)
            return sum(jnp.vdot(pe[i], xh[i]) for i in range(L))
        return jax.grad(S_)(blocks)

    def readout(pe, xs_at):
        """(dx_hat/dtheta)^T Pi eps, with the predictions evaluated at the parents' values xs_at."""
        g = _readout(pe, xs_at)
        return np.concatenate([np.ravel(g[l][k]) for l in range(B) for k in pnames])

    def cosv(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))

    def relax(kind, dtype, prec, solver, bsign):
        dt = jnp.float32 if dtype == "float32" else jnp.float64
        b = bsign * beta
        bl = jax.tree_util.tree_map(lambda w: jnp.asarray(w, dt), blocks)
        hd, uu = jnp.asarray(head, dt), jnp.asarray(u, dt)
        xs0 = [jnp.asarray(x, dt) for x in forward(bl, uu)] if dtype == "float32" else list(xstar)
        if prec == "uniform":
            s2 = [1.0] * L; Pi = [1.0] * L
            alpha, mu = float(1 / (1.3 * spec["uniform"][1])), 0.0
        else:
            s2 = [float(s) ** 2 for s in sig]; Pi = [float(s) ** -2 for s in sig]
            if solver == "gd":
                alpha, mu = 1 / 8, 0.0
            else:
                lo, hi = cfg["BAND"]
                alpha = float(4 / (np.sqrt(hi) + np.sqrt(lo)) ** 2)
                k = hi / lo
                mu = float(((np.sqrt(k) - 1) / (np.sqrt(k) + 1)) ** 2)
        X = list(xs0)
        DX = [jnp.zeros_like(x) for x in xs0]
        Vel = [jnp.zeros_like(x) for x in xs0]

        if kind == "act":
            def energy(X_):
                xh = predictions(bl, X_, uu)
                return sum(0.5 * Pi[i] * jnp.sum((X_[i] - xh[i]) ** 2) for i in range(L)) + b * cost(hd, X_[-1], y)
            def errors(X_, DX_):
                xh = predictions(bl, X_, uu)
                return [X_[i] - xh[i] for i in range(L)]
            gfun = jax.jit(jax.grad(energy))
            efun = jax.jit(errors)
        else:
            def lin_err(Xat, DX_):
                """eps = dx_i - sum_j J_ij(x_j at Xat) dx_j, by one Jacobian-vector product."""
                _, jv = jax.jvp(lambda Z: predictions(bl, Z, uu), (Xat,), (DX_,))
                return [DX_[i] - jv[i] for i in range(L)]
            def quad(DX_, Xat):
                e = lin_err(Xat, DX_)
                gC = jax.grad(lambda z: cost(hd, z, y))(Xat[-1])
                return sum(0.5 * Pi[i] * jnp.sum(e[i] ** 2) for i in range(L)) + b * jnp.vdot(gC, DX_[-1])
            gfun = jax.jit(jax.grad(quad))
            efun = jax.jit(lin_err)

        curve_pe, at = [], []
        for t in range(T + 1):
            if kind == "act":
                e = efun(X, DX); Xat = X
            elif kind == "tan":
                e = efun(xs0, DX); Xat = xs0
            else:
                e = efun(X, DX); Xat = X
            pe = [np.asarray(Pi[i] * e[i], np.float64) for i in range(L)]
            curve_pe.append(pe); at.append([np.asarray(x, np.float64) for x in Xat])
            if t == T:
                break
            g = gfun(X) if kind == "act" else gfun(DX, Xat)
            for i in range(L):
                Vel[i] = mu * Vel[i] - (alpha * s2[i]) * g[i]
                if kind == "act":
                    X[i] = X[i] + Vel[i]
                elif kind == "tan":
                    DX[i] = DX[i] + Vel[i]
                else:
                    X[i] = X[i] + Vel[i]; DX[i] = DX[i] + Vel[i]
        return curve_pe, at

    def method(kind, dtype, prec, solver, centred):
        runs = [relax(kind, dtype, prec, solver, +1)]
        if centred:
            runs.append(relax(kind, dtype, prec, solver, -1))
        cs, al = [], []
        for t in range(T + 1):
            if centred:
                pe = [(runs[0][0][t][i] - runs[1][0][t][i]) / 2 for i in range(L)]
                G = (readout(runs[0][0][t], runs[0][1][t]) - readout(runs[1][0][t], runs[1][1][t])) / (2 * beta)
            else:
                pe = runs[0][0][t]
                G = readout(pe, runs[0][1][t]) / beta
            cs.append(1 - cosv(G, -g_bp_flat) if np.linalg.norm(G) > 0 else 1.0)
            al.append([cosv(pe[i].ravel(), -beta * np.asarray(delta[i]).ravel()) for i in range(L)])
        return np.array(cs), np.array(al)

    res = {
        "std": method("act", "float64", "uniform", "gd", True),
        "eq": method("act", "float64", "eq", "gd", True),
        "hb": method("act", "float64", "eq", "hb", True),
        "fp32": method("act", "float32", "eq", "hb", True),
        "tan": method("tan", "float32", "eq", "hb", False),
        "dpc": method("dpc", "float32", "eq", "hb", False),
    }
    return dict(res=res, sigma=sig, kappa=kappa, spectrum=spec, cfg=cfg)


if __name__ == "__main__":
    out = run()
    print("kappa", {k: f"{v:.3g}" for k, v in out["kappa"].items()}, "spectrum", out["spectrum"])
    print("sigma", " ".join(f"{s:.0e}" for s in out["sigma"]))
    for k, (c, al) in out["res"].items():
        print(f"{k:5s}", " ".join(f"{c[t]:.1e}" for t in (0, 5, 10, 20, 30, 40, 50)),
              " min vertex cos at end:", np.round(al[-1].min(), 3))
