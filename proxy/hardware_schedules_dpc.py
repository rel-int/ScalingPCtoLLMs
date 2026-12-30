"""The experiments of hardware_schedules.py (asynchronous updates, local stopping) with ΔPC instead of TanPC; the ΔPC
numbers of the hardware appendix.

ΔPC (common.live_problem): each vertex holds its live state z, which starts at the free state, and its scaled
displacement u. A vertex that does not fire (asynchronous) or has stopped (local stop) keeps u, its momentum and
therefore z. The probes use the same two networks as TanPC, on held-out batches 4-7 and with mask seeds 2000-2002.
The training runs share the seed, initialisation and data of lv_50s20 (Figure 3b), their synchronous reference.

    python hardware_schedules_dpc.py [probes|async|local|all]   -> results/_runs/hw_lv_*.pkl
The three parts can run in separate processes; a result whose pickle exists is not recomputed.
"""
import sys
from functools import partial
import jax, jax.numpy as jnp
import runs as S
import hardware_schedules as H
P = S.P

BETA, CAP, CH = S.BETA, H.CAP, H.CH
SEED, SLICE = S.RUNS["lv_50s20"][0], S.RUNS["lv_50s20"][1]
BATCHES, MASK0 = range(4, 8), 2000


def problem(theta, psi, x, y):
    """Free state, S, the gradient in u at (z, u), and the update read out at (z, u)."""
    z_free, x_inj = P.free_phase(theta, x)
    prec, scale = P.equilibrate(theta, z_free, x_inj)
    Sf = P.scaling(scale)
    live_error, grad_u = P.live_problem(theta, psi, x_inj, y, BETA, prec, scale)

    def readout(z, u):
        return P.live_readout(theta, x, z, live_error(z, Sf(u))[0], BETA, prec)
    return z_free, Sf, grad_u, readout


def live_step(Sf, z, u, up, g, m=None):
    u_new, up_new = H.hb_step(u, up, g, m)
    return P.live_step(Sf, z, u, u_new), u_new, up_new


# ---------------------------------------------------------------- asynchronous relaxation
def _async_scan(Sf, grad_u, z, u, up, p, key, ks):
    def step(c, k):
        z, u, up = c
        g = grad_u(z, u)
        if p >= 1.0:
            return live_step(Sf, z, u, up, g), None
        fire = jax.random.bernoulli(jax.random.fold_in(key, k), p, (len(u), u[0].shape[0]))
        return live_step(Sf, z, u, up, g, H.node_masks(fire, u)), None
    return jax.lax.scan(step, (z, u, up), ks)[0]


def grad_async(T, p, seed):
    def grad(theta, psi, x, y):
        z_free, Sf, grad_u, readout = problem(theta, psi, x, y)
        u0 = P.tmap(jnp.zeros_like, z_free)
        z, u, _ = _async_scan(Sf, grad_u, z_free, u0, u0, p, H.update_key(seed, x), jnp.arange(T))
        return readout(z, u)
    return grad


# ---------------------------------------------------------------- local stop
def _local_body(Sf, grad_u, tol):
    def body(c):
        z, u, up, peak, t, work, fin, _ = c
        g = grad_u(z, u)
        r = H.norms(g)
        peak = jnp.maximum(peak, r)
        act = r > tol * peak
        done = ~jnp.any(act, 1)
        act = act & ~done[:, None]
        fin = jnp.where(done & (fin < 0), t, fin)
        z, u, up = live_step(Sf, z, u, up, g, H.node_masks(act.T, u))
        return z, u, up, peak, t + 1, work + act.astype(jnp.float32).mean(), fin, act
    return body


def _c0(z_free):
    return (z_free,) + H._c0(z_free)


def relax_local(Sf, grad_u, z_free, tol, cap):
    c = jax.lax.while_loop(lambda c: (c[4] < cap) & jnp.any(c[7]), _local_body(Sf, grad_u, tol), _c0(z_free))
    z, u, _, _, t, work, fin, _ = c
    return z, u, t, work / jnp.maximum(t, 1), jnp.where(fin < 0, t, fin)


def grad_local(tol, cap=CAP):
    def grad(theta, psi, x, y):
        z_free, Sf, grad_u, readout = problem(theta, psi, x, y)
        z, u, *_ = relax_local(Sf, grad_u, z_free, tol, cap)
        return readout(z, u)
    return grad


# ---------------------------------------------------------------- probes
@partial(jax.jit, static_argnums=(0,))
def _async_chunk(p, th, ps, x, y, gbp, key, z, u, up, k0):
    _, Sf, grad_u, readout = problem(th, ps, x, y)
    z, u, up = _async_scan(Sf, grad_u, z, u, up, p, key, k0 + jnp.arange(CH))
    return z, u, up, P.cosine(readout(z, u), gbp)


@partial(jax.jit, static_argnums=(0,))
def _local_scan(tol, th, ps, x, y, gbp):
    z_free, Sf, grad_u, readout = problem(th, ps, x, y)
    body = _local_body(Sf, grad_u, tol)

    def step(c, _):
        c = body(c)
        return c, c[7]
    c, acts = jax.lax.scan(step, _c0(z_free), None, length=CAP)         # stopped samples stay stopped
    z, u, fin = c[0], c[1], c[6]
    fin = jnp.where(fin < 0, CAP, fin)
    return P.cosine(readout(z, u), gbp), jnp.max(fin), fin, acts


@partial(jax.jit, static_argnums=(0,))
def _local_stats(tol, th, ps, x, y):
    z_free, Sf, grad_u, _ = problem(th, ps, x, y)
    return relax_local(Sf, grad_u, z_free, tol, CAP)[2:]


def probe_async():
    return H.probe_async(BATCHES, MASK0, _async_chunk, lambda z: (z,) + (P.tmap(jnp.zeros_like, z),) * 2, tag="lv ")


def probe_local():
    return H.probe_local(BATCHES, _local_scan, {1e-3: "activity_map"}, tag="lv ")


# ---------------------------------------------------------------- training
TRAIN = {"lv_as_p50_T100": lambda: grad_async(100, 0.5, SEED), "lv_as_p25_T200": lambda: grad_async(200, 0.25, SEED),
         "lv_as_p50_T50": lambda: grad_async(50, 0.5, SEED), "lv_ls_1e-3": lambda: grad_local(1e-3),
         "lv_ls_1e-2": lambda: grad_local(1e-2)}


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("probes", "all"):
        H.get("lv_probe_local", probe_local)
        H.get("lv_probe_async", probe_async)
    if what in ("async", "all"):
        for name in ("lv_as_p50_T100", "lv_as_p25_T200", "lv_as_p50_T50"):
            H.get(name, lambda name=name: H.train(name, TRAIN[name](), SEED, SLICE))
    if what in ("local", "all"):
        for name in ("lv_ls_1e-3", "lv_ls_1e-2"):
            H.get(name, lambda name=name: H.train(name, TRAIN[name](), SEED, SLICE))
        x, y = (jnp.asarray(a) for a in S.setup()["valid"][BATCHES[0]])
        for tol in ("1e-3", "1e-2"):
            H.get(f"lv_track_ls_{tol}", lambda tol=tol: H.track_local(H.get(f"lv_ls_{tol}")["log"], float(tol), x, y,
                                                                       _local_stats, tag="lv "))
    print("ALL_DONE", flush=True)
