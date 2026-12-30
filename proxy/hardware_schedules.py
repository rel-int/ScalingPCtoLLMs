"""Relaxation schedules for physical hardware with TanPC (the physical-hardware section and its appendix): asynchronous
updates and local stopping, on the reference transformer in single precision, with equilibrated precisions, heavy ball
on [0.1, 8] and beta = 0.05.

  Asynchronous:  at every relaxation step each vertex of each sample updates with probability p and otherwise keeps its
                 state and its momentum (p = 1 is the synchronous relaxation).
  Local stop:    each vertex of each sample stops once its residual |dQ/du_i| falls below tol times the largest residual
                 it has reached so far (a vertex the nudge has not reached yet has residual 0 and must not stop); a
                 sample ends when all its vertices have stopped, the relaxation when all samples have ended.

Probes, on held-out batches 0-3 of 16 sequences, on the network at initialisation and after 1000 steps of
backpropagation (the run bp of runs.py), with update patterns from mask seeds 1000-1002:
  probe_async   cosine of the update with backpropagation every 5 steps for p in {1, 0.5, 0.25}, three update patterns
  probe_local   cosine, steps to the end, active fraction and end step per sample for tol in {1e-1, ..., 1e-4}; the
                activity maps (step x vertex) of batch 0 on the trained network at tol 1e-3 and 1e-2
Training runs, with the seed, initialisation and data of tg_50 (Figure 3b), which is their synchronous reference:
  as_p50_T100, as_p25_T200 (50 expected updates per vertex, as tg_50), as_p50_T50 (25), ls_1e-3, ls_1e-2 (local stop,
  at most 300 steps), and track_ls_*: steps and updates of the local stop along training, on the probe batch.

    python hardware_schedules.py           -> results/_runs/hw_*.pkl
"""
import os, time, pickle
from functools import partial
import jax, jax.numpy as jnp, numpy as np
import runs as S
P = S.P

BETA, ALPHA, MU = S.BETA, P.ALPHA_HB, P.MU_HB
CAP = 300                                   # maximum relaxation steps of the local stop
CH = 5                                      # probes: cosine every CH steps
TOLS = (1e-1, 1e-2, 1e-3, 1e-4)
SEED, SLICE = S.RUNS["tg_50"][0], S.RUNS["tg_50"][1]
f32 = lambda p: P.tmap(lambda a: jnp.asarray(a, jnp.float32), p)


def problem(theta, psi, x, y):
    """Free state, precisions, S and the gradient in u of the TanPC energy."""
    z_free, x_inj = P.free_phase(theta, x)
    prec, scale = P.equilibrate(theta, z_free, x_inj)
    return z_free, prec, P.scaling(scale), P.tangent_grad(theta, psi, z_free, x_inj, y, BETA, prec, scale)


def hb_step(u, u_prev, g, m=None):
    """Heavy ball; with a mask m, a vertex where m = 0 keeps its state and its momentum."""
    if m is None:
        return P.hb_update(u, u_prev, g, ALPHA, MU), u
    new = P.tmap(lambda a, b, c, mi: a + mi * (MU * (a - b) - ALPHA * c), u, u_prev, g, m)
    prev = P.tmap(lambda a, b, mi: mi * a + (1 - mi) * b, u, u_prev, m)
    return new, prev


def node_masks(fire, u):
    """fire (n_vertices, B) bool -> one mask per vertex, broadcastable to its state."""
    return tuple(P.bc(fire[i].astype(a.dtype), a) for i, a in enumerate(u))


def norms(g):
    return jnp.stack([jnp.sqrt(jnp.sum(a.reshape(a.shape[0], -1) ** 2, 1)) for a in g], 1)   # (B, n_vertices)


def update_key(seed, x):
    """The key of the update pattern of a training batch."""
    return jax.random.fold_in(jax.random.PRNGKey(seed), jnp.sum(x).astype(jnp.uint32))


# ---------------------------------------------------------------- asynchronous relaxation
def _async_scan(gradF, u, up, p, key, ks):
    def step(c, k):
        u, up = c
        g = gradF(u)
        if p >= 1.0:
            return hb_step(u, up, g), None
        fire = jax.random.bernoulli(jax.random.fold_in(key, k), p, (len(u), u[0].shape[0]))
        return hb_step(u, up, g, node_masks(fire, u)), None
    return jax.lax.scan(step, (u, up), ks)[0]


def grad_async(T, p, seed):
    def grad(theta, psi, x, y):
        z_free, prec, Sf, gradF = problem(theta, psi, x, y)
        u0 = P.tmap(jnp.zeros_like, z_free)
        u, _ = _async_scan(gradF, u0, u0, p, update_key(seed, x), jnp.arange(T))
        return P.tangent_readout(theta, x, z_free, Sf(u), BETA, prec)
    return grad


# ---------------------------------------------------------------- local stop
def _local_body(gradF, tol):
    def body(c):
        u, up, peak, t, work, fin, _ = c
        g = gradF(u)
        r = norms(g)
        peak = jnp.maximum(peak, r)
        act = r > tol * peak
        done = ~jnp.any(act, 1)
        act = act & ~done[:, None]
        fin = jnp.where(done & (fin < 0), t, fin)
        u, up = hb_step(u, up, g, node_masks(act.T, u))
        return u, up, peak, t + 1, work + act.astype(jnp.float32).mean(), fin, act
    return body


def _c0(z_free):
    u0 = P.tmap(jnp.zeros_like, z_free)
    B, n = u0[0].shape[0], len(u0)
    return (u0, u0, jnp.zeros((B, n), u0[0].dtype), jnp.int32(0), jnp.float32(0), -jnp.ones((B,), jnp.int32),
            jnp.ones((B, n), bool))


def relax_local(gradF, z_free, tol, cap):
    """Returns u, the steps to the end, the mean active fraction and the end step of every sample."""
    c = jax.lax.while_loop(lambda c: (c[3] < cap) & jnp.any(c[6]), _local_body(gradF, tol), _c0(z_free))
    u, _, _, t, work, fin, _ = c
    return u, t, work / jnp.maximum(t, 1), jnp.where(fin < 0, t, fin)


def grad_local(tol, cap=CAP):
    def grad(theta, psi, x, y):
        z_free, prec, Sf, gradF = problem(theta, psi, x, y)
        u, *_ = relax_local(gradF, z_free, tol, cap)
        return P.tangent_readout(theta, x, z_free, Sf(u), BETA, prec)
    return grad


# ---------------------------------------------------------------- probes
def networks(batches):
    """The network at initialisation (the seed of tg_50) and after backpropagation (bp), in fp32; the probe batches."""
    valid = S.setup()["valid"]
    nets = {"init": f32(S.to_jax(S.init_params(SEED))), "trained": f32(S.to_jax(S.get("bp")["params"]))}
    return nets, [tuple(jnp.asarray(a) for a in valid[k]) for k in batches]


@partial(jax.jit, static_argnums=(0,))
def _async_chunk(p, th, ps, x, y, gbp, key, u, up, k0):
    z_free, prec, Sf, gradF = problem(th, ps, x, y)
    u, up = _async_scan(gradF, u, up, p, key, k0 + jnp.arange(CH))
    return u, up, P.cosine(P.tangent_readout(th, x, z_free, Sf(u), BETA, prec), gbp)


def probe_async(batches=range(4), mask_seed=1000, chunk=_async_chunk, state0=lambda z: (P.tmap(jnp.zeros_like, z),) * 2,
                tag=""):
    """Cosine with backpropagation every CH steps, up to 100 expected updates per vertex. chunk(p, ..., *state, k0)
    advances the relaxation by CH steps from `state` (state0(z_free) at the start)."""
    nets, batches = networks(batches)
    PS, NSEED = (1.0, 0.5, 0.25), 3
    bp = jax.jit(P.bp_grad)
    out = []
    for name, prm in nets.items():
        th, ps = prm["theta"], prm["psi"]
        for b, (x, y) in enumerate(batches):
            gbp = bp(th, ps, x, y)
            z_free, _ = jax.jit(P.free_phase)(th, x)
            for p in PS:
                for sd in range(1 if p >= 1 else NSEED):
                    state = state0(z_free)
                    steps, coss = [], []
                    for k0 in range(0, int(round(100 / p)), CH):
                        *state, c = chunk(p, th, ps, x, y, gbp, jax.random.PRNGKey(mask_seed + sd), *state, k0)
                        steps.append(k0 + CH); coss.append(float(c))
                    out.append(dict(net=name, batch=b, p=p, seed=sd, steps=np.array(steps), cos=np.array(coss)))
                    print(f"{tag}async {name} b{b} p{p} s{sd}: cos@{steps[-1]} {coss[-1]:.6f}", flush=True)
    return out


@partial(jax.jit, static_argnums=(0,))
def _local_scan(tol, th, ps, x, y, gbp):
    z_free, prec, Sf, gradF = problem(th, ps, x, y)
    body = _local_body(gradF, tol)

    def step(c, _):
        c = body(c)
        return c, c[6]
    c, acts = jax.lax.scan(step, _c0(z_free), None, length=CAP)         # stopped samples stay stopped
    u, fin = c[0], c[5]
    fin = jnp.where(fin < 0, CAP, fin)
    return P.cosine(P.tangent_readout(th, x, z_free, Sf(u), BETA, prec), gbp), jnp.max(fin), fin, acts


def probe_local(batches=range(4), scan=_local_scan, maps={1e-3: "activity_map", 1e-2: "activity_map_1e-2"}, tag=""):
    """Every tolerance on every probe batch, and the activity maps of batch 0 on the trained network at the tolerances
    of `maps` (tolerance -> key of the result)."""
    nets, batches = networks(batches)
    bp = jax.jit(P.bp_grad)
    out, amaps = [], {}
    for name, prm in nets.items():
        th, ps = prm["theta"], prm["psi"]
        for b, (x, y) in enumerate(batches):
            gbp = bp(th, ps, x, y)
            for tol in TOLS:
                cos, t_end, fin, acts = scan(tol, th, ps, x, y, gbp)
                acts = np.asarray(acts)                                   # (CAP, B, n_vertices)
                t_end = int(t_end)
                frac = float(acts[:t_end].mean()) if t_end else 0.0
                out.append(dict(net=name, batch=b, tol=tol, cos=float(cos), t_end=t_end, active_frac=frac,
                                equiv_steps=frac * t_end, fin=np.asarray(fin)))
                if name == "trained" and b == 0 and tol in maps:
                    amaps[maps[tol]] = acts[:t_end + 5].mean(1)                 # (steps, n_vertices): fraction of samples active
                print(f"{tag}local {name} b{b} tol{tol:g}: cos {float(cos):.6f} end {t_end} active {frac:.3f}", flush=True)
    return {"rows": out, **amaps, "nodes": list(P.vertices())}


# ---------------------------------------------------------------- training
TRAIN = {"as_p50_T100": lambda: grad_async(100, 0.5, SEED), "as_p25_T200": lambda: grad_async(200, 0.25, SEED),
         "as_p50_T50": lambda: grad_async(50, 0.5, SEED), "ls_1e-3": lambda: grad_local(1e-3),
         "ls_1e-2": lambda: grad_local(1e-2)}


def train(name, grad, seed=SEED, sl=SLICE):
    """1000 training steps in fp32; the local-stop runs keep snapshots for track_local."""
    C = S.setup()
    params, log = P.train(S.init_params(seed, "fp32"), grad, C["slices"][sl], C["valid"], steps=S.STEPS,
                          seed=seed, snapshots="ls_" in name, desc=name)
    for l in log:
        if "params" in l:
            l["params"] = S._np(l["params"])
    return {"name": name, "log": log}


@partial(jax.jit, static_argnums=(0,))
def _local_stats(tol, th, ps, x, y):
    z_free, prec, Sf, gradF = problem(th, ps, x, y)
    return relax_local(gradF, z_free, tol, CAP)[1:]


def track_local(log, tol, x, y, stats=_local_stats, tag=""):
    """Steps to the end and active fraction of the local stop along a training run, on its snapshots."""
    rows = []
    for l in log:
        th, ps = (f32(S.to_jax(l["params"][k])) for k in ("theta", "psi"))
        t, frac, fin = stats(tol, th, ps, x, y)
        rows.append(dict(step=l["step"], t_end=int(t), active_frac=float(frac), fin_mean=float(np.mean(fin))))
        print(f"{tag}track step {l['step']}: end {int(t)} active {float(frac):.3f}", flush=True)
    return rows


def get(name, fn=None):
    """results/_runs/hw_<name>.pkl, computed by fn() if it does not exist yet."""
    path = os.path.join(S.RUNDIR, f"hw_{name}.pkl")
    if not os.path.exists(path):
        os.makedirs(S.RUNDIR, exist_ok=True)
        t0 = time.time()
        res = fn()
        pickle.dump(res, open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)
        print(f"DONE hw_{name} in {time.time() - t0:.0f} s", flush=True)
    return pickle.load(open(path, "rb"))


if __name__ == "__main__":
    get("probe_local", probe_local)
    get("probe_async", probe_async)
    for name, grad in TRAIN.items():
        get(name, lambda name=name, grad=grad: train(name, grad()))
    x, y = S.setup()["xy"]
    for tol in ("1e-3", "1e-2"):
        get(f"track_ls_{tol}", lambda tol=tol: track_local(get(f"ls_{tol}")["log"], float(tol), x, y))
    print("ALL_DONE", flush=True)
