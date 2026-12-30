"""The training runs of the paper on the reference transformer, and the condition numbers measured on their snapshots.

Every run has its own seed (initialisation and batch order) and reads its own slice of the TinyStories training
stream, cut into N_SLICE disjoint slices. Runs are cached in results/_runs/<name>.pkl (log, final parameters, and
snapshots of the parameters when asked) behind a lock file, so several workers can share the list:
    python runs.py worker [name ...]          # train every run (or the named ones) that is neither done nor locked
"""
import os, sys, time, json, pickle, socket, subprocess
import jax, jax.numpy as jnp, numpy as np
import common as P

HERE = os.path.dirname(os.path.abspath(__file__))
RUNDIR = os.path.join(HERE, "results", "_runs")

STEPS, BETA = 1000, 0.05
N_SLICE = 16

# name: (seed, slice, method, relaxation steps, dtype, snapshots)
RUNS = {
    "bp":       (1,  0,  "bp",  None, "fp64", False),   # Figures 3, 6, 7 and the trained network of the hardware probes
    "std_50s":  (2,  1,  "std", 50,   "fp64", True),    # Figures 3a, 3c, 3d and 6
    "std_100":  (3,  2,  "std", 100,  "fp64", False),   # Figures 6 and 7
    "std_250":  (4,  3,  "std", 250,  "fp64", False),   # Figure 6
    "std_1000": (5,  4,  "std", 1000, "fp64", False),   # Figure 6
    "eq_100":   (6,  5,  "eq",  100,  "fp64", False),   # Figure 7
    "eq_50s":   (8,  7,  "eq",  50,   "fp64", True),    # Figures 3a, 3c, 3d
    "hb_50":    (9,  8,  "hb",  50,   "fp64", False),   # Figures 3a, 3c
    "tg_50":    (19, 9,  "tg",  50,   "fp32", False),   # Figure 3b, and the synchronous TanPC run of the hardware appendix
    "std32_50": (17, 10, "std", 50,   "fp32", False),   # Figure 3b
    "hb32_50":  (18, 11, "hb",  50,   "fp32", False),   # Figure 3b
    "lv_50s20": (20, 12, "lv",  50,   "fp32", False),   # Figure 3b, and the synchronous ΔPC run of the hardware appendix
}
# condition number at 64 tokens (kappa_lanczos.py) on the snapshots of a run: name -> (run, Hessian)
LANCZOS = {"lanczos_std50": ("std_50s", "F_u"), "lanczos_eq50": ("eq_50s", "E_e")}

_cache = {}


def setup():
    """Data in double precision, the N_SLICE slices of the training stream, the probe batch valid[0]."""
    if "stream" not in _cache:
        _, stream, valid = P.build(n_block=6)
        L = len(stream) // N_SLICE
        _cache.update(stream=stream, valid=valid, slices=[stream[k * L:(k + 1) * L] for k in range(N_SLICE)],
                      slice_tokens=L, xy=tuple(jnp.asarray(a) for a in valid[0]))
    return _cache


# ------------------------------------------------------------------ the methods
def standard_ep(T):
    """Uniform precisions, gradient descent with step 1 / (1.3 lambda_max), lambda_max by power iteration."""
    def grad(theta, psi, x, y):
        z_free, x_inj = P.free_phase(theta, x)
        lmax, _ = P.extremes(theta, z_free, x_inj, iters=20)
        _, z_plus, z_minus, _ = P.nudged_states(theta, psi, x, y, BETA, T=T, alpha=1 / (1.3 * jnp.max(lmax)))
        return P.ep_readout(theta, x, z_plus, z_minus, BETA)
    return grad


def ep_equilibrated(T, mu=0.0, alpha=1 / P.LMAX):
    """Equilibrated precisions; gradient descent with step 1/8, or heavy ball."""
    def grad(theta, psi, x, y):
        _, z_plus, z_minus, prec = P.nudged_states(theta, psi, x, y, BETA, P.equilibrate, T=T, alpha=alpha, mu=mu)
        return P.ep_readout(theta, x, z_plus, z_minus, BETA, prec)
    return grad


def ep_tangent(T):
    """TanPC: equilibrated precisions, heavy ball, one-sided nudge."""
    def grad(theta, psi, x, y):
        z_free, x_inj = P.free_phase(theta, x)
        prec, scale = P.equilibrate(theta, z_free, x_inj)
        d, _ = P.relax(theta, psi, z_free, x_inj, y, BETA, T=T, alpha=P.ALPHA_HB, mu=P.MU_HB, prec=prec, scale=scale,
                       tangent=True)
        return P.tangent_readout(theta, x, z_free, d, BETA, prec)
    return grad


def ep_live(T):
    """ΔPC: equilibrated precisions, heavy ball, one-sided nudge."""
    def grad(theta, psi, x, y):
        z_free, x_inj = P.free_phase(theta, x)
        prec, scale = P.equilibrate(theta, z_free, x_inj)
        z, _, e, _ = P.relax_live(theta, psi, z_free, x_inj, y, BETA, T, P.ALPHA_HB, P.MU_HB, prec, scale)
        return P.live_readout(theta, x, z, e, BETA, prec)
    return grad


def grad_fn(method, T):
    return {"bp": lambda: P.bp_grad, "std": lambda: standard_ep(T), "eq": lambda: ep_equilibrated(T),
            "hb": lambda: ep_equilibrated(T, P.MU_HB, P.ALPHA_HB), "tg": lambda: ep_tangent(T),
            "lv": lambda: ep_live(T)}[method]()


init_params = P.init_params


# ------------------------------------------------------------------ cache and locks
def _path(name):
    return os.path.join(RUNDIR, f"{name}.pkl")


def _lock(name):
    return os.path.join(RUNDIR, f"{name}.lock")


def _try_lock(name):
    os.makedirs(RUNDIR, exist_ok=True)
    try:
        fd = os.open(_lock(name), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{socket.gethostname()} {os.getpid()} {time.ctime()}\n".encode()); os.close(fd)
    return True


def _wait(name):
    print(f"[{name}] being computed by another process ({open(_lock(name)).read().strip()}); waiting", flush=True)
    while not os.path.exists(_path(name)):
        if not os.path.exists(_lock(name)):                 # the other process gave up: take it over
            return False
        time.sleep(20)
    return True


def _np(t):
    return jax.tree_util.tree_map(np.asarray, t)


def _train(name):
    seed, k, method, T, dtype, snaps = RUNS[name]
    C = setup()
    label = f"{name}: seed {seed}, slice {k}, {method}" + (f" T={T}" if T else "") + f", {dtype}"
    params, log = P.train(init_params(seed, dtype), grad_fn(method, T), C["slices"][k], C["valid"], steps=STEPS,
                          seed=seed, snapshots=snaps, desc=label)
    for l in log:
        if "params" in l:
            l["params"] = _np(l["params"])
    return {"name": name, "seed": seed, "slice": k, "slice_tokens": int(C["slice_tokens"]), "method": method, "T": T,
            "dtype": dtype, "log": log, "params": _np(params)}


def _lanczos(name):
    """kappa_lanczos.py on the snapshots of a run (64 tokens, beta 0.05)."""
    run, quant = LANCZOS[name]
    snap = os.path.join(RUNDIR, f"{name}_snapshots.pkl")
    pickle.dump([{"step": l["step"], "params": l["params"]} for l in get(run)["log"]], open(snap, "wb"))
    out = os.path.join(RUNDIR, f"{name}.jsonl")
    if os.path.exists(out):
        os.remove(out)
    subprocess.run([sys.executable, os.path.join(HERE, "kappa_lanczos.py"), snap, "--beta", str(BETA),
                    "--quant", quant, "--out", out], check=True)
    recs = [json.loads(l) for l in open(out)]
    os.remove(snap)                                     # the snapshots stay in the run's own pickle
    return {"name": name, "run": run, "records": recs}


def get(name):
    """The cached result of run or task `name`, computing it (under a lock) if nobody has yet."""
    if name in _cache:
        return _cache[name]
    while True:
        if os.path.exists(_path(name)):
            break
        if _try_lock(name):
            try:
                res = _lanczos(name) if name in LANCZOS else _train(name)
                tmp = _path(name) + ".tmp"
                pickle.dump(res, open(tmp, "wb")); os.replace(tmp, _path(name))
            finally:
                os.remove(_lock(name))
            break
        if _wait(name):
            break
    _cache[name] = res = pickle.load(open(_path(name), "rb"))
    return res


def to_jax(p):
    return jax.tree_util.tree_map(jnp.asarray, p)


def log(name):
    return get(name)["log"]


if __name__ == "__main__" and sys.argv[1:2] == ["worker"]:
    for name in sys.argv[2:] or list(RUNS) + list(LANCZOS):
        if os.path.exists(_path(name)) or os.path.exists(_lock(name)):
            continue
        if name in LANCZOS and not os.path.exists(_path(LANCZOS[name][0])):
            continue                                        # its snapshots are not trained yet: leave it
        t0 = time.time(); get(name)
        print(f"WORKER done {name} in {time.time() - t0:.0f} s", flush=True)
    print("WORKER_DONE", flush=True)
