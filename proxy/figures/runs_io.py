"""Access to the runs of the reference model for the figure scripts.

A run is read from proxy/results/_runs/<name>.pkl when it has been recomputed (runs.py, hardware_schedules*.py),
and otherwise from its JSON export in results/proxy_6block/ (the runs of the paper, with the parameters dropped)."""
import json, os, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "_runs")
EXPORT = os.path.join(HERE, "..", "..", "results", "proxy_6block")


def load(name):
    p = os.path.join(RUNS, f"{name}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    for sub in ("runs", "hardware_tanpc", "hardware_dpc"):
        p = os.path.join(EXPORT, sub, f"{name}.json")
        if os.path.exists(p):
            return _arrays(json.load(open(p)))
    raise FileNotFoundError(f"run {name}: neither {RUNS}/{name}.pkl nor results/proxy_6block/*/{name}.json")


def _numeric(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) or isinstance(x, list) and len(x) > 0 and all(map(_numeric, x))


def _arrays(x):
    """JSON lists of numbers back to the numpy arrays the pickles held."""
    if isinstance(x, dict):
        return {k: _arrays(v) for k, v in x.items()}
    if isinstance(x, list):
        return np.asarray(x) if _numeric(x) else [_arrays(v) for v in x]
    return x
