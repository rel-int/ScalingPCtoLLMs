#!/usr/bin/env python3
"""Collect the timings of run_bench.sh (out/raw/*.json) into out/results_6gpu.json and print them.
Without out/raw, reads the measurements of the paper in results/qwen3_0p6b/cost/raw."""
import glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
RAW = os.path.join(OUT, "raw")
if not os.path.isdir(RAW):
    RAW = os.path.join(HERE, "..", "..", "results", "qwen3_0p6b", "cost", "raw")

data = {}
for p in sorted(glob.glob(os.path.join(RAW, "*.json"))):
    d = json.load(open(p))
    data[(d["method"], d["ckpt"])] = d

ckpts = ["init", "0p5B", "1p0B"]
methods = ["bp", "tanpc", "dpc"]
labels = {"bp": "BP", "tanpc": "TanPC", "dpc": "ΔPC"}

print(f"{'ckpt':5s} {'method':6s} {'s/step':>8s} {'std':>6s} {'median':>8s} {'tok/s':>8s} {'vs BP':>6s} "
      f"{'steps (mean, min-max)':>22s} {'peak GiB':>8s}")
summary = {"cells": {}, "ratios": {}}
for ck in ckpts:
    bp_ms = data[("bp", ck)]["mean_ms"] if ("bp", ck) in data else None
    for m in methods:
        if (m, ck) not in data:
            continue
        d = data[(m, ck)]
        summary["cells"][f"{m}_{ck}"] = d
        ratio = f"{d['mean_ms'] / bp_ms:.2f}" if bp_ms else "-"
        steps = "-" if m == "bp" else f"{d['ticks_mean']:.1f} ({d['ticks_min']:.0f}-{d['ticks_max']:.0f})"
        hbm = f"{d['peak_hbm_gb_max']:.2f}" if d.get("peak_hbm_gb_max") is not None else "-"
        print(f"{ck:5s} {labels[m]:6s} {d['mean_ms'] / 1e3:8.2f} {d['std_ms'] / 1e3:6.2f} {d['median_ms'] / 1e3:8.2f} "
              f"{d['tok_per_s_mean']:8.0f} {ratio:>6s} {steps:>22s} {hbm:>8s}")
    if all((m, ck) in data for m in methods):
        summary["ratios"][ck] = {
            "tanpc_over_bp": data[("tanpc", ck)]["mean_ms"] / data[("bp", ck)]["mean_ms"],
            "dpc_over_bp": data[("dpc", ck)]["mean_ms"] / data[("bp", ck)]["mean_ms"],
            "dpc_over_tanpc": data[("dpc", ck)]["mean_ms"] / data[("tanpc", ck)]["mean_ms"],
        }

print("\nwall-clock ratios")
for ck, r in summary["ratios"].items():
    print(f"{ck:5s} TanPC/BP {r['tanpc_over_bp']:.2f}  ΔPC/BP {r['dpc_over_bp']:.2f}  ΔPC/TanPC {r['dpc_over_tanpc']:.2f}")

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "results_6gpu.json"), "w") as f:
    json.dump(summary, f, indent=2)
