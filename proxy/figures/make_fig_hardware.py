"""Figures of the hardware experiments with TanPC (hardware_schedules.py), and the numbers of the hardware appendix for
TanPC and ΔPC (hardware_schedules_dpc.py). BP is red and dashed, the synchronous TanPC run with a fixed budget (tg_50 of
Figure 3b) green.

  fig_hardware_main   Figure 4a, b:  a  convergence of the update to BP against expected updates per vertex (probe,
                                        trained network);   b  activity map of the local stop at tol 1e-2
  fig_async           Figure 11:     a  as 4a;   b  validation perplexity during training;   c  1 - cos(update, BP)
  fig_local_stop      Figure 12:     a  1 - cos against the tolerance (probe);   b  steps against the tolerance (probe);
                                     c  activity map at tol 1e-3;   d  validation perplexity during training;
                                     e  1 - cos during training;   f  steps to the end during training
    python make_fig_hardware.py        -> fig_hardware/fig_{hardware_main,async,local_stop}.{pdf,png,csv}, numbers on stdout
"""
import csv, os, sys
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.ticker as mt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "figures"))
from style import BLACK, GRAY, ORANGE, BLUE, BP, TANPC, BP_DASH
import style
from runs_io import load

OUT = os.path.join(HERE, "fig_hardware")
plt = style.use(legend_fontsize=23)
rows = []
SKIP = 1                      # drop the evaluation at step 1, as in Figure 3


def line(ax, x, y, color, ls="-", marker="o", lw=None, ms=None, z=3, label=None, fig=None, series=None, qty=None):
    bp = color == BP
    ax.plot(x, y, color=color, ls=ls, lw=lw or (3.2 if bp else 5.0), marker=marker, ms=ms or (7.5 if bp else 6.5),
            mfc=color, mec=BLACK, mew=0.9, zorder=4 if bp else z, label=label)
    if fig:
        rows.extend(dict(figure=fig, series=series, quantity=qty, x=float(a), y=float(b)) for a, b in zip(x, y))


def handle(color, label, ls="-", marker="o"):
    bp = color == BP
    return Line2D([], [], color=color, ls=ls, lw=3.2 if bp else 5.0, marker=marker, ms=9, mfc=color, mec=BLACK,
                  mew=0.9, label=label)


def ppl_axis(ax, lo, hi):
    ax.set_yscale("log"); ax.set_yticks([t for t in (50, 100, 200, 500, 1000, 2000, 5000) if lo <= t <= hi])
    ax.set_yticks([], minor=True); ax.yaxis.set_major_formatter(mt.ScalarFormatter())
    ax.yaxis.set_minor_formatter(mt.NullFormatter()); ax.set_ylim(lo, hi)


def letters(axs, x=-0.24):
    for a, l in zip(axs, "abcdef"):
        a.text(x, 1.08, l, transform=a.transAxes, fontsize=26, fontweight="bold", va="bottom")


def training(ax_ppl, ax_cos, runs, fig):
    """runs: (label, run, colour); BP first."""
    allv = []
    for label, name, color in runs:
        L = load(name)["log"]
        Ls = L[SKIP:]
        v = [np.exp(l["val"]) for l in Ls]; allv += v
        line(ax_ppl, [l["step"] for l in Ls], v, color, ls=BP_DASH if color == BP else "-",
             marker="s" if color == BP else "o", fig=fig, series=label, qty="ppl")
        if color != BP:
            line(ax_cos, [l["step"] for l in L], [max(1 - l["cos"], 1e-7) for l in L], color, fig=fig, series=label,
                 qty="1-cos")
    ppl_axis(ax_ppl, 45, 1.15 * max(allv))
    axz = ax_ppl.inset_axes([0.45, 0.42, 0.52, 0.53])
    zv = []
    for label, name, color in runs:
        L = [l for l in load(name)["log"] if l["step"] >= 700]
        v = [np.exp(l["val"]) for l in L]; zv += v
        bp = color == BP
        axz.plot([l["step"] for l in L], v, color=color, ls=BP_DASH if bp else "-", lw=2.6 if bp else 3.6,
                 marker="s" if bp else "o", ms=6 if bp else 5.5, mfc=color, mec=BLACK, mew=0.8, zorder=4 if bp else 3)
    pad = 0.08 * (max(zv) - min(zv))
    axz.set_xlim(655, 1045); axz.set_ylim(min(zv) - pad, max(zv) + pad); axz.set_xticks([700, 1000])
    axz.yaxis.set_major_locator(mt.MaxNLocator(3)); axz.tick_params(labelsize=15, width=1.1, length=3.5)
    for sp in axz.spines.values():
        sp.set_visible(True); sp.set_linewidth(1.2)
    ax_ppl.indicate_inset_zoom(axz, edgecolor=BLACK, alpha=0.6, linewidth=1.1)
    ax_ppl.set(title="Perplexity", xlabel="Training step", ylabel="Validation perplexity", xticks=[0, 500, 1000])
    ax_cos.set_yscale("log")
    ax_cos.set(title="Alignment with BP", xlabel="Training step", ylabel=r"$1-\cos(g_{\mathrm{EP}},g_{\mathrm{BP}})$",
               xticks=[0, 500, 1000])


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    sub = [r for r in rows if r["figure"] == name]
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["figure", "series", "quantity", "x", "y"]); w.writeheader(); w.writerows(sub)
    print("wrote", os.path.join(OUT, name))


# ------------------------------------------------------------------ asynchronous updates
def fig_async():
    probe = load("hw_probe_async")
    SCHED = [("Synchronous", 1.0, TANPC), (r"Async, $p=0.5$", 0.5, ORANGE), (r"Async, $p=0.25$", 0.25, BLUE)]
    fig, ax = plt.subplots(1, 3, figsize=(19, 6.0))
    for label, p, color in SCHED:
        R = [r for r in probe if r["net"] == "trained" and r["p"] == p]
        x = R[0]["steps"] * p
        err = np.stack([np.maximum(1 - r["cos"], 1e-7) for r in R])
        ax[0].fill_between(x, err.min(0), err.max(0), color=color, alpha=0.17, linewidth=0)
        line(ax[0], x, np.median(err, 0), color, marker=None, fig="fig_async", series=label, qty="1-cos (probe)")
        print(f"async probe {label}: 1-cos at 50 expected updates = {np.median(err, 0)[np.argmin(abs(x - 50))]:.2e}")
    ax[0].set_yscale("log")
    ax[0].set(title="Convergence", xlabel="Expected updates per vertex", ylabel=r"$1-\cos(g_{\mathrm{EP}},g_{\mathrm{BP}})$",
              xlim=(0, 90), ylim=(1e-7, 2), xticks=[0, 25, 50, 75])
    training(ax[1], ax[2], [("BP", "bp", BP), ("Synchronous", "tg_50", TANPC), (r"Async, $p=0.5$", "hw_as_p50_T100", ORANGE),
                            (r"Async, $p=0.25$", "hw_as_p25_T200", BLUE),
                            (r"Async, $p=0.5$, half budget", "hw_as_p50_T50", GRAY)], "fig_async")
    letters(ax)
    hs = [handle(BP, "BP", BP_DASH, "s"), handle(TANPC, "Synchronous"), handle(ORANGE, r"Async, $p=0.5$"),
          handle(BLUE, r"Async, $p=0.25$"), handle(GRAY, r"Async, $p=0.5$, half budget")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=5, handlelength=2.6, columnspacing=1.8)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig_async")


# ------------------------------------------------------------------ local stop
def fig_local():
    pr = load("hw_probe_local"); R = pr["rows"]
    TOLS = sorted({r["tol"] for r in R}, reverse=True)
    xs = np.arange(len(TOLS)); xl = [f"$10^{{{int(round(np.log10(t)))}}}$" for t in TOLS]
    NET = [("Initialisation", "init", GRAY), ("Trained", "trained", TANPC)]
    fig, ax = plt.subplots(2, 3, figsize=(20, 12.5)); ax = ax.ravel()

    # a: accuracy vs tolerance
    for label, net, color in NET:
        e = np.array([[max(1 - r["cos"], 1e-8) for r in R if r["net"] == net and r["tol"] == t] for t in TOLS])
        m = np.median(e, 1)
        ax[0].errorbar(xs, m, yerr=[m - e.min(1), e.max(1) - m], color=color, marker="o", ms=9, mec=BLACK, mew=1.0,
                       lw=4.0, elinewidth=2.0, capsize=6, capthick=2.0)
        rows.extend(dict(figure="fig_local_stop", series=label, quantity="1-cos vs tol", x=t, y=float(v)) for t, v in zip(TOLS, m))
    ax[0].set_yscale("log")
    ax[0].set(title="Accuracy", xlabel="Tolerance", ylabel=r"$1-\cos(g_{\mathrm{EP}},g_{\mathrm{BP}})$",
              xticks=xs, xticklabels=xl)

    # b: steps vs tolerance (solid: steps to the end; dashed: equivalent full steps = active fraction x steps)
    for label, net, color in NET:
        for key, ls in (("t_end", "-"), ("equiv_steps", (0, (2, 1.2)))):
            v = np.array([[r[key] for r in R if r["net"] == net and r["tol"] == t] for t in TOLS])
            m = v.mean(1)
            ax[1].errorbar(xs, m, yerr=[m - v.min(1), v.max(1) - m], color=color, ls=ls, marker="o", ms=9, mec=BLACK,
                           mew=1.0, lw=4.0, elinewidth=2.0, capsize=6, capthick=2.0)
            rows.extend(dict(figure="fig_local_stop", series=f"{label} {key}", quantity="steps vs tol", x=t, y=float(a))
                        for t, a in zip(TOLS, m))
    ax[1].axhline(50, color=BLACK, lw=1.6, ls=":", zorder=1)
    ax[1].text(xs[0] - 0.1, 46, "Fixed budget", fontsize=17, ha="left", va="top")
    ax[1].set(title="Cost", xlabel="Tolerance", ylabel="Relaxation steps", xticks=xs, xticklabels=xl, ylim=(0, None))
    ax[1].legend(handles=[Line2D([], [], color=BLACK, lw=3, ls="-", label="To the end"),
                          Line2D([], [], color=BLACK, lw=3, ls=(0, (2, 1.2)), label="Vertex updates")],
                 loc="upper left", fontsize=18, handlelength=2.2)

    # c: activity map
    amap = pr["activity_map"]                                  # (steps, nodes)
    cmap = LinearSegmentedColormap.from_list("g", ["#FFFFFF", TANPC])
    im = ax[2].imshow(amap.T, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                      extent=(0.5, amap.shape[0] + 0.5, -0.5, amap.shape[1] - 0.5))
    nb = amap.shape[1] // 3
    ax[2].set_yticks([3 * b + 1 for b in range(nb)]); ax[2].set_yticklabels([f"{b + 1}" for b in range(nb)])
    for b in range(1, nb):
        ax[2].axhline(3 * b - 0.5, color=BLACK, lw=0.6, alpha=0.4)
    ax[2].set(title=r"Active vertices (tol $10^{-3}$)", xlabel="Relaxation step", ylabel="Vertex, by block (input to output)")
    cb = fig.colorbar(im, ax=ax[2], fraction=0.05, pad=0.03); cb.set_label("Fraction of samples", fontsize=20)
    cb.ax.tick_params(labelsize=17)
    for i, row in enumerate(amap):
        rows.extend(dict(figure="fig_local_stop", series=pr["nodes"][j], quantity="active fraction", x=i + 1, y=float(v))
                    for j, v in enumerate(row))

    # d, e: training;  f: steps along training
    RUNS_T = [("BP", "bp", BP), ("Fixed 50 steps", "tg_50", TANPC), (r"Local stop, $10^{-3}$", "hw_ls_1e-3", ORANGE),
              (r"Local stop, $10^{-2}$", "hw_ls_1e-2", BLUE)]
    training(ax[3], ax[4], RUNS_T, "fig_local_stop")
    for label, name, color in RUNS_T[2:]:
        T = load(name.replace("hw_", "hw_track_"))
        line(ax[5], [t["step"] for t in T], [t["t_end"] for t in T], color, fig="fig_local_stop", series=label,
             qty="steps to the end")
        line(ax[5], [t["step"] for t in T], [t["active_frac"] * t["t_end"] for t in T], color, ls=(0, (2, 1.2)),
             fig="fig_local_stop", series=label, qty="node updates")
    ax[5].axhline(50, color=BLACK, lw=1.6, ls=":", zorder=1)
    ax[5].set(title="Cost during training", xlabel="Training step", ylabel="Relaxation steps", xticks=[0, 500, 1000],
              ylim=(0, None))
    ax[5].legend(handles=[Line2D([], [], color=BLACK, lw=3, ls="-", label="To the end"),
                          Line2D([], [], color=BLACK, lw=3, ls=(0, (2, 1.2)), label="Vertex updates")],
                 loc="lower right", fontsize=18, handlelength=2.2)
    letters(ax)
    hs = [handle(GRAY, "Initialisation"), handle(TANPC, "Trained")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=2, title="Probe network (a, b)",
               handlelength=2.4)
    hs = [handle(BP, "BP", BP_DASH, "s"), handle(TANPC, "Fixed 50 steps"), handle(ORANGE, r"Local stop, $10^{-3}$"),
          handle(BLUE, r"Local stop, $10^{-2}$")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.475), ncol=4, title="Training (d, e, f)",
               handlelength=2.4, columnspacing=1.8)
    fig.tight_layout(h_pad=7.0, w_pad=2.5)
    save(fig, "fig_local_stop")


# ------------------------------------------------------------------ main-body figure
def fig_main():
    """a: as fig_async a;  b: activity map of the local stop at tol 1e-2 (fig_local_stop c is the same at 1e-3)."""
    probe = load("hw_probe_async")
    SCHED = [("Synchronous", 1.0, TANPC), (r"Async, $p=0.5$", 0.5, ORANGE), (r"Async, $p=0.25$", 0.25, BLUE)]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw=dict(width_ratios=[1, 1.15]))
    for label, p, color in SCHED:
        R = [r for r in probe if r["net"] == "trained" and r["p"] == p]
        x = R[0]["steps"] * p
        err = np.stack([np.maximum(1 - r["cos"], 1e-7) for r in R])
        ax[0].fill_between(x, err.min(0), err.max(0), color=color, alpha=0.17, linewidth=0)
        line(ax[0], x, np.median(err, 0), color, marker=None, fig="fig_hardware_main", series=label, qty="1-cos (probe)")
    ax[0].set_yscale("log")
    ax[0].set(title="Asynchronous updates", xlabel="Expected updates per vertex",
              ylabel=r"$1-\cos(g_{\mathrm{EP}},g_{\mathrm{BP}})$", xlim=(0, 90), ylim=(1e-7, 2), xticks=[0, 25, 50, 75])
    ax[0].legend(handles=[handle(c, l, marker=None) for l, _, c in SCHED], loc="lower left", fontsize=15, handlelength=1.6,
                 labelspacing=0.3, borderaxespad=0.3)
    pr = load("hw_probe_local"); amap = pr["activity_map_1e-2"]
    cmap = LinearSegmentedColormap.from_list("g", ["#FFFFFF", TANPC])
    im = ax[1].imshow(amap.T, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                      extent=(0.5, amap.shape[0] + 0.5, -0.5, amap.shape[1] - 0.5))
    nb = amap.shape[1] // 3
    ax[1].set_yticks([3 * b + 1 for b in range(nb)]); ax[1].set_yticklabels([f"{b + 1}" for b in range(nb)])
    for b in range(1, nb):
        ax[1].axhline(3 * b - 0.5, color=BLACK, lw=0.6, alpha=0.4)
    ax[1].set(title=r"Local stopping (tol $10^{-2}$)", xlabel="Relaxation step", ylabel="Block")
    cb = fig.colorbar(im, ax=ax[1], fraction=0.05, pad=0.03); cb.set_label("Active fraction of samples", fontsize=20)
    cb.ax.tick_params(labelsize=17)
    for i, row in enumerate(amap):
        rows.extend(dict(figure="fig_hardware_main", series=pr["nodes"][j], quantity="active fraction", x=i + 1, y=float(v))
                    for j, v in enumerate(row))
    letters(ax, x=-0.2)
    fig.tight_layout(w_pad=3.0, h_pad=2.0)
    save(fig, "fig_hardware_main")


# ------------------------------------------------------------------ numbers of the physical-hardware section and its appendix
def numbers():
    ppl = lambda name: float(np.exp(load(name)["log"][-1]["val"]))
    cos = lambda name: float(load(name)["log"][-1]["cos"])
    print("Final validation perplexity of the training runs (cosine with BP at the end of the half-budget run):")
    for form, sync, pre in (("TanPC", "tg_50", "hw_"), ("ΔPC", "lv_50s20", "hw_lv_")):
        print(f"  {form:5s}  synchronous {ppl(sync):.2f}   p = 0.5 {ppl(pre + 'as_p50_T100'):.2f}   "
              f"p = 0.25 {ppl(pre + 'as_p25_T200'):.2f}   half budget {ppl(pre + 'as_p50_T50'):.2f} "
              f"(cosine {cos(pre + 'as_p50_T50'):.3f})   local stop 1e-3 {ppl(pre + 'ls_1e-3'):.2f}   "
              f"1e-2 {ppl(pre + 'ls_1e-2'):.2f}")
    print("Local stop on the probes, trained network (mean over batches):")
    for form, pre in (("TanPC", "hw_"), ("ΔPC", "hw_lv_")):
        R = [r for r in load(pre + "probe_local")["rows"] if r["net"] == "trained"]
        sync = [r for r in load(pre + "probe_async") if r["net"] == "trained" and r["p"] == 1.0]
        k = list(sync[0]["steps"]).index(50)
        print(f"  {form:5s}  fixed budget of 50 steps: 1 - cos {np.median([1 - r['cos'][k] for r in sync]):.1e}")
        for tol in (1e-3, 1e-2):
            v = [r for r in R if r["tol"] == tol]
            print(f"         tol {tol:g}: {np.mean([r['t_end'] for r in v]):.1f} steps, "
                  f"{np.mean([r['equiv_steps'] for r in v]):.1f} updates per vertex, "
                  f"idle {1 - np.mean([r['active_frac'] for r in v]):.0%}, 1 - cos {np.median([1 - r['cos'] for r in v]):.1e}")
    amap = load("hw_probe_local")["activity_map_1e-2"]
    print("  TanPC  tol 0.01: updates of the vertices of the first block " + ", ".join(f"{u:.1f}" for u in amap.sum(0)[:3]))


if __name__ == "__main__":
    fig_async()
    fig_local()
    fig_main()
    numbers()
