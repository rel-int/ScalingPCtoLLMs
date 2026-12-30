"""Figures 6 and 7 of the paper (more relaxation steps with uniform and equilibrated precisions), fp64:
  fig_uniform_steps       Figure 6: PC-EP with uniform precisions at 50, 100, 250 and 1000 relaxation steps, and BP
                                    (bp, std_50s, std_100, std_250, std_1000)
  fig_equilibrated_100    Figure 7: uniform against equilibrated precisions at 100 steps of gradient descent, and BP
                                    (bp, std_100, eq_100)
Left: validation perplexity; right: cosine of the update with the backpropagation gradient. The runs come from
proxy/results/_runs/ when they have all been recomputed (runs.py), and otherwise the plotted points of the paper are
read from results/proxy_6block/.
    python make_fig_steps.py      -> fig_steps/fig_{uniform_steps,equilibrated_100}.{pdf,png,csv}"""
import csv, os, sys
import numpy as np
import matplotlib.ticker as mt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "figures"))
import style
from runs_io import load

OUT = os.path.join(HERE, "fig_steps")
EXPORT = os.path.join(HERE, "..", "..", "results", "proxy_6block")
RED, GREEN, ORANGE, BLUE, GRAY = "#D95F59", "#4E9F75", "#E8A15B", "#4C86A8", style.GRAY
SCALE = 1.2
plt = style.use(**{
    "font.size": 18 * SCALE, "axes.labelsize": 23 * SCALE, "axes.titlesize": 22 * SCALE, "xtick.labelsize": 18 * SCALE,
    "ytick.labelsize": 18 * SCALE, "legend.fontsize": 17 * SCALE, "legend.title_fontsize": 17 * SCALE,
    "axes.linewidth": 2.6, "xtick.major.width": 2.3, "ytick.major.width": 2.3, "xtick.major.size": 8,
    "ytick.major.size": 8, "xtick.direction": "out", "ytick.direction": "out", "lines.linewidth": 3.2,
    "axes.grid": False, "patch.edgecolor": style.BLACK, "patch.linewidth": 2.0, "hatch.linewidth": 1.4,
    "figure.dpi": 150, "savefig.pad_inches": 0.05, "ps.fonttype": 42})

# figure: (series: (label, run, colour, line style, series name in the exported points), panel titles)
FIGS = {
    "fig_uniform_steps": ([("BP", "bp", RED, "--", "backprop"),
                           ("PC-EP, 50 steps", "std_50s", GRAY, "-", "PC-EP uniform precisions, 50 relaxation steps"),
                           ("PC-EP, 100 steps", "std_100", ORANGE, "-", "PC-EP uniform precisions, 100 relaxation steps"),
                           ("PC-EP, 250 steps", "std_250", BLUE, "-", "PC-EP uniform precisions, 250 relaxation steps"),
                           ("PC-EP, 1000 steps", "std_1000", GREEN, "-", "PC-EP uniform precisions, 1000 relaxation steps")],
                          False),
    "fig_equilibrated_100": ([("BP", "bp", RED, "--", "backprop"),
                              ("PC-EP", "std_100", GRAY, "-", "PC-EP uniform precisions"),
                              ("+ eq. precisions", "eq_100", ORANGE, "-", "PC-EP eq. precisions")], True),
}
EXPORTED = {"fig_uniform_steps": "s2_standard_ep_training", "fig_equilibrated_100": "s4_training_equilibrated"}


def points(name, series):
    """{label: (steps, perplexity, cosine)}, from the runs or from the exported points of the paper."""
    try:
        logs = {label: load(run)["log"] for label, run, *_ in series}
        return {k: (np.array([l["step"] for l in L]), np.exp([l["val"] for l in L]), np.array([l["cos"] for l in L]))
                for k, L in logs.items()}
    except FileNotFoundError:
        e = EXPORTED[name]
        rows = list(csv.DictReader(open(os.path.join(EXPORT, e, f"{e}.csv"), newline="")))
        out = {}
        for label, _, _, _, exported in series:
            v = [r for r in rows if r["series"] == exported]
            out[label] = tuple(np.array([float(r[k]) for r in v]) for k in ("step", "ppl", "cos"))
        return out


def log_ticks(axis):
    """Plain numbers on a log axis, no minor labels; 1-2-5 ticks when fewer than three decades are visible."""
    axis.set_minor_formatter(mt.NullFormatter())
    lo, hi = sorted(axis.get_view_interval())
    if lo > 0 and sum(lo <= t <= hi for t in axis.get_majorticklocs()) < 3:
        k = np.arange(np.floor(np.log10(lo)), np.ceil(np.log10(hi)) + 1)
        axis.set_major_locator(mt.FixedLocator([m * 10.0 ** e for e in k for m in (1, 2, 5) if lo <= m * 10.0 ** e <= hi]))

    def fmt(v, _):
        e = int(np.floor(np.log10(v) + 1e-9)); m = v / 10.0 ** e
        if abs(e) < 4:
            return f"{v:g}"
        return rf"$10^{{{e}}}$" if abs(m - 1) < 1e-6 else rf"${m:g}\times10^{{{e}}}$"
    axis.set_major_formatter(mt.FuncFormatter(fmt))


def figure(name, series, titles):
    data = points(name, series)
    fig, ax = plt.subplots(1, 2, figsize=(20.0, 6.6))
    cos_lo, cos_hi, rows = 1.0, -1.0, []
    for label, _, c, ls, _ in series:
        s, ppl, cos = data[label]
        bp = c == RED
        ax[0].plot(s, ppl, color=c, ls=ls, lw=3.2, label=label, zorder=4 if bp else 3)
        if not bp:                                       # the cosine of BP with itself is 1
            ax[1].plot(s, cos, color=c, ls=ls, lw=3.2, label=label, zorder=3)
            cos_lo, cos_hi = min(cos_lo, cos.min()), max(cos_hi, cos.max())
        rows += [dict(series=label, step=int(a), ppl=float(b), cos=float(d)) for a, b, d in zip(s, ppl, cos)]
    top = max(data[label][1][-1] for label, *_ in series)
    hi = np.exp(5.0) if top <= np.exp(5.0) else top * 1.3
    ax[0].set(xlabel="Training step", ylabel="Validation perplexity", yscale="log", ylim=(np.exp(3.5), hi))
    ax[0].set_yticks([40, 50, 60, 80, 100, 140] if hi <= np.exp(5.0) else
                     [t for t in (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000) if t <= hi])
    ax[0].set_yticks([], minor=True)
    ax[0].yaxis.set_major_formatter(mt.ScalarFormatter()); ax[0].yaxis.set_minor_formatter(mt.NullFormatter())
    ax[1].set(xlabel="Training step", ylabel=r"$\cos(G_{\mathrm{EP}},\, \nabla_\theta \mathcal{L})$",
              ylim=(cos_lo - (0.25 if cos_hi - cos_lo < 0.05 and cos_hi > 0.9 else 0.02), min(1.01, cos_hi + 0.03)))
    if titles:
        ax[0].set_title("Language-modelling loss"); ax[1].set_title("Alignment with BP")
    ax[0].legend(fontsize=(14 if len(series) <= 3 else 12.5) * SCALE, handlelength=3.0,
                 loc="lower left" if hi <= np.exp(5.0) else "best")
    for a in ax:
        for axis in (a.xaxis, a.yaxis):
            if axis.get_scale() == "log":
                log_ticks(axis)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["series", "step", "ppl", "cos"]); w.writeheader(); w.writerows(rows)
    print("wrote", os.path.join(OUT, name))
    for label, *_ in series:
        s, ppl, cos = data[label]
        print(f"  {label:18s} final perplexity {ppl[-1]:6.2f}   cosine {cos[-1]:.3f}")


for name, (series, titles) in FIGS.items():
    figure(name, series, titles)
