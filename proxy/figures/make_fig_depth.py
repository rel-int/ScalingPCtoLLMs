"""Figure 5 of the paper: relaxation of TanPC across depth (depth_scaling.py), networks after 1000 steps of
backpropagation.
  a  relaxation steps to a relative error of 1e-4 of the update against the number of vertices L, three solvers; median
     and range over 4 held-out batches; dotted line: L
  b  lambda_max and lambda_min of the equilibrated Hessian against L; dotted line: the bound L^-2
  c  condition number against L
Reads proxy/depth_scaling/ when the sweep has been rerun, and otherwise results/depth_sweep/.
    python make_fig_depth.py      -> fig_depth/fig_depth.{pdf,png,csv}
"""
import csv, glob, json, os, sys
import numpy as np
from matplotlib.lines import Line2D
import matplotlib.ticker as mt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "figures"))
from style import BLACK, GRAY, BLUE, TANPC
import style

OUT = os.path.join(HERE, "fig_depth")
SRC = os.path.join(HERE, "..", "depth_scaling")
if not os.path.isdir(SRC):
    SRC = os.path.join(HERE, "..", "..", "results", "depth_sweep")
plt = style.use(legend_fontsize=19)

EPS = "0.0001"
SOLVERS = [("hb_paper", r"Heavy ball, $[0.1, 8]$", TANPC), ("hb_theory", r"Heavy ball, $[L^{-2}, 8]$", BLUE),
           ("gd", "Gradient descent", GRAY)]
NETS = [("trained", "-")]

R = sorted((json.load(open(f)) for f in glob.glob(os.path.join(SRC, "n*.json"))), key=lambda r: r["n_block"])
assert len(R) == 9, len(R)
L = np.array([r["L"] for r in R], float)
rows = []


def eb(ax, x, y, lo, hi, color, ls, marker="o", series="", qty=""):
    mfc = color
    if color == "white":                       # open marker on a near-black line
        color = BLACK
    ax.errorbar(x, y, yerr=[y - lo, hi - y], color=color, ls=ls, marker=marker, ms=9, mfc=mfc, mec=BLACK, mew=1.4,
                lw=3.2, elinewidth=1.8, capsize=4, capthick=1.8)
    rows.extend(dict(series=series, quantity=qty, L=float(a), y=float(b), lo=float(c), hi=float(d))
                for a, b, c, d in zip(x, y, lo, hi))


def log_axis(ax, ticks):
    ax.set_xscale("log"); ax.set_xticks([6, 12, 24, 54]); ax.xaxis.set_major_formatter(mt.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mt.NullFormatter()); ax.set_xlim(5, 62)
    if ticks is not None:
        ax.set_yscale("log"); ax.set_yticks(ticks); ax.yaxis.set_major_formatter(mt.ScalarFormatter())
        ax.yaxis.set_minor_formatter(mt.NullFormatter())


fig, ax = plt.subplots(1, 3, figsize=(21, 6.2))

# a: steps to 1e-4
a = ax[0]
for key, label, color in SOLVERS:
    for net, ls in NETS:
        st = np.array([[c["steps_to"][EPS] for c in r["nets"][net]["curves"][key]] for r in R], float)
        eb(a, L, np.median(st, 1), st.min(1), st.max(1), color, ls, series=f"{key} {net}", qty="steps to 1e-4")
a.plot(L, L, color=BLACK, lw=1.4, ls=(0, (2, 2)), zorder=1)
a.text(36, 24, "$L$", fontsize=20, color=BLACK, ha="left", va="center")
log_axis(a, [30, 100, 300, 1000, 3000])
a.set(title="Relaxation steps", xlabel="Vertices $L$", ylabel=r"Steps to error $10^{-4}$", ylim=(20, 4000))

# b: spectrum
b = ax[1]
for net, ls in NETS:
    for q, marker, color in (("lmax", "s", BLACK), ("lmin", "o", "white")):
        v = np.array([r["nets"][net]["spectrum"][q] for r in R])
        eb(b, L, v, v, v, color, ls, marker=marker, series=f"{q} {net}", qty=q)
b.plot(L, L ** -2.0, color=BLACK, lw=1.4, ls=(0, (2, 2)), zorder=1)
b.text(28, 6e-4, "$L^{-2}$", fontsize=20, color=BLACK, ha="center", va="top")
log_axis(b, [1e-3, 1e-2, 1e-1, 1, 10])
b.yaxis.set_major_formatter(mt.LogFormatterMathtext())
b.set(title="Spectrum", xlabel="Vertices $L$", ylabel="Eigenvalue", ylim=(2e-4, 20))
b.legend(handles=[Line2D([], [], color=BLACK, lw=3.2, marker="s", ms=9, mfc=BLACK, mec=BLACK, mew=1.1, label=r"$\lambda_{\max}$"),
                  Line2D([], [], color=BLACK, lw=3.2, marker="o", ms=9, mfc="white", mec=BLACK, mew=1.4, label=r"$\lambda_{\min}$")],
         loc="center right", bbox_to_anchor=(1.0, 0.7), fontsize=19, handlelength=1.8)

# c: condition number
c = ax[2]
for net, ls in NETS:
    v = np.array([r["nets"][net]["spectrum"]["kappa"] for r in R])
    eb(c, L, v, v, v, BLACK, ls, series=f"kappa {net}", qty="kappa")
log_axis(c, [10, 20, 30, 50, 100])
c.set(title="Condition number", xlabel="Vertices $L$", ylabel=r"$\kappa = \lambda_{\max} / \lambda_{\min}$", ylim=(10, 100))

for axi, letter in zip(ax, "abc"):
    axi.text(-0.24, 1.08, letter, transform=axi.transAxes, fontsize=26, fontweight="bold", va="bottom")
fig.legend(handles=[Line2D([], [], color=c, lw=3.2, marker="o", ms=9, mec=BLACK, mew=1.1, label=l) for _, l, c in SOLVERS],
           loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, title="Solver (a)", handlelength=1.8, columnspacing=2.0)
fig.tight_layout(w_pad=2.5)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_depth.{ext}"))
with open(os.path.join(OUT, "fig_depth.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["series", "quantity", "L", "y", "lo", "hi"]); w.writeheader(); w.writerows(rows)
print("wrote", os.path.join(OUT, "fig_depth"))
