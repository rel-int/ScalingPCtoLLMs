"""Figure 3 of the paper: PC-EP on the 6-block transformer at 50 relaxation steps. Every curve is its own run, with its
own seed and data slice (runs.py):
  a  validation perplexity, fp64: BP, PC-EP, + eq. precisions, + heavy ball      (bp, std_50s, eq_50s, hb_50)
  b  validation perplexity, fp32: PC-EP, + heavy ball, TanPC, ΔPC; BP in fp64    (std32_50, hb32_50, tg_50, lv_50s20, bp)
  c  cosine of the update with the backpropagation gradient, runs of a
  d  condition number of the Hessian along training, 64 tokens (Lanczos), uniform and equilibrated precisions
                                                                                 (lanczos_std50, lanczos_eq50)
Keys: PC = PC-EP with uniform precisions, EqPC = + equilibrated precisions, EqPC+HB = + heavy ball.
    python make_fig_50steps.py      -> fig_50steps/fig_50steps.{pdf,png,csv}"""
import csv, os, sys
import numpy as np
from matplotlib.lines import Line2D
import matplotlib.ticker as mt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "figures"))
from style import BLACK, GRAY, ORANGE, BLUE, BP, TANPC, DPC, BP_DASH
import style
from runs_io import load

OUT = os.path.join(HERE, "fig_50steps")
M = {"BP": (BP, BP_DASH, "s"), "PC": (GRAY, "-", "o"), "EqPC": (ORANGE, "-", "o"),
     "EqPC+HB": (BLUE, "-", "o"), "TanPC": (TANPC, "-", "o"), "ΔPC": (DPC, "-", "D")}
logs = lambda n: load(n)["log"]
plt = style.use(legend_fontsize=25)

rows = []


def curve(ax, x, y, name, panel, qty):
    c, ls, mk = M[name]
    thin = name in ("BP", "ΔPC")                     # drawn thinner and on top: ΔPC overlaps TanPC
    ax.plot(x, y, color=c, ls=ls, lw=3.2 if thin else 5.0, marker=mk, ms=7.5 if thin else 6.5, mfc=c, mec=BLACK, mew=0.9,
            zorder=4 if thin else 3)
    rows.extend(dict(panel=panel, series=name, quantity=qty, step=int(s), value=float(v)) for s, v in zip(x, y))


def ppl_axis(ax, ticks):
    ax.set_yscale("log"); ax.set_yticks(ticks); ax.set_yticks([], minor=True)
    ax.yaxis.set_major_formatter(mt.ScalarFormatter()); ax.yaxis.set_minor_formatter(mt.NullFormatter())


fig, axes = plt.subplots(1, 4, figsize=(23, 6.0))
ax_a, ax_b, ax_c, ax_d = axes
SKIP = 1                              # drop the evaluation at step 1 (perplexity ~1e4) so the axes show the training range

# a: perplexity, fp64
for name, run in (("PC", "std_50s"), ("EqPC", "eq_50s"), ("EqPC+HB", "hb_50"), ("BP", "bp")):
    L = logs(run)[SKIP:]
    curve(ax_a, [l["step"] for l in L], [np.exp(l["val"]) for l in L], name, "a", "ppl")
ax_a.set(title="Perplexity (fp64)", xlabel="Training step", ylabel="Validation perplexity")

# c: cosine, fp64
for name, run in (("PC", "std_50s"), ("EqPC", "eq_50s"), ("EqPC+HB", "hb_50")):
    L = logs(run)
    curve(ax_c, [l["step"] for l in L], [l["cos"] for l in L], name, "c", "cos")
ax_c.set(title="Alignment with BP", xlabel="Training step", ylabel=r"$\cos(G_{\mathrm{EP}},\,\nabla_\theta\mathcal{L})$", ylim=(0, 1.04))

# d: condition number along training (64 tokens, Lanczos)
for name, task, q in (("PC", "lanczos_std50", "F_u"), ("EqPC", "lanczos_eq50", "E_e")):
    R = sorted(load(task)["records"], key=lambda r: r["step"])
    assert all(r[f"converged_{q}"] for r in R), task
    curve(ax_d, [r["step"] for r in R], [r[f"kappa_{q}"] for r in R], name, "d", "kappa")
ax_d.set_yscale("log")
ax_d.set(title="Conditioning", xlabel="Training step", ylabel=r"Condition number $\kappa$")

# b: perplexity fp32
for name, run in (("PC", "std32_50"), ("EqPC+HB", "hb32_50"), ("TanPC", "tg_50"), ("ΔPC", "lv_50s20"), ("BP", "bp")):
    L = logs(run)[SKIP:]
    curve(ax_b, [l["step"] for l in L], [np.exp(l["val"]) for l in L], name, "b", "ppl")
TOP = 1.15 * max(r["value"] for r in rows if r["quantity"] == "ppl")      # a and b share one log range
for a_ in (ax_a, ax_b):
    ppl_axis(a_, [t for t in (50, 100, 200, 500, 1000, 2000, 5000) if t <= TOP]); a_.set_ylim(45, TOP)
ax_b.set(title="Perplexity (fp32)", xlabel="Training step", ylabel="Validation perplexity")

# zoom on the end of panel a, where BP, EqPC and EqPC+HB overlap at the log scale
ZX, ZY = (655, 1045), (53.5, 63.0)
axz = ax_a.inset_axes([0.47, 0.45, 0.50, 0.50])
for name, run in (("EqPC", "eq_50s"), ("EqPC+HB", "hb_50"), ("BP", "bp")):
    L = [l for l in logs(run) if ZX[0] <= l["step"] <= ZX[1]]
    c, ls, mk = M[name]
    axz.plot([l["step"] for l in L], [np.exp(l["val"]) for l in L], color=c, ls=ls, lw=2.6 if name == "BP" else 3.6,
             marker=mk, ms=6 if name == "BP" else 5.5, mfc=c, mec=BLACK, mew=0.8, zorder=4 if name == "BP" else 3)
axz.set_xlim(*ZX); axz.set_ylim(*ZY)
axz.set_xticks([700, 1000]); axz.set_yticks([55, 60])
axz.tick_params(labelsize=15, width=1.1, length=3.5)
for sp in axz.spines.values():
    sp.set_visible(True); sp.set_linewidth(1.2)
ax_a.indicate_inset_zoom(axz, edgecolor=BLACK, alpha=0.6, linewidth=1.1)

# zoom on the end of panel b, where BP, TanPC and ΔPC overlap
ZY4 = (53.0, 57.5)
axz4 = ax_b.inset_axes([0.47, 0.27, 0.50, 0.32])   # between PC (below) and EqPC+HB fp32 (above)
for name, run in (("TanPC", "tg_50"), ("ΔPC", "lv_50s20"), ("BP", "bp")):
    L = [l for l in logs(run) if ZX[0] <= l["step"] <= ZX[1]]
    c, ls, mk = M[name]
    thin = name in ("BP", "ΔPC")
    axz4.plot([l["step"] for l in L], [np.exp(l["val"]) for l in L], color=c, ls=ls, lw=2.6 if thin else 3.6,
              marker=mk, ms=6 if thin else 5.5, mfc=c, mec=BLACK, mew=0.8, zorder=4 if thin else 3)
axz4.set_xlim(*ZX); axz4.set_ylim(*ZY4)
axz4.set_xticks([700, 1000]); axz4.set_yticks([54, 56])
axz4.tick_params(labelsize=15, width=1.1, length=3.5)
for sp in axz4.spines.values():
    sp.set_visible(True); sp.set_linewidth(1.2)
ax_b.indicate_inset_zoom(axz4, edgecolor=BLACK, alpha=0.6, linewidth=1.1)

for a, letter in zip(axes, "abcd"):
    a.set_xticks([0, 500, 1000])
    a.text(-0.24, 1.08, letter, transform=a.transAxes, fontsize=26, fontweight="bold", va="bottom")

SHOW = {"PC": "PC-EP", "EqPC": "+ eq. precisions", "EqPC+HB": "+ heavy ball", "ΔPC": r"$\Delta$PC"}
handles = [Line2D([], [], color=M[n][0], ls=M[n][1], lw=3.2 if n in ("BP", "ΔPC") else 5.0, marker=M[n][2], ms=9, mfc=M[n][0],
                  mec=BLACK, mew=0.9, label=SHOW.get(n, n)) for n in ("BP", "PC", "EqPC", "EqPC+HB", "TanPC", "ΔPC")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=6, handlelength=2.8, columnspacing=2.6,
           title="Method", title_fontsize=25)
fig.tight_layout(w_pad=2.5)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_50steps.{ext}"))
with open(os.path.join(OUT, "fig_50steps.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["panel", "series", "quantity", "step", "value"]); w.writeheader(); w.writerows(rows)
print("wrote", OUT)
for p in "abcd":
    for n in M:
        v = [r for r in rows if r["panel"] == p and r["series"] == n]
        if v:
            print(f"{p} {n:8s} last {v[-1]['quantity']} = {v[-1]['value']:.4g}")
