"""Figures 9 and 10 of the paper (training curves of Qwen3-0.6B and of ViT-Ti/16 on ImageNet-1k, in the Qwen and ViT
appendices) and the numbers of Table 1, from the training logs in ../results/:

  qwen_curves.{pdf,png}   Figure 9: perplexity | alignment with backprop
  vit_curves.{pdf,png}    Figure 10: top-1 | alignment with backprop (epoch mean)
  stdout                  Table 1 (perplexity / top-1, mean relaxation steps in parentheses) and the numbers quoted
                          in the experiments section and in the Qwen and ViT appendices

  Qwen  results/qwen3_0p6b/qwen_{dpc,tanpc,bp}.txt         (qwen3/{dpc,tanpc,bp}/run.sh)
  ViT   results/vit_imagenet1k/in1k_{dpc,tanpc,bp}.txt     (vit/{dpc,tanpc,bp}/run.sh)

dpc denotes ΔPC in the code.
    python figures/make_experiment_figs.py      -> figures/out/
"""
import os, re
import numpy as np
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
import style

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
RES = os.path.join(os.path.dirname(HERE), "results")             # training logs of the paper runs (see results/README.md)
Q = os.path.join(RES, "qwen3_0p6b")
V = os.path.join(RES, "vit_imagenet1k")
TOK = 192 * 512 / 1e9                     # tokens (B) per Qwen step
LAST = 10173                              # 1.000B tokens
BS = 192
CAP = 8.0

BLACK = style.BLACK
M = {"BP": (style.BP, style.BP_DASH, "s"), "TanPC": (style.TANPC, "-", "o"), "dpc": (style.DPC, "-", "D")}
THIN = ("BP", "dpc")
SHOW = {"BP": "BP", "TanPC": "TanPC", "dpc": "ΔPC"}
plt = style.use(legend_fontsize=19)


# ------------------------------------------------------------------ parsers
def parse_qwen(path):
    ev, wn, gated = {}, {}, []
    for ln in open(path):
        m = re.match(r"step\s+(\d+)\s+tok\s+([\d.]+)B\s+val_loss\s+([\d.]+)\s+ppl\s+([\d.]+)", ln)
        if m:
            d = dict(ppl=float(m.group(4)))
            for k, pat in [("cos", r"\bcos ([\d.]+)"), ("ticks", r"ticks mean ([\d.]+)"),
                           ("ticks_max", r"ticks mean [\d.]+ max ([\d.]+)"), ("lmax", r"lmax ([\d.]+)"),
                           ("ladder", r"ladder ([\d.]+)d")]:
                mm = re.search(pat, ln)
                if mm: d[k] = float(mm.group(1))
            ev[int(m.group(1))] = d                                   # a relaunch re-logs a step: the later wins
        m = re.match(r"wnorm\s+(\d+).*attn_max ([\d.]+)\s+mlp_max ([\d.]+)", ln)
        if m: wn[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
        m = re.match(r"GATED step (\d+): frac=([\d.]+)", ln)
        if m: gated.append((int(m.group(1)), round(float(m.group(2)) * BS)))
    return ev, wn, sorted(set(gated))


def parse_vit(path):
    ev, wn, st, cur = {}, {}, {}, None
    for ln in open(path):
        m = re.match(r"EVAL epoch\s+(\d+)\s+step\s+\d+\s+val loss\s+[\d.]+\s+top1\s+([\d.]+)\s+top5\s+([\d.]+)", ln)
        if m:
            cur = int(m.group(1)); ev[cur] = dict(top1=float(m.group(2)), top5=float(m.group(3)))
        m = re.match(r"wnorm\s+attn ((?:[\d.]+ ?)+)\s+mlp ((?:[\d.]+ ?)+)", ln)
        if m and cur is not None:
            wn[cur] = (np.array(m.group(1).split(), float), np.array(m.group(2).split(), float))
        m = re.match(r"step\s+(\d+)\s+epoch\s+([\d.]+)", ln)
        if m:
            d = dict(epoch=float(m.group(2)))
            for k, pat in [("ticks", r"ticks mean ([\d.]+)"), ("ticks_max", r"ticks mean [\d.]+ max ([\d.]+)"),
                           ("lmax", r"lmax ([\d.]+)"), ("ladder", r"ladder ([\d.]+) ?d"),
                           ("cos_mean", r"cos mean ([\d.]+)"), ("cos_min", r"cos mean [\d.]+ min ([\d.]+)"),
                           ("cos_ho", r"\bcos ([\d.]+) \(")]:
                mm = re.search(pat, ln)
                if mm: d[k] = float(mm.group(1))
            st[int(m.group(1))] = d
    return ev, wn, [st[s] for s in sorted(st)]


def per_epoch(steps, key, agg):
    out = {}
    for d in steps:
        if key in d:
            out.setdefault(int(d["epoch"]) + 1, []).append(d[key])
    e = np.array(sorted(out)); return e, np.array([agg(out[k]) for k in e])


# ------------------------------------------------------------------ data: Qwen
q = {n: parse_qwen(os.path.join(Q, f)) for n, f in (("dpc", "qwen_dpc.txt"),
                                                    ("TanPC", "qwen_tanpc.txt"),
                                                    ("BP", "qwen_bp.txt"))}
for n in q:
    assert q[n][0][LAST]["ppl"] > 0, n
QS = {n: np.array(sorted(s for s in q[n][0] if (s % 250 == 0 or s == LAST) and 1 < s <= LAST)) for n in q}
qs = np.array(sorted(set(QS["dpc"]) & set(QS["TanPC"]) & set(QS["BP"])))
assert qs[-1] == LAST
qppl = {n: np.array([q[n][0][s]["ppl"] for s in qs]) for n in q}
q_rows = [(500, "49M"), (1000, "98M"), (2500, "246M"), (5000, "492M"), (7500, "737M"), (LAST, "1.00B")]
def _cell(d, n, key, steps):
    return f"{d[key]:.2f}" + ("" if n == "BP" else f" ({steps:.0f})")
q_tab = [(lab,) + tuple(_cell(q[n][0][s], n, "ppl", q[n][0][s].get("ticks", 0)) for n in ("dpc", "TanPC", "BP")) for s, lab in q_rows]


def qser(n, key, cond=lambda s: True):
    ev = q[n][0]; s = np.array([s for s in QS[n] if key in ev[s] and cond(s)])
    return s * TOK, np.array([ev[k][key] for k in s])


# ------------------------------------------------------------------ data: ViT
v = {n: parse_vit(os.path.join(V, f)) for n, f in (("dpc", "in1k_dpc.txt"),
                                                   ("TanPC", "in1k_tanpc.txt"), ("BP", "in1k_bp.txt"))}
ve = np.arange(1, 101)
for n in v:
    assert all(k in v[n][0] for k in ve), n
for n in ("dpc", "TanPC"):
    assert all(k in v[n][1] for k in ve), (n, len(v[n][1]))
vtop = {n: np.array([v[n][0][k]["top1"] for k in ve]) for n in v}
v_steps = {n: dict(zip(*per_epoch(v[n][2], "ticks", np.mean))) for n in ("dpc", "TanPC")}
v_tab = [(str(k),) + tuple(_cell(v[n][0][k], n, "top1", v_steps.get(n, {}).get(k, 0)) for n in ("dpc", "TanPC", "BP"))
         for k in (1, 10, 25, 50, 75, 100)]


# ------------------------------------------------------------------ helpers
def line(ax, x, y, name, ls=None, marker=True, every=None, lw=None, **kw):
    c, ls0, mk = M[name]; thin = name in THIN
    ax.plot(x, y, color=c, ls=ls0 if ls is None else ls, lw=lw or (3.2 if thin else 5.0), marker=mk if marker else None,
            ms=7.5 if thin else 6.5, mfc=c, mec=BLACK, mew=0.8, markevery=every, zorder=4 if thin else 3, **kw)


def method_handles(names):
    return [Line2D([], [], color=M[n][0], ls=M[n][1], lw=3.2 if n in THIN else 5.0, marker=M[n][2], ms=9, mfc=M[n][0],
                   mec=BLACK, mew=0.8, label="BP twin" if n == "BP" else (r"$\Delta$PC" if n == "dpc" else n)) for n in names]


def letter(ax, l, x=-0.24, y=1.06):
    ax.text(x, y, l, transform=ax.transAxes, fontsize=26, fontweight="bold", va="bottom")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig); print("wrote", os.path.join(OUT, name))


# ================================================================== appendix: Qwen (perplexity | alignment)
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.8))
a = ax[0]
for n in ("BP", "TanPC", "dpc"):
    line(a, qs * TOK, qppl[n], n, every=4)
a.set_yscale("log"); a.set_yticks([25, 30, 40, 60, 100]); a.set_yticks([], minor=True)
a.yaxis.set_major_formatter(mt.ScalarFormatter()); a.yaxis.set_minor_formatter(mt.NullFormatter()); a.set_ylim(22, 110)
a.set(title="Perplexity", ylabel="Validation perplexity")
a = ax[1]
for n in ("TanPC", "dpc"):
    x, c = qser(n, "cos", lambda s: s % 500 == 0); line(a, x, c, n)       # ΔPC logs 4 decimals: linear axis
a.set_ylim(0.9990, 1.0001); a.set_yticks([0.9990, 0.9995, 1.0]); a.yaxis.set_major_formatter(mt.FormatStrFormatter("%.4f"))
a.set(title="Alignment with BP", ylabel=r"$\cos(G_{\mathrm{EP}},\,\nabla_\theta\mathcal{L})$")
for a, l in zip(ax, "ab"):
    a.set_xlabel("Tokens (billions)"); a.set_xlim(0, 1.05); a.set_xticks([0, 0.5, 1.0]); letter(a, l, -0.26)
fig.legend(handles=method_handles(("BP", "TanPC", "dpc")), loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3,
           handlelength=2.8, columnspacing=2.0, title="Method", title_fontsize=25, fontsize=23)
fig.tight_layout(w_pad=2.5); save(fig, "qwen_curves")


# ================================================================== appendix: ViT (accuracy | alignment, epoch mean)
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.6))
a = ax[0]
for n in ("BP", "TanPC", "dpc"):
    line(a, ve, vtop[n], n, every=5)
a.set_ylim(0, 70); a.set(title="Accuracy", ylabel="Validation top-1 (%)")
a = ax[1]
vcos = {}
for n in ("TanPC", "dpc"):                                      # both: the training batch every 500 steps
    vcos[n] = per_epoch(v[n][2], "cos_ho", np.mean)
    line(a, *vcos[n], n, every=10)
lo = min(c.min() for _, c in vcos.values())
a.set_ylim(np.floor(lo * 50) / 50, 1.005)
a.set(title="Alignment with BP (epoch mean)", ylabel=r"$\cos(G_{\mathrm{EP}},\,\nabla_\theta\mathcal{L})$")
for a, l in zip(ax, "ab"):
    a.set_xlabel("Epoch"); a.set_xlim(0, 102); a.set_xticks([0, 50, 100]); letter(a, l, -0.26)
fig.legend(handles=method_handles(("BP", "TanPC", "dpc")), loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3,
           handlelength=2.8, columnspacing=2.0, title="Method", title_fontsize=25, fontsize=23)
fig.tight_layout(w_pad=2.5); save(fig, "vit_curves")
print("ViT epoch-mean cos min:", {SHOW[n]: round(float(c.min()), 4) for n, (_, c) in vcos.items()},
      "ΔPC epochs below 0.998:", int((vcos["dpc"][1] < 0.998).sum()))


# ================================================================== numbers for the text
print("\nTable 1, Qwen3-0.6B: tokens | ΔPC (steps) | TanPC (steps) | BP", *q_tab, sep="\n  ")
for n in ("TanPC", "dpc"):
    gap = qppl[n] - qppl["BP"]; tk = qs * TOK
    x, c = qser(n, "cos", lambda s: s % 500 == 0)
    _, tm = qser(n, "ticks", lambda s: s > 600); _, tx = qser(n, "ticks_max")
    _, lm = qser(n, "lmax"); _, ld = qser(n, "ladder")
    g = [x for x in q[n][2] if x[0] <= LAST]
    wn = q[n][1]
    print(f"Qwen {SHOW[n]}: final gap {gap[-1]:+.2f}; gap range {gap.min():+.2f}..{gap.max():+.2f}; "
          f"after 0.25B {gap[tk > 0.25].min():+.2f}..{gap[tk > 0.25].max():+.2f}; cos min {c.min():.6f} ({len(c)} probes); "
          f"ticks mean {tm.min():.0f}-{tm.max():.0f} (after step 600), max {tx.max():.0f}; lmax {lm.min():.2f}-{lm.max():.2f}; "
          f"ladder {ld.min():.1f}-{ld.max():.1f} (final {ld[-1]:.1f}); gated {sum(x[1] for x in g)} seqs on {len(g)} steps; "
          f"mlp gain max {max(w[1] for s, w in wn.items() if s <= LAST):.1f}, first at cap step "
          f"{min([s for s, w in sorted(wn.items()) if w[1] >= 63] or [-1])}")
    ms = [float(re.search(r"([\d.]+) ms/step", l).group(1)) for l in open(os.path.join(Q, {"TanPC": "qwen_tanpc.txt", "dpc": "qwen_dpc.txt"}[n]))
          if re.match(r"step\s+\d+ ", l) and int(l.split()[1]) > 2000 and re.search(r"([\d.]+) ms/step", l)]
    print(f"   s/step median {np.median(ms)/1000:.2f}")
ms = [float(re.search(r"([\d.]+) ms/step", l).group(1)) for l in open(os.path.join(Q, "qwen_bp.txt"))
      if re.match(r"step\s+\d+ ", l) and int(l.split()[1]) > 2000]
print(f"Qwen BP s/step median {np.median(ms)/1000:.3f}")
print("\nTable 1, ViT-Ti/16: epoch | ΔPC (steps) | TanPC (steps) | BP", *v_tab, sep="\n  ")
for n in ("TanPC", "dpc"):
    gap = vtop[n] - vtop["BP"]
    e1, tm = per_epoch(v[n][2], "ticks", np.mean); _, tx = per_epoch(v[n][2], "ticks_max", np.max)
    _, lm = per_epoch(v[n][2], "lmax", np.mean); _, ld = per_epoch(v[n][2], "ladder", np.mean)
    print(f"ViT {SHOW[n]}: final top1 {vtop[n][-1]:.2f} top5 {v[n][0][100]['top5']:.2f}; gap {gap.min():+.2f}..{gap.max():+.2f}; "
          f"ticks epoch-mean from ep2 {tm[1:].min():.0f}-{tm[1:].max():.0f}, max {tx.max():.0f}; lmax {lm.min():.2f}-{lm.max():.2f}; "
          f"ladder final {ld[-1]:.1f} max {ld.max():.1f}")
for n in ("TanPC", "dpc"):
    hd = [(d["epoch"], d["cos_ho"]) for d in v[n][2] if "cos_ho" in d]
    he = np.array([e for e, _ in hd]); ho = np.array([c for _, c in hd])
    first = he[ho < 0.99].min() if (ho < 0.99).any() else None
    print(f"ViT {SHOW[n]} probe cos: min {ho.min():.4f} at epoch {he[ho.argmin()]:.1f}; {len(ho)} probes; "
          f"min before ep40 {ho[he < 40].min():.4f}; after ep40 median {np.median(ho[he >= 40]):.5f}, "
          f"below 0.99 {(ho < 0.99).sum()} ({100 * (ho < 0.99).mean():.1f}%), first at epoch {first}")
print(f"BP top5 {v['BP'][0][100]['top5']:.2f}")
