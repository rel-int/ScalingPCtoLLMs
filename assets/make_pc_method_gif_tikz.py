"""Method animation in the style of Figure 2 of the paper, on the paper's 6-block transformer.

    python make_pc_method_gif_tikz.py                      # sim -> tex -> pdflatex -> pdftoppm -> pc_method.gif
    python make_pc_method_gif_tikz.py --stage 5            # one stage only, while editing
    python make_pc_method_gif_tikz.py --tex-only           # only write pc_method_frames.tex (one page per frame)
    python make_pc_method_gif_tikz.py --pdf frames.pdf     # skip LaTeX, rasterise an already compiled PDF
    python make_pc_method_gif_tikz.py --resim              # rerun the simulation (otherwise read from the cache)

The network is the reference model of the paper at small width: 6 blocks with three vertices each (a_l, h_l, f_l;
Appendix C), the residual connection a_l -> f_l drawn as an arc. The curves and the colours come from
pc_transformer_sim.py (cached in pc_transformer_sim.npz): every stage relaxes for 50 steps, as in Figure 3.
An error neuron is redder the closer its precision-weighted error is to its backprop error (Observation 2), on the
same log scale as the plot; a layer "carries its backprop error" once 1 - cos < 1e-3.

Needs numpy, pillow, jax (only to rerun the simulation), pdflatex (tikz, standalone, bm) and pdftoppm (poppler).
"""
import argparse, glob, os, shutil, subprocess, tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "pc_transformer_sim.npz")

# ---------------------------------------------------------------------------------------------- timing
FRAME_MS = 110         # one frame
HOLD_MS = 2000         # end of every stage
FINAL_MS = 3500        # end of the animation
STEP_STRIDE = 2        # relaxation steps per frame
DPI = 150              # rasterisation: 16.6 cm at 150 dpi = 980 px wide
PAD_PX = 28            # margin, in the background colour, added around every frame (at the rasterisation resolution)
OUT_W = 800            # width of the GIF in pixels, margin included

# ---------------------------------------------------------------------------------------------- stages
# curve: std, eq, hb, fp32, tan, dpc (pc_transformer_sim.py).  net: 0 value + error, 1 frozen value + displacement
# dot (TanPC), 2 value + displacement + error (Delta-PC), as in Figure 2.  {ku}, {ke}: condition numbers.
TABS = ["PC-EP", r"+\,eq.\ precisions", r"+\,heavy ball", r"+\,heavy ball", "TanPC", r"$\Delta$PC"]   # names of Figure 3
GROUPS = [("double precision (fp64)", 0, 2), ("single precision (fp32)", 3, 5)]   # label, first and last tab
LABEL = {"std": "PC-EP", "eq": "+ eq. precisions", "hb": "+ heavy ball", "fp32": "+ heavy ball",
         "tan": "TanPC", "dpc": r"$\Delta$PC"}
STAGES = [
    dict(curve="std", net=0, scales="uniform",
         subtitle=r"PC-EP with uniform precisions: the gains compound over the 6 blocks ($\kappa \approx {ku}$), and in 50 steps the nudge barely reaches the early layers."),
    dict(curve="eq", net=0, scales="sigma",
         subtitle=r"Equilibrated precisions give every vertex its own scale $\sigma_i$: $\kappa$ drops to {ke}, but 50 steps of gradient descent are still too few."),
    dict(curve="hb", net=0, scales="sigma",
         subtitle=r"Heavy ball on the known band $[0.1, 8]$: with the same 50 steps PC-EP reaches the equilibrium, and the update matches backprop."),
    dict(curve="fp32", net=0, scales="sigma",
         subtitle=r"The same PC-EP (equilibrated precisions and heavy ball) in single precision: storing $\x^* + \dx$ rounds away the displacements of the early layers."),
    dict(curve="tan", net=1, scales="sigma",
         subtitle=r"TanPC stores $\dx$ on its own and takes every derivative at the frozen free state $\x^*$: nothing is rounded away."),
    dict(curve="dpc", net=2, scales="sigma",
         subtitle=r"$\Delta$PC also stores $\dx$ on its own, but takes every derivative at the current state: no frozen copy of the forward pass."),
]

# -------------------------------------------------------------------------------------------- preamble
PREAMBLE = r"""\documentclass[tikz,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,bm}
\renewcommand{\rmdefault}{ptm}
\usetikzlibrary{arrows.meta,calc,decorations.pathmorphing}
% ---- palette and styles of Figure 2 of the paper
\definecolor{val}{RGB}{188,214,172}\definecolor{dis}{RGB}{121,166,95}\definecolor{ok}{RGB}{157,195,132}
\definecolor{err}{RGB}{222,157,155}\definecolor{red}{RGB}{209,109,106}\definecolor{txt}{RGB}{89,89,89}
\definecolor{rule}{RGB}{208,208,208}\definecolor{ice}{RGB}{226,226,226}
\newcommand{\x}{\mathbf{x}}\newcommand{\dx}{\Delta\mathbf{x}}
\tikzset{
  >={Triangle[length=4pt,width=3.6pt]},
  every node/.style={inner sep=0pt,outer sep=0pt},
  body/.style={font=\fontsize{10.5}{12}\selectfont},
  note/.style={anchor=base,font=\fontsize{10}{12}\selectfont\itshape,text=txt},
  sub/.style={anchor=north west,text width=16.4cm,align=left,font=\fontsize{11}{13.5}\selectfont\itshape,text=black!80},
  lab/.style={font=\fontsize{10.5}{12}\selectfont},
  vlab/.style={font=\fontsize{9.5}{11}\selectfont},
  sig/.style={font=\fontsize{8}{9}\selectfont,text=txt},
  axis/.style={font=\fontsize{10}{12}\selectfont,text=txt},
  ball/.style={circle,draw=black,line width=.5pt,minimum size=6.6pt},
  neuron/.style={circle,draw=black,line width=.6pt,minimum size=11.5pt},
  dbox/.style={draw=black,line width=.55pt,dash pattern=on 2.6pt off 1.8pt,rounded corners=3pt},
  tab/.style={draw=rule,line width=.6pt,rounded corners=4pt,text=txt,font=\fontsize{11}{13}\selectfont},
  tabon/.style={draw=black,line width=.8pt,rounded corners=4pt,fill=val!45!white,font=\fontsize{11}{13}\selectfont\bfseries},
}
\begin{document}
\hyphenpenalty=10000\exhyphenpenalty=10000
"""

# --------------------------------------------------------------------------------------------- geometry (cm)
W_CM = 16.5
X0, DV, DB = 1.25, .68, 2.25              # first vertex, spacing of vertices in a block, spacing of blocks
NY = [-1.55, -2.15, -2.75]                # the three units drawn for every vertex
PX0, PY0, PW, PH = 1.75, -9.1, 12.4, 3.4  # plot: origin and size
YLO, YHI = -7.0, 0.15                     # log10 range of the plot
TINT_DECADES = 5                          # error tint: 1 - cos = 1 -> none, 1e-5 -> full
REACHED = 1e-3                            # a layer carries its backprop error once 1 - cos < REACHED


def vx(k):
    return X0 + (k // 3) * DB + (k % 3) * DV


def intensity(c):
    return float(np.clip(-np.log10(np.clip(1 - c, 1e-12, 1)) / TINT_DECADES, 0, 1))


def pow10(s):
    k = int(np.round(np.log10(s)))
    return "1" if k == 0 else rf"$10^{{{k}}}$"


def sci(k):
    e = int(np.floor(np.log10(k)))
    return f"{k:.0f}" if e < 3 else rf"{k / 10 ** e:.0f} \cdot 10^{{{e}}}"


def py(v):
    return PY0 + (np.log10(np.clip(v, 10 ** YLO, 1)) - YLO) / (YHI - YLO) * PH


def tabs(active, out):
    lens = np.array([len(t.replace("$", "").replace("\\Delta", "D").replace("\\,", "")) for t in TABS], float) + 6
    gap = .14
    w = lens / lens.sum() * (W_CM - gap * (len(TABS) - 1))
    x = 0.0
    for k, t in enumerate(TABS):
        st = "tabon" if k == active else "tab"
        out.append(rf"\node[{st},minimum width={w[k]:.3f}cm,minimum height=.62cm,anchor=west] at ({x:.3f},0){{{t}}};")
        x += w[k] + gap
    # the precision of each group of tabs, with a bracket
    xl = np.concatenate([[0], np.cumsum(w + gap)])
    for name, a, b in GROUPS:
        x0, x1 = xl[a] + .05, xl[b] + w[b] - .05
        out.append(rf"\draw[txt,line width=.5pt]({x0:.3f},.42)--({x0:.3f},.55)--({x1:.3f},.55)--({x1:.3f},.42);")
        out.append(rf"\node[sig,fill=white,inner xsep=3pt,anchor=center] at ({(x0 + x1) / 2:.3f},.55){{\fontsize{{9.5}}{{11}}\selectfont {name}}};")


def network(st, cosines, sigma, out):
    L = len(cosines)
    B = L // 3
    w = [intensity(c) for c in cosines]
    X = [vx(k) for k in range(L)]
    # blocks: dashed box and name
    for l in range(B):
        x0, x1 = X[3 * l] - .42, X[3 * l + 2] + .32
        out.append(rf"\draw[dbox]({x0:.3f},-1.0)rectangle({x1:.3f},-3.45);")
        out.append(rf"\node[sig,anchor=south,fill=white,inner sep=1pt] at ({(x0 + x1) / 2:.3f},-1.08){{block {l + 1}}};")
    # straight edges between consecutive vertices (attention, MLP up, MLP down), residual arcs a_l -> f_l
    for k in range(L - 1):
        for ya in NY:
            for yb in NY:
                out.append(rf"\draw[line width=.3pt,black!40]({X[k]:.3f},{ya})--({X[k + 1]:.3f},{yb});")
    for l in range(B):
        xa, xf = X[3 * l], X[3 * l + 2]
        out.append(rf"\draw[->,line width=.55pt,black!70]({xa:.3f},{NY[0] + .22:.3f}) to[out=40,in=140] ({xf - .03:.3f},{NY[0] + .24:.3f});")
    # vertices
    for k in range(L):
        t = int(round(100 * w[k]))
        d = int(round(20 + 80 * w[k]))
        for y in NY:
            if st["net"] == 2:
                out.append(rf"\node[neuron,minimum size=10pt,fill=err!{t}!white] at ({X[k] - .15:.3f},{y + .13:.3f}){{}};")
                out.append(rf"\node[neuron,minimum size=10pt,fill=dis!{d}!white] at ({X[k] - .075:.3f},{y + .065:.3f}){{}};")
                out.append(rf"\node[neuron,minimum size=10pt,fill=val] at ({X[k]:.3f},{y}){{}};")
            else:
                out.append(rf"\node[neuron,fill=err!{t}!white] at ({X[k] - .09:.3f},{y + .08:.3f}){{}};")
                out.append(rf"\node[neuron,fill={'ice' if st['net'] == 1 else 'val'}] at ({X[k]:.3f},{y}){{}};")
                if st["net"] == 1:
                    out.append(rf"\fill[dis!{d}!white]({X[k]:.3f},{y})circle(.075);")
        name = "ahf"[k % 3]
        out.append(rf"\node[vlab,anchor=base] at ({X[k]:.3f},-3.3){{$\mathbf{{{name}}}_{{{k // 3 + 1}}}$}};")
        s = "1" if st["scales"] == "uniform" else pow10(sigma[k])
        out.append(rf"\node[sig,anchor=base] at ({X[k]:.3f},-3.78){{{s}}};")
    sym = r"$\Pi_i$" if st["scales"] == "uniform" else r"$\sigma_i$"
    out.append(rf"\node[sig,anchor=base east] at ({X[0] - .45:.3f},-3.78){{{sym}}};")
    # input, nudge and label, as in Figure 2
    xe = X[-1]
    out.append(rf"\draw[->,line width=.5pt](.0,-2.15)--({X[0] - .45:.3f},-2.15);")
    out.append(r"\node[axis,text=black,anchor=south west] at (.0,-2.05){input};")
    out.append(rf"\draw[red,line width=.8pt,decorate,decoration={{zigzag,segment length=3pt,amplitude=1.7pt,pre length=2pt,post length=2pt}}]({xe + .45:.3f},-2.15)--({xe + 1.08:.3f},-2.15);")
    out.append(rf"\node[draw,line width=.5pt,minimum width=15pt,minimum height=15pt,lab] at ({xe + 1.38:.3f},-2.15){{$\mathbf{{y}}$}};")
    out.append(rf"\node[lab,text=red] at ({xe + .92:.3f},-1.72){{nudge}}; \node[lab,text=red] at ({xe + .76:.3f},-2.52){{$\beta$}};")
    out.append(rf"\node[lab,anchor=north] at ({xe + 1.38:.3f},-2.52){{label}};")
    # the error travelling back: one shaded segment per edge, tinted by the vertices at its ends
    yb = -4.12
    for k in range(L - 1):
        a, b = int(round(100 * w[k])), int(round(100 * w[k + 1]))
        out.append(rf"\shade[left color=red!{a}!white,right color=red!{b}!white]({X[k]:.3f},{yb - .0325:.3f})rectangle({X[k + 1]:.3f},{yb + .0325:.3f});")
    a = int(round(100 * w[0]))
    out.append(rf"\fill[red!{a}!white]({X[0] - .25:.3f},{yb})--({X[0] + .01:.3f},{yb + .1025:.3f})--({X[0] + .01:.3f},{yb - .1025:.3f})--cycle;")
    out.append(rf"\fill[red]({xe:.3f},{yb})circle(.06);")
    k = int(sum(1 - c < REACHED for c in cosines))
    msg = "every vertex carries its backprop error" if k == L else f"{k} of {L} vertices carry their backprop error"
    out.append(rf"\node[note] at ({(X[0] + xe) / 2:.3f},-4.58){{{msg}}};")


def plot(si, t, data, out):
    T = len(data["std"][0]) - 1
    xs = lambda s: PX0 + s / T * PW
    out.append(rf"\draw[line width=.4pt,gray]({PX0},{PY0})--({PX0 + PW + .1},{PY0}) ({PX0},{PY0})--({PX0},{PY0 + PH + .05});")
    for v, s in [(1, "1"), (1e-3, r"$10^{-3}$"), (1e-6, r"$10^{-6}$")]:
        out.append(rf"\draw[line width=.4pt,gray]({PX0},{py(v):.3f})--++(-.06,0) node[axis,anchor=east,xshift=-2pt]{{{s}}};")
    for s in range(0, T + 1, 10):
        out.append(rf"\draw[line width=.4pt,gray]({xs(s):.3f},{PY0})--++(0,-.06) node[axis,anchor=north,yshift=-2pt]{{{s}}};")
    out.append(rf"\node[axis,text=black,anchor=north] at ({PX0 + PW / 2},{PY0 - .38}){{relaxation steps}};")
    out.append(rf"\node[axis,text=black,rotate=90,anchor=south] at ({PX0 - 1.2},{PY0 + PH / 2}){{$1 - \cos(G_{{\mathrm{{EP}}}}, \nabla_\theta \mathcal{{L}})$}};")
    cur = STAGES[si]["curve"]
    y = data[cur][0]
    pts = " ".join(f"({xs(k):.3f},{py(y[k]):.3f})" for k in range(t + 1))
    if t > 0:
        out.append(rf"\draw[dis!85!black,line width=1.1pt,line join=round] plot coordinates {{{pts}}};")
    out.append(rf"\node[ball,fill=val] at ({xs(t):.3f},{py(y[t]):.3f}){{}};")
    if t == T:      # earlier stages are not drawn; the current curve is labelled at its end
        out.append(rf"\node[axis,anchor=west,text=dis!80!black] at ({PX0 + PW + .2:.3f},{min(max(py(y[-1]), PY0 + .2), PY0 + PH):.3f}){{{LABEL[cur]}}};")


def frame(si, t, data, kappa, sigma):
    st = STAGES[si]
    out = [r"\begin{tikzpicture}[x=1cm,y=1cm]", r"\path[use as bounding box](-.05,.8)rectangle(16.55,-11.4);",
           r"\fill[white](-.05,.8)rectangle(16.55,-11.4);"]
    tabs(si, out)
    sub = st["subtitle"].replace("{ku}", sci(kappa["uniform"])).replace("{ke}", sci(kappa["eq"]))
    out.append(rf"\node[sub] at (0,-.55){{{sub}}};")
    out.append(r"\begin{scope}[yshift=-.75cm]")
    network(st, data[st["curve"]][1][t], sigma, out)
    plot(si, t, data, out)
    out.append(r"\end{scope}")
    # legend, as in Figure 2
    out.append(r"\begin{scope}[shift={(0,-10.95)}]\draw[line width=.6pt](.1,-.32)rectangle(16.4,.32);")
    for xx, c, s in [(.45, "val", "Value neuron"), (3.2, "ice", "Frozen value"), (5.95, "dis", r"Displacement $\dx$"),
                     (9.35, "err", r"Error neuron (redder: closer to backprop)")]:
        out.append(rf"\node[neuron,fill={c}] at ({xx},0){{}};\node[body,anchor=base west] at ({xx + .32},-.12){{{s}}};")
    out.append(r"\end{scope}\end{tikzpicture}")
    return "\n".join(out)


def build_tex(stages, ts, data, kappa, sigma):
    pages, durations = [], []
    for s in stages:
        for k, t in enumerate(ts):
            pages.append(frame(s, t, data, kappa, sigma))
            durations.append(HOLD_MS if k == len(ts) - 1 else FRAME_MS)
    durations[-1] = FINAL_MS
    return PREAMBLE + "\n".join(pages) + "\n\\end{document}\n", durations


def finish(frame):
    """Add a margin of PAD_PX (background colour) around a frame and scale it to OUT_W pixels wide."""
    w, h = frame.size
    padded = Image.new("RGB", (w + 2 * PAD_PX, h + 2 * PAD_PX), frame.getpixel((0, 0)))
    padded.paste(frame, (PAD_PX, PAD_PX))
    return padded.resize((OUT_W, round(padded.size[1] * OUT_W / padded.size[0])), Image.LANCZOS)


def to_gif(pdf, out, durations):
    tmp = tempfile.mkdtemp()
    subprocess.run(["pdftoppm", "-r", str(DPI), "-png", pdf, os.path.join(tmp, "p")], check=True)
    files = sorted(glob.glob(os.path.join(tmp, "p-*.png")))
    assert len(files) == len(durations), (len(files), len(durations))
    frames = [finish(Image.open(f).convert("RGB")) for f in files]
    pal = frames[0].quantize(colors=200, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    shutil.rmtree(tmp)
    print(f"wrote {out}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, {os.path.getsize(out) / 1e6:.2f} MB")


def load(resim):
    if resim or not os.path.exists(CACHE):
        import pc_transformer_sim as sim
        r = sim.run()
        arrays = {f"{k}_c": v[0] for k, v in r["res"].items()} | {f"{k}_v": v[1] for k, v in r["res"].items()}
        np.savez(CACHE, sigma=r["sigma"], ku=r["kappa"]["uniform"], ke=r["kappa"]["eq"], **arrays)
    z = np.load(CACHE)
    data = {k: (z[f"{k}_c"], z[f"{k}_v"]) for k in ("std", "eq", "hb", "fp32", "tan", "dpc")}
    return data, dict(uniform=float(z["ku"]), eq=float(z["ke"])), z["sigma"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "pc_method.gif"))
    ap.add_argument("--tex", default=os.path.join(HERE, "pc_method_frames.tex"))
    ap.add_argument("--stage", type=int, default=0, help="1-based: render only this stage")
    ap.add_argument("--tex-only", action="store_true", help="only write the .tex")
    ap.add_argument("--pdf", default="", help="rasterise this compiled PDF instead of running pdflatex")
    ap.add_argument("--resim", action="store_true", help="rerun the simulation instead of reading the cache")
    a = ap.parse_args()

    data, kappa, sigma = load(a.resim)
    T = len(data["std"][0]) - 1
    ts = list(range(0, T + 1, STEP_STRIDE))
    if ts[-1] != T:
        ts.append(T)
    stages = [a.stage - 1] if a.stage else list(range(len(STAGES)))
    tex, durations = build_tex(stages, ts, data, kappa, sigma)
    with open(a.tex, "w") as fh:
        fh.write(tex)
    print(f"wrote {a.tex}: {len(durations)} pages")
    if a.tex_only:
        return
    pdf = a.pdf
    if not pdf:
        d = os.path.dirname(a.tex) or "."
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", os.path.basename(a.tex)], cwd=d,
                       check=True, stdout=subprocess.DEVNULL)
        pdf = os.path.splitext(a.tex)[0] + ".pdf"
    to_gif(pdf, a.out, durations)


if __name__ == "__main__":
    main()
