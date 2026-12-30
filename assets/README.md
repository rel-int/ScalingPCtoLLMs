# The method animation

`pc_method.gif` is made by

```bash
python make_pc_method_gif_tikz.py                  # -> pc_method.gif
python make_pc_method_gif_tikz.py --stage 4        # one stage only, while editing
python make_pc_method_gif_tikz.py --resim          # rerun the simulation instead of reading pc_transformer_sim.npz
python make_pc_method_gif_tikz.py --tex-only       # only write pc_method_frames.tex (one TikZ page per frame)
python make_pc_method_gif_tikz.py --pdf f.pdf      # rasterise an already compiled PDF of that .tex
```

It needs `numpy`, `pillow`, `pdflatex` (tikz, standalone, bm) and `pdftoppm` (poppler); `jax` (CPU) only to rerun the
simulation. If a single pdflatex run on all 156 pages is slow, compile per stage with `--stage N --tex-only` and join
the PDFs (e.g. `pdfunite`) before `--pdf`.

- `pc_transformer_sim.py` simulates PC-EP on a small version of the paper's reference model: 6 transformer blocks with
  three vertices each (a_l, h_l, f_l, L = 18; Appendix C), beta = 0.05, 50 relaxation steps, in six settings: uniform
  precisions, equilibrated precisions, heavy ball on the band [0.1, 8] (all fp64, +/- beta), and in fp32 the activity
  stored as `x* + dx`, TanPC and Delta-PC (one-sided nudge). For each it gives `1 - cos(update, backprop gradient)` per
  relaxation step and, per vertex, the cosine between its precision-weighted error and its backprop error.
  `CFG` at the top sets depth, widths, gains (`s_mlp`), nudge and steps; `python pc_transformer_sim.py` prints the curves.
  `pc_transformer_sim.npz` caches its output.
- The tabs use the names of Figure 3 (PC-EP, + eq. precisions, + heavy ball, TanPC, ΔPC), grouped under double
  precision (fp64) and single precision (fp32); the fp32 "+ heavy ball" tab is PC-EP with equilibrated precisions and
  heavy ball, storing the activity as `x* + dx`.
- `make_pc_method_gif_tikz.py` draws every frame in TikZ with the palette and node styles of
  Figure 2 of the paper. `STAGES` at the top holds the tabs, subtitles and curves; the timing,
  resolution, geometry and the error tint (`TINT_DECADES`, `REACHED`) follow it.
- Every frame gets a margin of `PAD_PX` pixels and is scaled to `OUT_W` pixels wide before it goes into the GIF.
