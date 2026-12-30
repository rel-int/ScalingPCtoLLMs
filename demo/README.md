# Scaling predictive coding — interactive demo

An interactive 3D, in-browser tutorial on the method of the paper, in four chapters: PC-EP with equilibrated precisions and heavy ball, TanPC, ΔPC, and training from scratch against a backprop twin. A small network that sees a digit and draws the next one relaxes its energy live; you change its depth, race the methods, drag the nudge $\beta$ and click a value node to look inside.

## Running it

The demo is a static page: plain HTML and JavaScript, with no build step. Serve this folder with any static file server, for example

```
cd demo
python -m http.server 8000   # then open http://localhost:8000
```

or publish the folder with GitHub Pages. Opening `index.html` directly from disk does not work, because browsers block ES modules and `fetch()` on `file://`.

Everything is bundled except the web fonts, which `index.html` imports from Google Fonts. Offline, the page still works and falls back to system fonts.

## The model

- A chain of 4, 12 or 24 vertices of 15 units, $x_i = W_i \tanh(x_{i-1}) + b_i$ (no skip connection) with orthogonal weights of gain 1.3, that maps a 3×5 digit to the next one, with cost $C = \tfrac12\lVert x_L - y\rVert^2$.
- `engine.js` is a JavaScript port of the relaxation of this repository: `relax`, `equilibrate`, `heavy_ball`, `relax_live` and `live_readout` (ΔPC) in `proxy/common.py`. Every number on screen comes from it.
- `nets.json` holds the weights of the three depths, $\beta$ and the lower end of the momentum band. The script that wrote it is not included in this repository.

## Files

- `index.html`: the page and its styles.
- `engine.js`: the network, PC-EP, equilibrated precisions, heavy ball, TanPC and ΔPC, with the states stored in float64 or float32. No DOM; it also runs in node.
- `app.js`: the chapters, the 3D scene and the controls.
- `train.js`: a web worker that trains one copy of the network (one Adam step on all ten digits per request); the training chapter runs one per method, from the same initialisation.
- `nets.json`: the networks.

## Third-party code

three.js r169 is vendored in `vendor/three/` under the MIT license (see `vendor/three/LICENSE`).
