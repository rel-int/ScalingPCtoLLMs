/* Trains one copy of the network off the main thread: one Adam step on all ten digits per request.
 * The page runs one of these per method, all from the same initialisation, and steps them together. */
importScripts('engine.js');
let tr = null;
function report() {
  const net = tr.net, draws = [];
  for (let q = 0; q < 10; q++) draws.push(PC.forward(net, PC.digit(q))[net.L].slice());
  postMessage({ k: tr.k, loss: tr.loss(), draws, W: net.W.slice(1).map((w) => w.slice()), b: net.b.slice(1).map((v) => v.slice()) });
}
onmessage = (e) => {
  const m = e.data;
  if (m.init) { const { L, family, seed, lr, o } = m.init; tr = new PC.Trainer(PC.makeNet({ L, ...family, seed }), o, lr); report(); }
  else if (m.step && tr) { tr.step(); report(); }
};
