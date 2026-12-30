#!/usr/bin/env python3
"""Time of one training step of Qwen3-0.6B (Appendix F, Table 4): backpropagation, TanPC or ΔPC.

One method per process on `dp` GPUs: the step (gradient, all-reduce, optimizer) is compiled once and timed on the
same batches at each checkpoint of the ΔPC run (init, 0.5B and 1.0B tokens). Writes <out_dir>/<method>_<ckpt>.json.
The settings are those of the runs (../*/config.sh).
"""
import argparse, gc, json, os, pickle, sys, time
import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")

import jax
import jax.numpy as jnp
from jax import lax
import optax

HERE = os.path.dirname(os.path.abspath(__file__))
QWEN_DIR = os.path.dirname(HERE)
for _p in (QWEN_DIR, os.path.join(QWEN_DIR, "tanpc_opt"), os.path.join(QWEN_DIR, "dpc_opt")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import qwen_model as QM
import qwen_data as QD
import qwen_kernels as QK


def load_weights(ckpt_name, ckpt_prefix, cfg):
    """Initial weights for "init", otherwise the milestone checkpoint <ckpt_prefix>_<ckpt_name>.pkl."""
    if ckpt_name == "init":
        return QM.init_params(jax.random.PRNGKey(0), cfg, dtype=jnp.float32)
    with open(f"{ckpt_prefix}_{ckpt_name}.pkl", "rb") as f:
        ck = pickle.load(f)
    params = jax.tree_util.tree_map(jnp.asarray, ck["params"])
    del ck; gc.collect()
    return params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["bp", "tanpc", "dpc"])
    ap.add_argument("--ckpts", default="init,0p5B,1p0B")
    ap.add_argument("--ckpt_prefix", default=os.path.join(QWEN_DIR, "dpc", "ckpt_qwen06b_dpc"),
                    help="milestone checkpoints of the ΔPC run")
    ap.add_argument("--dp", type=int, default=6)
    ap.add_argument("--bs", type=int, default=192)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--data_seed", type=int, default=2026)
    ap.add_argument("--data_dir", default=os.path.join(QWEN_DIR, "data", "fineweb_edu_qwen3_2p6B"))
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    ckpts = [c.strip() for c in args.ckpts.split(",") if c.strip()]
    devs = jax.local_devices()[:args.dp]
    assert len(devs) == args.dp, f"requested dp={args.dp}, found {len(jax.local_devices())} devices"
    assert args.bs % (args.dp * args.accum) == 0
    micro_bs = args.bs // (args.dp * args.accum)
    tok_per_step = args.bs * args.T

    cfg = QM.config()
    opt = QM.make_optimizer(lr=6e-4, muon_lr=0.02, wd=0.1, clip=1.0, warmup=100, steps=25431, spec_cap=8.0)
    rope = QM.precompute_rope(args.T, cfg.head_dim, cfg.rope_theta)
    inv_sd = jnp.float32(1.0 / np.sqrt(cfg.head_dim))
    pc_kw = dict(
        rope=rope, ladder="edge_floor", beta=0.05, ticks=500, lmin=0.38, lmax_mult=0.88, stop_tol=1e-2,
        stop_every=4, min_ticks=68, gate_tol=1.0, equil_iters=6, equil_rho=0.60, max_ladder=62.0, local_cap=True,
    )

    if args.method == "bp":
        bp_attn_fn = lambda q, k, v: QK.attn_core_gqa(q * inv_sd, k, v, causal=True, use_bf16=True)

        def micro_grad(p, xb, yb):
            g_ = QM.bp_grad(p, xb, yb, cfg, rope=rope, attn_fn=bp_attn_fn)
            return g_, {"ticks": jnp.float32(0.0), "lmax": jnp.float32(0.0),
                        "ladder": jnp.float32(0.0), "gated": jnp.float32(0.0)}

    elif args.method == "tanpc":
        import qwen_tanpc as QT

        def micro_grad(p, xb, yb):
            return QT.ep_tanpc_qwen(p, xb, yb, cfg, preset="perfect_cached_p", **pc_kw)

    elif args.method == "dpc":
        import qwen_dpc as QL

        def micro_grad(p, xb, yb):
            return QL.ep_live_qwen(p, xb, yb, cfg, preset="perfect_hybrid", **pc_kw)

    def _step_body(p, st, x, y):
        if args.accum > 1:
            xs = x.reshape(args.accum, -1, x.shape[-1])
            ys = y.reshape(args.accum, -1, y.shape[-1])
            g0 = jax.tree_util.tree_map(jnp.zeros_like, p)

            def micro(g_acc, xy):
                g_, inf_ = micro_grad(p, xy[0], xy[1])
                return jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g_), inf_

            g_sum, infos = lax.scan(micro, g0, (xs, ys))
            inv_acc = jnp.float32(1.0 / args.accum)
            g = jax.tree_util.tree_map(lambda a: a * inv_acc, g_sum)
            info = {k: (v.max() if k in ("ratio_max", "ticks", "lmax") else v.mean())
                    for k, v in infos.items()}
        else:
            g, info = micro_grad(p, x, y)

        g = lax.pmean(g, "dp")
        info = {k: (lax.pmax(v, "dp") if k in ("ratio_max", "ticks", "lmax") else lax.pmean(v, "dp"))
                for k, v in info.items()}
        g_finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in jax.tree_util.tree_leaves(g)]))
        g_safe = jax.tree_util.tree_map(lambda a: jnp.where(g_finite, a, 0.0), g)
        upd, st_new = opt.update(g_safe, st, p)
        p_new = optax.apply_updates(p, upd)
        p = jax.tree_util.tree_map(lambda a, b: jnp.where(g_finite, a, b), p_new, p)
        st = jax.tree_util.tree_map(lambda a, b: jnp.where(g_finite, a, b), st_new, st)
        info["step_skipped"] = jnp.where(g_finite, jnp.float32(0.0), jnp.float32(1.0))
        return p, st, info

    step_fn = jax.pmap(_step_body, axis_name="dp", devices=devs, donate_argnums=(0, 1))
    replicate = lambda t: jax.device_put_replicated(t, devs)
    unreplicate = lambda t: jax.tree_util.tree_map(lambda a: a[0], t)
    shard = lambda a: a.reshape(args.dp, -1, a.shape[-1])

    # The same batches for every checkpoint (warm-up, then timed steps)
    train_stream = QD.load_stream("train", args.data_dir)
    rng = np.random.default_rng(args.data_seed)
    batches = []
    for _ in range(args.warmup + args.steps):
        xb, yb = QD.sample_batch(train_stream, rng, args.bs, args.T)
        batches.append((shard(np.asarray(xb)), shard(np.asarray(yb))))

    os.makedirs(args.out_dir, exist_ok=True)
    for ckpt_name in ckpts:
        params = load_weights(ckpt_name, args.ckpt_prefix, cfg)
        st = opt.init(params)
        params, st = replicate(params), replicate(st)

        print(f"\n[{args.method:6s} | {ckpt_name:4s} | dp={args.dp} bs={args.bs} accum={args.accum} "
              f"micro={micro_bs} T={args.T}] warm-up ({args.warmup} steps)", flush=True)

        t_compile = None
        for i in range(args.warmup):
            t0 = time.perf_counter()
            params, st, info = step_fn(params, st, jnp.asarray(batches[i][0]), jnp.asarray(batches[i][1]))
            jax.block_until_ready(info)
            dt = time.perf_counter() - t0
            if i == 0:
                t_compile = dt
            ih = unreplicate(info)
            print(f"  warmup {i+1}/{args.warmup}: {dt*1e3:8.1f} ms  ticks={float(ih.get('ticks', 0)):.0f}  "
                  f"gated={float(ih.get('gated', 0)):.4f}", flush=True)

        times_s, ticks_l, lmax_l, ladder_l, gated_l, skip_l = [], [], [], [], [], []
        for i in range(args.steps):
            xb_sh, yb_sh = batches[args.warmup + i]
            x_dev, y_dev = jnp.asarray(xb_sh), jnp.asarray(yb_sh)
            jax.block_until_ready((x_dev, y_dev))
            t0 = time.perf_counter()
            params, st, info = step_fn(params, st, x_dev, y_dev)
            jax.block_until_ready(info)
            dt = time.perf_counter() - t0
            ih = unreplicate(info)
            tk = float(ih.get("ticks", 0.0))
            lm = float(ih.get("lmax", 0.0))
            ld = float(ih.get("ladder", 0.0))
            gt = float(ih.get("gated", 0.0))
            sk = float(ih.get("step_skipped", 0.0))
            times_s.append(dt); ticks_l.append(tk); lmax_l.append(lm)
            ladder_l.append(ld); gated_l.append(gt); skip_l.append(sk)
            print(f"  step {i+1:2d}/{args.steps}: {dt*1e3:8.2f} ms  ({tok_per_step/dt:9.1f} tok/s)  "
                  f"ticks={tk:3.0f}  lmax={lm:.2f}  ladder={ld:.1f}d  gated={gt:.4f}", flush=True)

        peak_gb = []
        for d in devs:
            try:
                ms = d.memory_stats()
                if ms and "peak_bytes_in_use" in ms:
                    peak_gb.append(ms["peak_bytes_in_use"] / (1024 ** 3))
            except Exception:
                pass

        arr = np.array(times_s, dtype=np.float64)
        out = dict(
            method=args.method,
            ckpt=ckpt_name,
            dp=args.dp,
            bs=args.bs,
            accum=args.accum,
            micro_bs=micro_bs,
            T=args.T,
            head_chunk=cfg.head_chunk,
            tok_per_step=tok_per_step,
            warmup_steps=args.warmup,
            timed_steps=args.steps,
            compile_plus_step0_s=t_compile,
            times_s=times_s,
            mean_ms=float(arr.mean() * 1e3),
            std_ms=float(arr.std(ddof=1) * 1e3) if len(arr) > 1 else 0.0,
            median_ms=float(np.median(arr) * 1e3),
            min_ms=float(arr.min() * 1e3),
            max_ms=float(arr.max() * 1e3),
            tok_per_s_mean=float(tok_per_step / arr.mean()),
            tok_per_s_per_gpu=float(tok_per_step / arr.mean() / args.dp),
            ticks=ticks_l,
            ticks_mean=float(np.mean(ticks_l)),
            ticks_min=float(np.min(ticks_l)),
            ticks_max=float(np.max(ticks_l)),
            lmax_mean=float(np.mean(lmax_l)),
            ladder_mean=float(np.mean(ladder_l)),
            gated_mean=float(np.mean(gated_l)),
            steps_skipped=int(sum(skip_l)),
            peak_hbm_gb_max=float(max(peak_gb)) if peak_gb else None,
            device_kind=str(devs[0].device_kind),
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        out_json = os.path.join(args.out_dir, f"{args.method}_{ckpt_name}.json")
        with open(out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"saved {out_json}: mean={out['mean_ms']:.2f} +/- {out['std_ms']:.2f} ms/step "
              f"(median={out['median_ms']:.2f} ms, {out['tok_per_s_mean']:.0f} tok/s, "
              f"{out['tok_per_s_per_gpu']:.0f} tok/s/GPU, ticks={out['ticks_mean']:.1f}, "
              f"peak_hbm={out['peak_hbm_gb_max']:.2f} GiB)", flush=True)
        del params, st
        gc.collect()


if __name__ == "__main__":
    main()
