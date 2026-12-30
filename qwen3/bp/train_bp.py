#!/usr/bin/env python3
"""Trainer of the Qwen3-0.6B backpropagation twin (Appendix E) and of the spectral-cap ablation (Table 3).

Same model, data, optimiser and schedule as the ΔPC and TanPC runs, with the gradient computed by backpropagation
(bf16 attention). Launched by run.sh, and by ../cap_ablation/run_one.sh for the ablation.
"""
import argparse, gc, math, os, pickle, signal, sys, time
import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")

import jax
import jax.numpy as jnp
import optax

HERE = os.path.dirname(os.path.abspath(__file__))
QWEN_DIR = os.path.dirname(HERE)
if QWEN_DIR not in sys.path:
    sys.path.insert(0, QWEN_DIR)

import qwen_model as QM
import qwen_data as QD
import qwen_kernels as QK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch_scale", type=float, default=0.0, help="<= 0: 1/sqrt(28)")
    ap.add_argument("--spec_cap", type=float, default=8.0, help="largest singular value of the block matrices; 0: none")
    ap.add_argument("--lr", type=float, default=6e-4, help="AdamW learning rate")
    ap.add_argument("--muon_lr", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.1, help="AdamW weight decay")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--steps", type=int, default=25431, help="length of the cosine schedule (2.5B tokens)")
    ap.add_argument("--stop_at_step", type=int, default=10173, help="last step trained (1.0B tokens); 0: --steps")
    ap.add_argument("--bs", type=int, default=192, help="global batch size")
    ap.add_argument("--accum", type=int, default=8, help="accumulated micro-batches per device")
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--dp", type=int, default=0, help="number of GPUs in data parallel (0: one, without pmap)")
    ap.add_argument("--data_dir", default=QD.DEFAULT_DATA_DIR)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_batches", type=int, default=8)
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--log", default="")
    ap.add_argument("--save", default="", help="checkpoint written at the last step")
    ap.add_argument("--stop_file", default="", help="stop when this file exists (default: <save>.STOP)")
    args = ap.parse_args()

    target_steps = args.stop_at_step if (args.stop_at_step and args.stop_at_step > 0) else args.steps
    if not args.stop_file and args.save:
        args.stop_file = args.save + ".STOP"

    log_f = open(args.log, "a", buffering=1) if args.log else None

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        if log_f:
            log_f.write(s + "\n")

    devs = jax.devices()
    ndev = args.dp if args.dp > 0 else 0
    if ndev:
        assert len(devs) >= ndev, f"need {ndev} devices, found {len(devs)}"
        devs = devs[:ndev]
        assert args.bs % (ndev * args.accum) == 0, f"bs={args.bs} not divisible by dp*accum={ndev*args.accum}"
    else:
        assert args.bs % args.accum == 0, f"bs={args.bs} not divisible by accum={args.accum}"

    say(f"===== launch {time.strftime('%Y-%m-%d %H:%M:%S')} | pid={os.getpid()} | "
        f"dp={ndev} bs={args.bs} accum={args.accum} T={args.T} seed={args.seed} "
        f"target_steps={target_steps}/{args.steps} =====")

    train_stream = QD.load_stream("train", args.data_dir)
    val_stream = QD.load_stream("val", args.data_dir)
    valid = QD.eval_batches(val_stream, args.eval_bs, args.T, args.eval_batches, seed=0)

    cfg = QM.config(args.branch_scale)
    params = QM.init_params(jax.random.PRNGKey(args.seed), cfg, dtype=jnp.float32)

    micro_bs = args.bs // ((ndev if ndev else 1) * args.accum)
    say(f"Qwen3-0.6B ({QM.n_params(params):,} params, br={cfg.branch_scale:.4f}) | "
        f"grad=bp dp={ndev} accum={args.accum} micro_bs={micro_bs} global_bs={args.bs} T={args.T}")

    opt = QM.make_optimizer(args.lr, args.muon_lr, args.wd, args.clip, args.warmup, args.steps, args.spec_cap)

    rope = QM.precompute_rope(args.T, cfg.head_dim, cfg.rope_theta)
    inv_sd = jnp.float32(1.0 / math.sqrt(cfg.head_dim))
    # Training uses bf16 attention; validation uses fp32 attention.
    bp_attn_fn = lambda q, k, v: QK.attn_core_gqa(q * inv_sd, k, v, causal=True, use_bf16=True)
    eval_attn_fn = lambda q, k, v: QK.attn_core_gqa(q * inv_sd, k, v, causal=True, use_bf16=False)

    def _step_body(p, st, x, y):
        if args.accum > 1:
            xs = x.reshape(args.accum, -1, x.shape[-1])
            ys = y.reshape(args.accum, -1, y.shape[-1])
            g0 = jax.tree_util.tree_map(jnp.zeros_like, p)
            def micro(g_acc, xy):
                g_ = QM.bp_grad(p, xy[0], xy[1], cfg, rope=rope, attn_fn=bp_attn_fn)
                g_acc = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g_)
                return g_acc, None
            g_sum, _ = jax.lax.scan(micro, g0, (xs, ys))
            inv_acc = jnp.float32(1.0 / args.accum)
            g = jax.tree_util.tree_map(lambda a: a * inv_acc, g_sum)
        else:
            g = QM.bp_grad(p, x, y, cfg, rope=rope, attn_fn=bp_attn_fn)

        if ndev:
            g = jax.lax.pmean(g, "dp")

        # A step with a non-finite gradient is skipped.
        g_finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in jax.tree_util.tree_leaves(g)]))
        g_safe = jax.tree_util.tree_map(lambda a: jnp.where(g_finite, a, 0.0), g)
        upd, st_new = opt.update(g_safe, st, p)
        p_new = optax.apply_updates(p, upd)
        p = jax.tree_util.tree_map(lambda a, b: jnp.where(g_finite, a, b), p_new, p)
        st = jax.tree_util.tree_map(lambda a, b: jnp.where(g_finite, a, b), st_new, st)
        info = {"step_skipped": jnp.where(g_finite, jnp.float32(0.0), jnp.float32(1.0))}
        return p, st, info

    if ndev:
        step_fn = jax.pmap(_step_body, axis_name="dp", devices=devs, donate_argnums=(0, 1))
        replicate = lambda tree: jax.device_put_replicated(tree, devs)
        unreplicate = lambda tree: jax.tree_util.tree_map(lambda a: a[0], tree)
        shard = lambda a: a.reshape(ndev, -1, a.shape[-1])
    else:
        step_fn = jax.jit(_step_body, donate_argnums=(0, 1))
        replicate = unreplicate = shard = lambda x: x

    @jax.jit
    def eval_chunk(p, xb, yb):
        return QM.ce_loss(p, xb, yb, cfg, rope=rope, attn_fn=eval_attn_fn).astype(jnp.float32)

    def evaluate(p):
        return float(np.mean([float(eval_chunk(p, jnp.asarray(a), jnp.asarray(b))) for a, b in valid]))

    @jax.jit
    def all_finite(p):
        return jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in jax.tree_util.tree_leaves(p)]))

    wnorms = jax.jit(lambda p: QM.weight_norms(p, cfg.n_layer))

    st = opt.init(params)
    rng = np.random.default_rng(args.seed)
    params, st = replicate(params), replicate(st)

    def save_state(path, s):
        p_host = unreplicate(params)
        if not bool(all_finite(p_host)):
            say(f"NON-FINITE params at step {s}: refusing to save")
            if log_f: log_f.close()
            sys.exit(2)
        p_np = jax.device_get(p_host)
        st_np = jax.device_get(unreplicate(st))
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({
                "params": p_np,
                "opt_state": st_np,
                "rng": rng.bit_generator.state,
                "step": s,
                "args": vars(args),
                "cfg": cfg,
            }, f)
        del p_np, st_np
        gc.collect()
        os.replace(tmp, path)
        say(f"checkpoint {path} at step {s}")

    STOP = {"why": ""}
    def _on_signal(sig, _frame):
        STOP["why"] = STOP["why"] or f"signal {sig}"
    for _sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(_sig, _on_signal)

    tok_per_step = args.bs * args.T
    t0 = time.time(); tl = t0; last_eval_s = 0; consec_skip = 0

    for s in range(1, target_steps + 1):
        x, y = (jnp.asarray(a) for a in QD.sample_batch(train_stream, rng, args.bs, args.T))
        params, st, info = step_fn(params, st, shard(x), shard(y))
        info = unreplicate(info)

        if float(info["step_skipped"]) > 0.5:
            consec_skip += 1
            say(f"GATED_STEP_SKIP step {s}: non-finite gradient caught and skipped ({consec_skip} consecutive)")
            if consec_skip >= 3:
                say(f"NON-FINITE 3 consecutive skipped steps at step {s}, aborting")
                if log_f: log_f.close()
                sys.exit(2)
        else:
            consec_skip = 0

        if s == 1 or s % args.eval_every == 0 or s == target_steps:
            p0 = unreplicate(params)
            val = evaluate(p0)
            ppl = math.exp(min(val, 50.0))
            dt_step = (time.time() - tl) / max(1, s - last_eval_s)
            last_eval_s = s
            tok_s = tok_per_step / max(1e-6, dt_step)
            say(f"step {s:6d}  tok {s * tok_per_step / 1e9:6.3f}B  val_loss {val:.4f}  ppl {ppl:8.2f}  "
                f"{dt_step*1e3:7.0f} ms/step  {tok_s:7.0f} tok/s  elapsed {(time.time()-t0)/60:.1f}m")
            tl = time.time()
            wn = jax.device_get(wnorms(p0))
            say(f"wnorm {s:6d}  qnorm_max {float(wn['qnorm_max']):.2f}  knorm_max {float(wn['knorm_max']):.2f}  "
                f"emb {float(wn['emb']):.2f}  attn_max {float(np.max(wn['attn'])):.2f}  mlp_max {float(np.max(wn['mlp'])):.2f}")
            if not math.isfinite(val):
                say(f"NON-FINITE val_loss at step {s}, stopping")
                if log_f: log_f.close()
                sys.exit(2)

        if args.stop_file and os.path.exists(args.stop_file):
            STOP["why"] = STOP["why"] or f"stop file {args.stop_file}"
        if STOP["why"] and s < target_steps:
            say(f"STOPPED at step {s} ({STOP['why']}); no checkpoint saved")
            if log_f: log_f.close()
            sys.exit(0)

    if args.save:
        save_state(args.save, target_steps)
    say("done FINAL", time.strftime("%Y-%m-%d %H:%M:%S"))
    if log_f:
        log_f.close()


if __name__ == "__main__":
    main()
