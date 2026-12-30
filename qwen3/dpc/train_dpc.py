#!/usr/bin/env python3
"""Trainer of the Qwen3-0.6B ΔPC run (Section 4.1, Appendix E); the engine is ../dpc_opt/qwen_dpc.py.

Data parallel over --dp GPUs with --accum accumulated micro-batches per GPU. Logs the validation perplexity every
--eval_every steps and the cosine with the backpropagation gradient on a held-out batch every --cos_every steps.
Keeps rolling checkpoints (<save>_last.pkl, <save>_prev1.pkl) and the milestones <save>_0p5B.pkl,
<save>_1p0B.pkl; --resume auto restarts from the last checkpoint. Launched by run.sh.
"""
import argparse, gc, math, os, pickle, signal, sys, time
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
import qwen_dpc as QL


def build_parser():
    ap = argparse.ArgumentParser()
    # Inference (Appendix E, Table 2)
    ap.add_argument("--preset", default="perfect_hybrid", choices=list(QL.PRESETS),
                    help="numerics of the relaxation (qwen_dpc.PRESETS)")
    ap.add_argument("--ladder", default="edge_floor", choices=["edge_floor"], help="rule of the scales")
    ap.add_argument("--equil_iters", type=int, default=6, help="Lanczos steps per edge gain")
    ap.add_argument("--equil_rho", type=float, default=0.60, help="gain of every rescaled edge")
    ap.add_argument("--max_ladder", type=float, default=62.0, help="cap of the range of the scales (decades)")
    ap.add_argument("--local_cap", type=int, default=1, help="1: Jacobi (diagonal) preconditioner of the relaxation")
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--lmin", type=float, default=0.38, help="lower edge of the band")
    ap.add_argument("--lmax_mult", type=float, default=0.88, help="upper edge of the band, times the bound on lambda_max")
    ap.add_argument("--ticks", type=int, default=500, help="ceiling on the relaxation steps")
    ap.add_argument("--min_ticks", type=int, default=68, help="minimum number of relaxation steps")
    ap.add_argument("--stop_tol", type=float, default=1e-2, help="stop when the largest change of the errors is below")
    ap.add_argument("--stop_every", type=int, default=4, help="check the stopping rule every so many steps")
    ap.add_argument("--gate_tol", type=float, default=1.0, help="drop samples whose residual ratio is not below")
    # Optimiser and schedule
    ap.add_argument("--branch_scale", type=float, default=0.0, help="<= 0: 1/sqrt(28)")
    ap.add_argument("--spec_cap", type=float, default=8.0, help="largest singular value of the block matrices; 0: none")
    ap.add_argument("--lr", type=float, default=6e-4, help="AdamW learning rate")
    ap.add_argument("--muon_lr", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.1, help="AdamW weight decay")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--steps", type=int, default=25431, help="length of the cosine schedule (2.5B tokens)")
    ap.add_argument("--stop_at_step", type=int, default=10173, help="last step trained (1.0B tokens); 0: --steps")
    # Batch, data, evaluation, checkpoints
    ap.add_argument("--bs", type=int, default=192, help="global batch size")
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--dp", type=int, default=6, help="number of GPUs in data parallel (0: one, without pmap)")
    ap.add_argument("--accum", type=int, default=4, help="accumulated micro-batches per device")
    ap.add_argument("--data_dir", default=QD.DEFAULT_DATA_DIR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_batches", type=int, default=8)
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--cos_every", type=int, default=500, help="cosine with backpropagation every so many steps; 0: never")
    ap.add_argument("--save", default="")
    ap.add_argument("--resume", default="auto", help="checkpoint path, or auto: <save>_last.pkl if present")
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--keep_last", type=int, default=2)
    ap.add_argument("--milestone_tokens", default="500000000,1000000000", help="token counts of kept checkpoints")
    ap.add_argument("--stop_file", default="", help="pause when this file exists (default: <save>.STOP)")
    ap.add_argument("--max_minutes", type=float, default=0.0, help="pause after so many minutes; 0: never")
    ap.add_argument("--log", default="")
    return ap


def main():
    args = build_parser().parse_args()
    if args.resume == "auto" and args.save:
        base = args.save.replace(".pkl", "")
        cand_last = base + "_last.pkl"
        cand_prev = base + "_prev1.pkl"
        args.resume = cand_last if os.path.exists(cand_last) else (cand_prev if os.path.exists(cand_prev) else "")
    if not args.stop_file and args.save:
        args.stop_file = args.save + ".STOP"

    target_steps = min(args.steps, args.stop_at_step) if args.stop_at_step > 0 else args.steps

    log_f = open(args.log, "a", buffering=1) if args.log else None
    def say(*m):
        line = " ".join(str(x) for x in m)
        print(line, flush=True)
        if log_f is not None:
            log_f.write(line + "\n")

    say(f"===== launch {time.strftime('%Y-%m-%d %H:%M:%S')} | pid={os.getpid()} | "
        f"dp={args.dp} bs={args.bs} accum={args.accum} T={args.T} seed={args.seed} target_steps={target_steps}/{args.steps} =====")

    ndev = int(args.dp)
    if ndev:
        assert len(jax.local_devices()) >= ndev, f"requested --dp {ndev}, found {len(jax.local_devices())} devices"
        assert args.bs % (ndev * args.accum) == 0, f"bs={args.bs} must be divisible by dp*accum={ndev*args.accum}"
    else:
        assert args.bs % args.accum == 0, f"bs={args.bs} must be divisible by accum={args.accum}"

    cfg = QM.config(args.branch_scale)

    train_stream = QD.load_stream("train", args.data_dir)
    val_stream = QD.load_stream("val", args.data_dir)
    valid = QD.eval_batches(val_stream, args.eval_bs, args.T, args.eval_batches, seed=0)

    params = QM.init_params(jax.random.PRNGKey(args.seed), cfg, dtype=jnp.float32)

    micro_bs = args.bs // ((ndev if ndev else 1) * args.accum)
    say(f"Qwen3-0.6B ({QM.n_params(params):,} params, br={cfg.branch_scale:.4f}) | "
        f"grad=dpc preset={args.preset} dp={ndev} accum={args.accum} micro_bs={micro_bs} global_bs={args.bs} T={args.T}")

    opt = QM.make_optimizer(args.lr, args.muon_lr, args.wd, args.clip, args.warmup, args.steps, args.spec_cap)

    rope = QM.precompute_rope(args.T, cfg.head_dim, cfg.rope_theta)
    inv_sd = jnp.float32(1.0 / math.sqrt(cfg.head_dim))
    eval_attn_fn = lambda q, k, v: QK.attn_core_gqa(q * inv_sd, k, v, causal=True, use_bf16=False)  # validation: fp32
    bp_attn_f32 = lambda q, k, v: QK.attn_core_gqa(q * inv_sd, k, v, causal=True, use_bf16=False)   # cosine probe

    pc_kw = dict(
        rope=rope, preset=args.preset, ladder=args.ladder, beta=args.beta, ticks=args.ticks, lmin=args.lmin,
        lmax_mult=args.lmax_mult, stop_tol=args.stop_tol, stop_every=args.stop_every, min_ticks=args.min_ticks,
        gate_tol=args.gate_tol, equil_iters=args.equil_iters, equil_rho=args.equil_rho, max_ladder=args.max_ladder,
        local_cap=bool(args.local_cap),
    )

    def _allreduce(g, info):
        if not ndev:
            return g, info
        g = lax.pmean(g, "dp")
        info = {k: (lax.pmax(v, "dp") if k in ("ratio_max", "ticks", "lmax") else lax.pmean(v, "dp"))
                for k, v in info.items()}
        return g, info

    def _step_body(p, st, x, y):
        if args.accum > 1:
            xs = x.reshape(args.accum, -1, x.shape[-1])
            ys = y.reshape(args.accum, -1, y.shape[-1])
            g0 = jax.tree_util.tree_map(jnp.zeros_like, p)
            def micro(g_acc, xy):
                g_, info_ = QL.ep_live_qwen(p, xy[0], xy[1], cfg, **pc_kw)
                return jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g_), info_
            g_sum, infos = lax.scan(micro, g0, (xs, ys))
            inv_acc = jnp.float32(1.0 / args.accum)
            g = jax.tree_util.tree_map(lambda a: a * inv_acc, g_sum)
            info = {k: (v.max() if k in ("ratio_max", "ticks", "lmax") else v.mean())
                    for k, v in infos.items()}
        else:
            g, info = QL.ep_live_qwen(p, x, y, cfg, **pc_kw)

        g, info = _allreduce(g, info)
        # A step with a non-finite update is skipped.
        g_finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in jax.tree_util.tree_leaves(g)]))
        g_safe = jax.tree_util.tree_map(lambda a: jnp.where(g_finite, a, 0.0), g)
        upd, st_new = opt.update(g_safe, st, p)
        p_new = optax.apply_updates(p, upd)
        p = jax.tree_util.tree_map(lambda a, b: jnp.where(g_finite, a, b), p_new, p)
        st = jax.tree_util.tree_map(lambda a, b: jnp.where(g_finite, a, b), st_new, st)
        info["step_skipped"] = jnp.where(g_finite, jnp.float32(0.0), jnp.float32(1.0))
        return p, st, info

    if ndev:
        devs = jax.local_devices()[:ndev]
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

    # Cosine between the ΔPC update and the backpropagation gradient (fp32 attention) on a held-out micro-batch:
    # all parameters, block parameters, block 0.
    @jax.jit
    def cos_probe(p, xb, yb):
        xb = xb[:micro_bs]; yb = yb[:micro_bs]
        g_pc, _ = QL.ep_live_qwen(p, xb, yb, cfg, **pc_kw)
        g_bp = QM.bp_grad(p, xb, yb, cfg, rope=rope, attn_fn=bp_attn_f32)
        gp_blk = {k: v for k, v in g_pc["theta"].items() if k != "tok_emb"}
        gb_blk = {k: v for k, v in g_bp["theta"].items() if k != "tok_emb"}
        return QM.cosine(g_pc, g_bp), QM.cosine(gp_blk, gb_blk), QM.cosine(g_pc["theta"]["b0"], g_bp["theta"]["b0"])

    @jax.jit
    def all_finite(p):
        return jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in jax.tree_util.tree_leaves(p)]))

    wnorms = jax.jit(lambda p: QM.weight_norms(p, cfg.n_layer))

    st = opt.init(params)
    rng = np.random.default_rng(args.seed)
    s0 = 0
    if args.resume:
        with open(args.resume, "rb") as f:
            ck = pickle.load(f)
        params = jax.tree_util.tree_map(jnp.asarray, ck["params"])
        st = jax.tree_util.tree_map(jnp.asarray, ck["opt_state"])
        rng.bit_generator.state = ck["rng"]
        s0 = int(ck["step"])
        del ck; gc.collect()
        say(f"resumed {args.resume} at step {s0}")

    params, st = replicate(params), replicate(st)

    def rotate_snapshots():
        base = args.save.replace(".pkl", "")
        names = [base + "_last.pkl"] + [base + f"_prev{k}.pkl" for k in range(1, args.keep_last)]
        for k in range(len(names) - 1, 0, -1):
            if os.path.exists(names[k - 1]):
                os.replace(names[k - 1], names[k])

    def save_state(path, s):
        p_host = unreplicate(params)
        if not bool(all_finite(p_host)):
            say(f"NON-FINITE params at step {s}: refusing to overwrite snapshot")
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
        if path.endswith("_last.pkl") and args.keep_last > 1:
            rotate_snapshots()
        os.replace(tmp, path)
        say(f"checkpoint {path} at step {s}")

    STOP = {"why": ""}
    def _on_signal(sig, _frame):
        STOP["why"] = STOP["why"] or f"signal {sig}"
    for _sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(_sig, _on_signal)

    # Milestone checkpoints, never rotated: 0.5B tokens -> <save>_0p5B.pkl, 1.0B -> <save>_1p0B.pkl
    tok_per_step = args.bs * args.T
    milestone_steps = {}
    if args.milestone_tokens and args.save:
        for tok_str in args.milestone_tokens.split(","):
            tok_str = tok_str.strip()
            if not tok_str:
                continue
            tok_val = float(tok_str)
            st_m = max(1, int(round(tok_val / tok_per_step)))
            if st_m <= target_steps:
                if tok_val >= 5e8:
                    lbl = f"{tok_val / 1e9:.1f}B".replace(".", "p")
                elif tok_val >= 1e6:
                    lbl = f"{tok_val / 1e6:.0f}M"
                else:
                    lbl = f"{int(tok_val)}"
                milestone_steps[st_m] = lbl
        if milestone_steps:
            say("persistent milestones:", ", ".join(f"{lbl}@step {k}" for k, lbl in sorted(milestone_steps.items())))

    px, py = (jnp.asarray(a) for a in valid[0])
    t0 = time.time(); tl = t0; acc = {}; last_eval_s = s0; consec_skip = 0

    for s in range(s0 + 1, target_steps + 1):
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

        for k, v in info.items():
            if k != "step_skipped":
                acc.setdefault(k, []).append(float(v))

        # Samples dropped by the per-sample gate (Appendix E)
        if float(info["gated"]) > 0:
            say(f"GATED step {s}: frac={float(info['gated']):.4f} ratio_max={float(info['ratio_max']):.2e} "
                f"ticks={float(info['ticks']):.0f} lmax={float(info['lmax']):.2f} ladder={float(info['ladder']):.1f}d")

        if s == s0 + 1 or s % args.eval_every == 0 or s == target_steps:
            p0 = unreplicate(params)
            val = evaluate(p0)
            ppl = math.exp(min(val, 50.0))
            extra = ""
            if args.cos_every and (s % args.cos_every == 0 or s == s0 + 1 or s == target_steps):
                c_all, c_blk, c_b0 = cos_probe(p0, px, py)
                extra += f"  cos {float(c_all):.6f} (blk {float(c_blk):.6f} b0 {float(c_b0):.6f})"
            # Means since the last evaluation: ticks = relaxation steps, lmax = upper edge of the band,
            # ladder = range of the scales (decades), ratio = final over initial residual
            if acc:
                extra += (
                    f"  gated {np.mean(acc['gated']):.4f}  ratio med {np.median(acc['ratio_med']):.1e} max {np.max(acc['ratio_max']):.1e}"
                    f"  ticks mean {np.mean(acc['ticks']):.0f} max {np.max(acc['ticks']):.0f}"
                    f"  lmax {np.mean(acc['lmax']):.2f}  ladder {np.mean(acc['ladder']):.1f}d  log10C {np.mean(acc['log10_C']):.1f}"
                )
                acc = {}
            dt_step = (time.time() - tl) / max(1, s - last_eval_s)
            last_eval_s = s
            tok_s = (args.bs * args.T) / max(1e-6, dt_step)
            say(f"step {s:6d}  tok {s * tok_per_step / 1e9:6.3f}B  val_loss {val:.4f}  ppl {ppl:8.2f}  "
                f"{dt_step*1e3:7.0f} ms/step  {tok_s:7.0f} tok/s  elapsed {(time.time()-t0)/60:.1f}m{extra}")
            tl = time.time()
            wn = jax.device_get(wnorms(p0))
            say(f"wnorm {s:6d}  qnorm_max {float(wn['qnorm_max']):.2f}  knorm_max {float(wn['knorm_max']):.2f}  "
                f"emb {float(wn['emb']):.2f}  attn_max {float(np.max(wn['attn'])):.2f}  mlp_max {float(np.max(wn['mlp'])):.2f}")
            if not math.isfinite(val):
                say(f"NON-FINITE val_loss at step {s}, stopping")
                if log_f: log_f.close()
                sys.exit(2)

        if args.save and s in milestone_steps:
            lbl = milestone_steps[s]
            save_state(args.save.replace(".pkl", f"_{lbl}.pkl"), s)
            save_state(args.save.replace(".pkl", "_last.pkl"), s)
        elif args.save and args.save_every and s % args.save_every == 0 and s < target_steps:
            save_state(args.save.replace(".pkl", "_last.pkl"), s)

        if args.stop_file and os.path.exists(args.stop_file):
            STOP["why"] = STOP["why"] or f"stop file {args.stop_file}"
        if args.max_minutes > 0 and (time.time() - t0) / 60 > args.max_minutes:
            STOP["why"] = STOP["why"] or "time limit"
        if STOP["why"] and s < target_steps:
            if args.save:
                save_state(args.save.replace(".pkl", "_last.pkl"), s)
            say(f"PAUSED at step {s} ({STOP['why']}); relaunch with --resume auto")
            if log_f: log_f.close()
            sys.exit(3 if STOP["why"] == "time limit" else 0)

    if args.save:
        # _last.pkl is kept so that the run can be continued along the same schedule.
        if target_steps not in milestone_steps:
            save_state(args.save, target_steps)
        save_state(args.save.replace(".pkl", "_last.pkl"), target_steps)
    say("done FINAL", time.strftime("%Y-%m-%d %H:%M:%S"))
    if log_f:
        log_f.close()


if __name__ == "__main__":
    main()
