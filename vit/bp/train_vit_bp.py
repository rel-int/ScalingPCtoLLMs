"""Trains the backpropagation twin of the ViT-Ti/16 ImageNet-1k runs (Appendix G; config.sh holds its settings).

Same model, initialisation, optimiser, schedule and augmentations as ../dpc/train_vit_dpc.py and
../tanpc/train_vit_tanpc.py, with the data loader of vit_data_fast.py (horizontal flip on the GPU).
"""
import argparse
import gc
import math
import os
import pickle
import signal
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "dpc"))

import numpy as np
import vit_data_fast as VDF

IMG = 112   # image size of vit_model.ViTConfig; the loaders start before JAX is imported


def build_parser():
    ap = argparse.ArgumentParser()
    # data and augmentation
    ap.add_argument("--data_dir", required=True, help="packed ImageNet (see ../dpc/pack_imagenet.py)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=516, help="global batch")
    ap.add_argument("--eval_bs", type=int, default=500, help="must divide the 50,000 validation images")
    ap.add_argument("--max_steps", type=int, default=0, help=">0: stop after this many updates (quick tests)")
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--mixup", type=float, default=0.8)
    ap.add_argument("--cutmix", type=float, default=1.0)
    ap.add_argument("--randaug_n", type=int, default=2)
    ap.add_argument("--randaug_m", type=int, default=9)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--prefetch", type=int, default=2)

    # optimiser: Muon on the block matrices, AdamW on the rest
    ap.add_argument("--lr", type=float, default=0.0, help="AdamW learning rate; 0: 5e-4 * bs / 512")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--b2", type=float, default=0.999)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--warmup_epochs", type=float, default=5.0)
    ap.add_argument("--end_frac", type=float, default=0.02, help="final learning rate, as a fraction of the peak")
    ap.add_argument("--muon_lr", type=float, default=0.02)
    ap.add_argument("--spec_cap", type=float, default=8.0, help="largest singular value of every block matrix")

    # parallelism, logging, checkpoints
    ap.add_argument("--dp", type=int, default=6, help="GPUs in data parallel (pmap if >= 2)")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps per GPU")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="")
    ap.add_argument("--resume", default="auto", help="checkpoint path, or 'auto' (<save>_last.pkl, then _prev1.pkl)")
    ap.add_argument("--keep_last", type=int, default=2)
    ap.add_argument("--stop_file", default="", help="default <save>.STOP")
    ap.add_argument("--max_minutes", type=float, default=0.0)
    ap.add_argument("--log", default="")
    return ap


def main():
    args = build_parser().parse_args()

    if args.lr == 0.0:
        args.lr = 5e-4 * args.bs / 512.0

    if args.resume == "auto" and args.save:
        base = args.save.replace(".pkl", "")
        cand_last = base + "_last.pkl"
        cand_prev = base + "_prev1.pkl"
        args.resume = cand_last if os.path.exists(cand_last) else (cand_prev if os.path.exists(cand_prev) else "")
    elif args.resume == "auto":
        args.resume = ""

    if not args.stop_file and args.save:
        args.stop_file = args.save + ".STOP"

    log_path = args.log or (args.save.replace(".pkl", ".txt") if args.save else os.path.join(HERE, "train_in1k_vit_bp.txt"))
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
    log_f = open(log_path, "a", buffering=1)

    def say(*m):
        line = " ".join(str(x) for x in m)
        print(line, flush=True)
        log_f.write(line + "\n")

    say(f"\n===== train_vit_bp {time.strftime('%Y-%m-%d %H:%M:%S')} | pid={os.getpid()} | {vars(args)}")

    # the data workers are started before JAX is imported, so that they do not inherit its state
    t_data = time.time()
    train_loader, val_loader, n_train, n_val = VDF.loaders(
        IMG, args.bs, args.eval_bs, data_dir=args.data_dir,
        workers=args.workers, randaug_n=args.randaug_n, randaug_m=args.randaug_m,
        seed=args.seed, prefetch_factor=args.prefetch,
    )
    assert n_val % args.eval_bs == 0, f"n_val={n_val} not divisible by eval_bs={args.eval_bs}"
    train_it0 = iter(train_loader)
    val_it0 = iter(val_loader)

    import jax
    import jax.numpy as jnp
    import optax
    import vit_model as VM

    use_pmap = int(args.dp) >= 2
    ndev = int(args.dp) if use_pmap else 0
    eff_dev = ndev if use_pmap else 1
    devs = jax.local_devices()
    assert len(devs) >= eff_dev, f"requested --dp {args.dp}, found {len(devs)} local devices"
    assert args.bs % (eff_dev * args.accum) == 0, f"bs={args.bs} not divisible by dp*accum={eff_dev * args.accum}"
    micro_bs = args.bs // (eff_dev * args.accum)

    cfg = VM.ViTConfig()
    assert cfg.img == IMG
    pos = VM.sincos2d(cfg.grid, cfg.d_model)

    steps_per_epoch = n_train // args.bs
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    say(f"data: {cfg.n_class} classes, train {n_train}, val {n_val}, {steps_per_epoch} steps/epoch, "
        f"{total_steps} steps, listing {time.time() - t_data:.1f} s, ds={type(train_loader.dataset).__name__}, "
        f"workers={args.workers}, gpu_flip=True")

    params = VM.init_params(jax.random.PRNGKey(args.seed), cfg, dtype=jnp.float32)
    say(f"ViT-Ti/16 ({VM.n_params(params):,} params = {VM.n_params(params)/1e6:.2f}M, T={cfg.T}, "
        f"br={cfg.branch_scale:.4f}) | backpropagation dp={eff_dev} (pmap={use_pmap}) "
        f"accum={args.accum} micro_bs={micro_bs} global_bs={args.bs}")

    sched = optax.warmup_cosine_decay_schedule(0.0, args.lr, warmup_steps, total_steps, end_value=args.lr * args.end_frac)
    adamw = optax.adamw(sched, b1=0.9, b2=args.b2, weight_decay=args.wd, mask=VM.wd_mask)
    msched = optax.warmup_cosine_decay_schedule(0.0, args.muon_lr, warmup_steps, total_steps, end_value=args.muon_lr * args.end_frac)
    opt = optax.chain(
        optax.clip_by_global_norm(args.clip),
        optax.multi_transform({"muon": VM.muon(msched), "adamw": adamw}, VM.muon_labels),
    )
    if args.spec_cap > 0:
        opt = optax.chain(opt, optax.masked(
            VM.spectral_cap(args.spec_cap),
            lambda p: jax.tree_util.tree_map(lambda l: l == "muon", VM.muon_labels(p)),
        ))

    MEAN_J = jnp.array(VDF.MEAN, jnp.float32).reshape(1, 3, 1, 1)
    STD_J = jnp.array(VDF.STD, jnp.float32).reshape(1, 3, 1, 1)
    YY_GRID = jnp.arange(cfg.img, dtype=jnp.int32)[:, None]
    XX_GRID = jnp.arange(cfg.img, dtype=jnp.int32)[None, :]

    def _gpu_norm(x_u8):
        return (x_u8.astype(jnp.float32) * jnp.float32(1.0 / 255.0) - MEAN_J) / STD_J

    def _gpu_flip_norm_mix(x_u8, y_int, mp, flip_key):
        """Normalisation, random horizontal flip, label smoothing, and mixup or cutmix with the reversed batch."""
        x = _gpu_norm(x_u8)
        flip = jax.random.bernoulli(flip_key, 0.5, shape=(x.shape[0], 1, 1, 1))
        x = jnp.where(flip, x[:, :, :, ::-1], x)
        t = (jax.nn.one_hot(y_int, cfg.n_class, dtype=jnp.float32) * jnp.float32(1.0 - args.smoothing)
             + jnp.float32(args.smoothing / cfg.n_class))
        use_cut, lam, y0, y1, x0, x1 = mp
        cut_mask = ((YY_GRID >= y0) & (YY_GRID < y1) & (XX_GRID >= x0) & (XX_GRID < x1))[None, None, :, :]
        x_cut = jnp.where(cut_mask, x[::-1], x)
        x_mix = lam * x + (jnp.float32(1.0) - lam) * x[::-1]
        x_out = jnp.where(use_cut, x_cut, x_mix)
        yt = lam * t + (jnp.float32(1.0) - lam) * t[::-1]
        return x_out, yt

    def step_body(p, st, x_u8, y_int, mp, step_num):
        dev_idx = jax.lax.axis_index("dp") if use_pmap else jnp.int32(0)
        flip_key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(args.seed + 99991), step_num), dev_idx)
        x, y = _gpu_flip_norm_mix(x_u8, y_int, mp, flip_key)
        if args.accum > 1:
            xs = x.reshape(args.accum, -1, *x.shape[1:])
            ys = y.reshape(args.accum, -1, *y.shape[1:])
            g0 = jax.tree_util.tree_map(jnp.zeros_like, p)

            def micro(g_acc, xy):
                loss_, g_ = VM.bp_loss_and_grad(p, xy[0], xy[1], pos, cfg)
                return jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g_), loss_

            g_sum, losses = jax.lax.scan(micro, g0, (xs, ys))
            inv_acc = jnp.float32(1.0 / args.accum)
            g = jax.tree_util.tree_map(lambda a: a * inv_acc, g_sum)
            loss = losses.mean()
        else:
            loss, g = VM.bp_loss_and_grad(p, x, y, pos, cfg)

        if use_pmap:
            g = jax.lax.pmean(g, "dp")
            loss = jax.lax.pmean(loss, "dp")

        g_finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in jax.tree_util.tree_leaves(g)]))
        g_safe = jax.tree_util.tree_map(lambda a: jnp.where(g_finite, a, 0.0), g)
        upd, st_new = opt.update(g_safe, st, p)
        p_new = optax.apply_updates(p, upd)
        p = jax.tree_util.tree_map(lambda a, b: jnp.where(g_finite, a, b), p_new, p)
        st = jax.tree_util.tree_map(lambda a, b: jnp.where(g_finite, a, b), st_new, st)
        return p, st, dict(loss=loss, step_skipped=1.0 - g_finite.astype(jnp.float32))

    if use_pmap:
        pmap_devs = devs[:ndev]
        step_fn = jax.pmap(step_body, axis_name="dp", devices=pmap_devs)
        replicate = lambda t: jax.device_put_replicated(t, pmap_devs)
        unreplicate = lambda t: jax.tree_util.tree_map(lambda a: a[0], t)
        shard = lambda a: jax.device_put_sharded(list(a.reshape(ndev, -1, *a.shape[1:])), pmap_devs)
    else:
        step_fn = jax.jit(step_body)
        replicate = unreplicate = lambda t: t
        shard = jnp.asarray

    @jax.jit
    def eval_batch(p, x_u8, y):
        lg = VM.logits(p, _gpu_norm(x_u8), pos, cfg).astype(jnp.float32)
        nll = -jnp.take_along_axis(jax.nn.log_softmax(lg, -1), y[:, None], -1)[:, 0]
        top5 = jnp.any(jnp.argsort(-lg, -1)[:, :5] == y[:, None], -1)
        return jnp.sum(nll), jnp.sum(jnp.argmax(lg, -1) == y), jnp.sum(top5)

    def evaluate(p, v_src=None):
        tot = np.zeros(3, dtype=np.float64)
        n = 0
        for xb, yb in (v_src if v_src is not None else val_loader):
            x_np = xb.numpy() if hasattr(xb, "numpy") else xb
            y_np = yb.numpy() if hasattr(yb, "numpy") else yb
            res = eval_batch(p, jnp.asarray(x_np), jnp.asarray(y_np))
            tot += np.array([float(v) for v in res], dtype=np.float64)
            n += len(y_np)
        return tot[0] / n, tot[1] / n, tot[2] / n

    @jax.jit
    def all_finite(p):
        return jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in jax.tree_util.tree_leaves(p)]))

    @jax.jit
    def wnorms_jit(p):
        return VM.wnorms(p, cfg.n_block)

    st = opt.init(params)
    rng = np.random.default_rng(args.seed)
    s, ep0, best = 0, 0, 0.0
    if args.resume:
        with open(args.resume, "rb") as f:
            ck = pickle.load(f)
        params = jax.tree_util.tree_map(jnp.asarray, ck["params"])
        st = jax.tree_util.tree_map(jnp.asarray, ck["opt_state"])
        rng.bit_generator.state = ck["rng"]
        s = int(ck["step"])
        ep0 = int(ck["epoch"])
        best = float(ck.get("best", 0.0))
        del ck
        gc.collect()
        say(f"resumed {args.resume} at epoch {ep0} step {s} best {best * 100:.2f}%")

    params, st = replicate(params), replicate(st)

    def rotate_snapshots():
        base = args.save.replace(".pkl", "")
        names = [base + "_last.pkl"] + [base + f"_prev{k}.pkl" for k in range(1, args.keep_last)]
        for k in range(len(names) - 1, 0, -1):
            if os.path.exists(names[k - 1]):
                os.replace(names[k - 1], names[k])

    def save_state(path: str, epoch: int):
        p_host = unreplicate(params)
        if not bool(all_finite(p_host)):
            say(f"NON-FINITE params at step {s}: refusing to overwrite snapshot")
            log_f.close()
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
                "epoch": epoch,
                "best": best,
                "args": vars(args),
                "cfg": cfg,
            }, f)
        del p_np, st_np
        gc.collect()
        if path.endswith("_last.pkl") and args.keep_last > 1:
            rotate_snapshots()
        os.replace(tmp, path)
        say(f"checkpoint {path} at epoch {epoch} step {s}")

    STOP = {"why": ""}

    def _on_signal(sig, _frame):
        STOP["why"] = STOP["why"] or f"signal {sig}"

    for _sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(_sig, _on_signal)

    t0 = tl = time.time()
    losses_acc = []
    consec_skip = 0
    done = False

    def _consume_step_info(step_idx: int, info_dev):
        nonlocal consec_skip, losses_acc, tl
        info_h = unreplicate(info_dev)
        skipped = float(info_h["step_skipped"]) > 0.5
        if skipped:
            consec_skip += 1
            say(f"GATED_STEP_SKIP step {step_idx}: non-finite gradient ({consec_skip} consecutive)")
            if consec_skip >= 3:
                log_f.close()
                sys.exit(2)
        else:
            consec_skip = 0

        losses_acc.append(float(info_h["loss"]))
        if step_idx % args.log_every == 0 or step_idx == 1:
            n_log = len(losses_acc)
            dt = (time.time() - tl) / max(1, n_log)
            say(f"step {step_idx:6d}  epoch {step_idx / steps_per_epoch:6.2f}   train loss {np.mean(losses_acc):.4f}   "
                f"{dt * 1e3:7.1f} ms/step   {args.bs / max(dt, 1e-6):6.0f} img/s")
            if args.save:
                with open(args.save + ".status", "w") as hb:
                    hb.write(f"step {step_idx} / {total_steps}  epoch {step_idx / steps_per_epoch:.2f}  "
                             f"s_per_step {dt:.4f}  {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            finite_loss = math.isfinite(losses_acc[-1])
            losses_acc = []
            tl = time.time()
            if not finite_loss:
                say(f"NON-FINITE train loss at step {step_idx}, aborting")
                log_f.close()
                sys.exit(2)

    for epoch in range(ep0, args.epochs):
        src_loader = train_it0 if train_it0 is not None else train_loader
        train_it0 = None
        prefetcher = VDF.AsyncRawPrefetcher(src_loader, cfg.img, rng, mixup=args.mixup, cutmix=args.cutmix, maxsize=4)
        pending = None
        for xb, yb, mp in prefetcher:
            mp_dev = replicate(tuple(np.asarray(v) for v in mp))
            step_dev = replicate(np.int32(s))
            params, st, info = step_fn(params, st, shard(xb), shard(yb), mp_dev, step_dev)
            s += 1
            if pending is not None:
                _consume_step_info(*pending)
            pending = (s, info)

            if args.stop_file and os.path.exists(args.stop_file):
                STOP["why"] = STOP["why"] or f"stop file {args.stop_file}"
            if args.max_minutes > 0 and (time.time() - t0) / 60.0 > args.max_minutes:
                STOP["why"] = STOP["why"] or "time limit"
            if STOP["why"] or (args.max_steps and s >= args.max_steps):
                done = True
                break
        if pending is not None:
            _consume_step_info(*pending)
            pending = None
        prefetcher.close()

        if done and not (args.max_steps and s >= args.max_steps):
            if args.save:
                save_state(args.save.replace(".pkl", "_last.pkl"), epoch)
            say(f"PAUSED in epoch {epoch} at step {s} ({STOP['why']}); relaunch with --resume auto")
            log_f.close()
            sys.exit(3 if STOP["why"] == "time limit" else 0)

        if args.save and not (args.max_steps and s >= args.max_steps and s < total_steps):
            save_state(args.save.replace(".pkl", "_last.pkl"), epoch + 1)

        t_ev = time.time()
        p0 = unreplicate(params)
        vl, top1, top5 = evaluate(p0, val_it0)
        val_it0 = None
        wa, wm = jax.device_get(wnorms_jit(p0))
        if math.isfinite(top1):
            best = max(best, top1)
        say(f"EVAL epoch {epoch + 1:4d}  step {s:6d}   val loss {vl:.4f}   top1 {top1 * 100:6.2f}   "
            f"top5 {top5 * 100:6.2f}   best {best * 100:6.2f}   elapsed {(time.time() - t0) / 3600:.2f} h   "
            f"eval {time.time() - t_ev:.0f} s")
        say("wnorm attn " + " ".join(f"{v:.2f}" for v in wa) + "   mlp " + " ".join(f"{v:.2f}" for v in wm))
        if not math.isfinite(vl):
            say(f"NON-FINITE val_loss at epoch {epoch + 1}, aborting")
            log_f.close()
            sys.exit(2)
        tl = time.time()
        if done:
            break

    if args.save and not (args.max_steps and s >= args.max_steps and s < total_steps):
        save_state(args.save, args.epochs)
    say("done FINAL", time.strftime("%Y-%m-%d %H:%M:%S"))
    log_f.close()


if __name__ == "__main__":
    main()
