"""Table 6 of the paper (the analog appendix; its strongest settings are Figure 4c) from the runs of the analog grid.
    python summarize.py [results.jsonl]
Without an argument it reads proxy/results/analog/results.jsonl when the grid has been rerun, and otherwise the runs of
the paper in results/analog_nonidealities/results.jsonl.

Run names end in _r<k> (independent data, chip and initialisation: the TanPC and PAT columns) or _s<k> (shared
initialisation: ΔPC, prefix lv_ or, under weight noise, lvd_; and the twin, suffix _bp). Mean and sample standard
deviation (ddof = 1) over the three runs of each cell; cos is the mean over training of the cosine between the TanPC
update and the backpropagation gradient of the network on the chip (cos_mean). The twin of the weight-bit rows is the
TanPC network trained at full precision and rounded after training (ptq of tg_ref_r*)."""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(HERE, "..", "results", "analog", "results.jsonl")
if len(sys.argv) > 1:
    path = sys.argv[1]
elif not os.path.exists(path):
    path = os.path.join(HERE, "..", "..", "results", "analog_nonidealities", "results.jsonl")
R = {}
for line in open(path):
    r = json.loads(line)
    R[r["name"]] = r


def runs(cell, kind):
    rs = [R[f"{cell}_{kind}{k}"] for k in range(3) if f"{cell}_{kind}{k}" in R]
    return [r for r in rs if math.isfinite(r["ppl"])], len(rs)


def stat(xs):
    if not xs:
        return "      --      "
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else float("nan")
    return f"{mu:7.2f} ± {sd:5.2f}"


ROWS = [("None (ideal chip)", "--", "ref"),
        ("Static mismatch", "sigma = 0.1", "M_gauss0.1"), ("", "sigma = 0.2", "M_gauss0.2"),
        ("", "sigma = 0.3", "M_gauss0.3"), ("", "sigma = 0.5", "M_gauss0.5"),
        ("Two branches", "sigma = 0.1", "Br_m0.1"), ("", "sigma = 0.3", "Br_m0.3"),
        ("Saturation", "1% saturated", "S_q0.99"), ("", "10% saturated", "S_q0.90"), ("", "26% saturated", "S_q0.74"),
        ("Weight bits", "2 bits", "Q_w2"), ("", "3 bits", "Q_w3"), ("", "4 bits", "Q_w4"),
        ("", "8 bits", "Q_w8"), ("", "16 bits", "Q_w16"),
        ("Combined", "3 bits, sigma = 0.3", "C_q0.90_w3_m0.3"), ("", "3 bits, sigma = 0.5", "C_q0.90_w3_m0.5"),
        ("", "4 bits, sigma = 0.3", "C_q0.90_w4_m0.3"), ("", "4 bits, sigma = 0.5", "C_q0.90_w4_m0.5"),
        ("Weight noise", "sigma_d = 1%", "D_dyn0.01"), ("", "sigma_d = 2%", "D_dyn0.02"),
        ("", "sigma_d = 5%", "D_dyn0.05"), ("", "Combined + 5%", "C_q0.90_w4_m0.5_dyn0.05")]

print(f"{'Non-ideality':18s} {'Setting':20s} {'TanPC':>15s} {'ΔPC':>15s} {'PAT':>15s} {'Twin':>15s}   cos    cos PAT")
for group, setting, c in ROWS:
    noisy = c.startswith("D_") or "dyn" in c
    tg, _ = runs(f"tg_{c}", "r")
    dpc, _ = runs(f"{'lvd' if noisy else 'lv'}_{c}", "s")
    pat, _ = runs(f"pat_{c}", "r")
    if c.startswith("Q_"):
        ref, _ = runs("tg_ref", "r")
        twin = [r["ptq"][c[3:]] for r in ref]
    else:
        twin = [r["ppl"] for r in runs(f"{c}_bp", "s")[0]]
    cos = sum(r["cos_mean"] for r in tg) / len(tg)
    cos_pat = sum(r["cos_mean"] for r in pat) / len(pat)
    print(f"{group:18s} {setting:20s} {stat([r['ppl'] for r in tg])} {stat([r['ppl'] for r in dpc])} "
          f"{stat([r['ppl'] for r in pat])} {stat(twin)}   {cos:.3f}  {cos_pat:.3f}")

print("\nTanPC under weight noise against beta (independent runs):")
for c in ("D_dyn0.01", "D_dyn0.05"):
    print(f"  {c}: " + "   ".join(f"beta {b}: {stat([r['ppl'] for r in runs(f'tg_{c}' + s, 'r')[0]])}"
                                   for b, s in (("0.05", ""), ("0.5", "_b0.5"), ("5", "_b5"))))
