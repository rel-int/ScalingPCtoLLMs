#!/bin/bash
# Every experiment of the paper on the 6-block reference transformer (TinyStories), in the order the figures need them.
# Runs are cached in results/_runs/<name>.pkl behind lock files, so several copies of a `runs.py worker` line can run
# on different GPUs at once, and a rerun skips what is done. Data: python ../pcep/prepare_data.py --train_mb 200 first.
# The analog grid (Figure 4c, Table 6) has its own runner: analog/run_grid.sh.
#   bash run_all.sh [fig3|fig6_7|hardware|depth|figures|all]
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
case "${1:-all}" in
  fig3|all)     # Figure 3: (a, c) fp64 uniform and equilibrated precisions, heavy ball, BP; (b) fp32 with TanPC and ΔPC;
                # (d) condition number by Lanczos
    $PY runs.py worker bp std_50s eq_50s hb_50 std32_50 hb32_50 tg_50 lv_50s20 lanczos_std50 lanczos_eq50 ;;&
  fig6_7|all)   # Figures 6 and 7: uniform precisions at 50 to 1000 steps; uniform against equilibrated at 100 steps
    $PY runs.py worker bp std_50s std_100 std_250 std_1000 eq_100 ;;&
  hardware|all) # Figures 4a, b, 11 and 12 (asynchronous updates, local stopping) with TanPC; the ΔPC numbers of the
                # hardware appendix
    $PY hardware_schedules.py
    $PY hardware_schedules_dpc.py all ;;&
  depth|all)    # Figure 5: relaxation steps and spectrum against depth, 2 to 18 blocks
    $PY depth_scaling.py run 2 4 6 8 10 12 14 16 18 ;;&
  figures|all)
    $PY figures/make_fig_50steps.py
    $PY figures/make_fig_steps.py
    $PY figures/make_fig_hardware.py
    $PY figures/make_fig_depth.py ;;
esac
