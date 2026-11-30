#!/usr/bin/env bash
# Launch the observation ablations once three of the first-batch training runs have finished.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PROBE_TORCH_THREADS=1
while true; do
  n=$(grep -l "done in" results/rl_res_b090_s0.log results/rl_res_b075_s0.log results/rl_res_b060_s0.log results/rl_res_unc_s0.log results/rl_res_b075_s1.log results/rl_res_b075_s2.log results/rl_abs_b075_s0.log 2>/dev/null | wc -l)
  if [ "$n" -ge 3 ]; then break; fi
  sleep 300
done
echo "launching ablations at $(date)" >> results/queue_log.txt
(PROBE_TORCH_THREADS=1 python -u experiments/train_rl.py --tag res_meanonly_b075_s0 --mode residual --obs mean_only --budget 0.75 --lam 5 --lam-lr 1.0 --epochs 50 --N 48 --seed 0 > results/rl_res_meanonly_b075_s0.log 2>&1 &)
(PROBE_TORCH_THREADS=1 python -u experiments/train_rl.py --tag res_nohazard_b075_s0 --mode residual --obs no_hazard --budget 0.75 --lam 5 --lam-lr 1.0 --epochs 50 --N 48 --seed 0 > results/rl_res_nohazard_b075_s0.log 2>&1 &)
(PROBE_TORCH_THREADS=1 python -u experiments/train_rl.py --tag res_norule_b075_s0 --mode residual --obs no_rule --budget 0.75 --lam 5 --lam-lr 1.0 --epochs 50 --N 48 --seed 0 > results/rl_res_norule_b075_s0.log 2>&1 &)
echo "ablations launched" >> results/queue_log.txt
