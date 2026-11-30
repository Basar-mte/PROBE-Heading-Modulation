#!/usr/bin/env bash
# Full training with five seeds for the main residual policy and the from-scratch comparison.
# Already running: res_b090_s0 res_b075_s0 res_b060_s0 res_unc_s0 res_b075_s1 res_b075_s2 abs_b075_s0.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PROBE_TORCH_THREADS=1
T="python -u experiments/train_rl.py --budget 0.75 --lam 5 --lam-lr 1.0 --epochs 50 --N 48"
launch() { tag=$1; shift; echo "launch $tag at $(date)" >> results/queue_log.txt; (nohup $T --tag $tag "$@" > results/rl_$tag.log 2>&1 &); }
done_count() { n=0; for r in "$@"; do grep -q "done in\|Traceback" results/rl_$r.log 2>/dev/null && n=$((n+1)); done; echo $n; }
FIRST="res_b090_s0 res_b075_s0 res_b060_s0 res_unc_s0 res_b075_s1 res_b075_s2 abs_b075_s0"
# wave 1 (now): the two remaining main-policy seeds
launch res_b075_s3 --mode residual --seed 3
launch res_b075_s4 --mode residual --seed 4
# wave 2: when three first-batch runs finish, the observation ablations
while [ "$(done_count $FIRST)" -lt 3 ]; do sleep 300; done
launch res_meanonly_b075_s0 --mode residual --obs mean_only --seed 0
launch res_nohazard_b075_s0 --mode residual --obs no_hazard --seed 0
launch res_norule_b075_s0 --mode residual --obs no_rule --seed 0
# wave 3: when the whole first batch has finished, the from-scratch seeds 1-4
while [ "$(done_count $FIRST)" -lt 7 ]; do sleep 300; done
for s in 1 2 3 4; do launch abs_b075_s$s --mode absolute --seed $s; done
ALL="$FIRST res_b075_s3 res_b075_s4 res_meanonly_b075_s0 res_nohazard_b075_s0 res_norule_b075_s0 abs_b075_s1 abs_b075_s2 abs_b075_s3 abs_b075_s4"
while [ "$(done_count $ALL)" -lt 16 ]; do sleep 300; done
echo "all 16 training runs finished at $(date)" >> results/queue_log.txt
grep -l Traceback results/rl_*.log >> results/queue_log.txt 2>/dev/null
bash experiments/finalize.sh > results/finalize_log.txt 2>&1
echo "finalize exit $? at $(date)" >> results/queue_log.txt
