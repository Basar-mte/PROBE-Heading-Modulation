#!/usr/bin/env bash
# Lock-guarded: wait for the training-scenario selections, then evaluate the new rules on held-out episodes.
cd "$(dirname "$0")/.."
LOCK=results/run_rules_eval.lock
if [ -e "$LOCK" ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "already running"; exit 0; fi
echo $$ > $LOCK
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until [ -s results/tune_dropdither.json ]; do sleep 60; done
echo "dropdither selected ($(python -c "import json;print(json.load(open('results/tune_dropdither.json'))['best_A'])")), evaluating at $(date)" >> results/queue_log.txt
PROBE_N_EVAL=96 PROBE_N_REP=2 python -u experiments/eval_rules.py dropdither_tuned > results/eval_dropdither_log.txt 2>&1 &
PROBE_N_EVAL=64 PROBE_N_REP=2 python -u experiments/eval_rules.py envs_dropdither > results/eval_envs_dropdither_log.txt 2>&1 &
PROBE_N_EVAL=96 PROBE_N_REP=2 python -u experiments/eval_rules.py dropdither_sweep > results/eval_dropdither_sweep_log.txt 2>&1 &
until grep -q "^best " results/tune_carousel_log.txt 2>/dev/null; do sleep 120; done
echo "two-role rule tuned, evaluating at $(date)" >> results/queue_log.txt
PROBE_N_EVAL=96 PROBE_N_REP=2 python -u experiments/eval_rules.py tworole_tuned > results/eval_tworole_log.txt 2>&1 &
PROBE_N_EVAL=64 PROBE_N_REP=2 python -u experiments/eval_rules.py envs_tworole > results/eval_envs_tworole_log.txt 2>&1 &
wait
python experiments/stats_report.py > results/stats_report.txt 2>&1
echo "rules evaluation finished at $(date)" >> results/queue_log.txt
rm -f $LOCK
