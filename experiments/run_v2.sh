#!/usr/bin/env bash
# One-shot, lock-guarded: wait for the rule tuning, train the improved learner, evaluate, rerun statistics.
cd "$(dirname "$0")/.."
LOCK=results/run_v2.lock
if [ -e "$LOCK" ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "already running"; exit 0; fi
echo $$ > $LOCK
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until grep -q "^best " results/tune_rule_log.txt 2>/dev/null; do sleep 120; done
echo "tuning finished, launching v2 at $(date)" >> results/queue_log.txt
RUNS=""
for s in 0 1 2 3 4; do RUNS="$RUNS v2_s$s"; (nohup python -u experiments/train_rl_v2.py --tag v2_s$s --seed $s > results/rl_v2_s$s.log 2>&1 &); done
for s in 0 1; do RUNS="$RUNS v2nopair_s$s v2noshape_s$s"
  (nohup python -u experiments/train_rl_v2.py --tag v2nopair_s$s --seed $s --no-pair > results/rl_v2nopair_s$s.log 2>&1 &)
  (nohup python -u experiments/train_rl_v2.py --tag v2noshape_s$s --seed $s --no-shape > results/rl_v2noshape_s$s.log 2>&1 &)
done
while true; do n=0; for r in $RUNS; do grep -aq "done in\|Traceback" results/rl_$r.log 2>/dev/null && n=$((n+1)); done; [ "$n" -ge 9 ] && break; sleep 300; done
echo "v2 training finished at $(date)" >> results/queue_log.txt
grep -al Traceback results/rl_v2*.log >> results/queue_log.txt 2>/dev/null
export OPENBLAS_NUM_THREADS=2
PROBE_N_EVAL=96 PROBE_N_REP=2 python -u - > results/eval_v2_log.txt 2>&1 << 'PY'
import sys, json; sys.path.insert(0, ".")
import experiments.eval_policies as ev
from probe.tworole import ReferenceAwareRule
tuned = json.load(open("results/tune_rule.json"))["best"]
ev.evaluate("refaware_tuned", ReferenceAwareRule(**tuned))
ev.evaluate("refaware_mu30", ReferenceAwareRule(mu=30))
PY
PROBE_N_EVAL=96 PROBE_N_REP=2 python -u experiments/eval_policies.py agent v2_s0 v2_s1 v2_s2 v2_s3 v2_s4 v2nopair_s0 v2nopair_s1 v2noshape_s0 v2noshape_s1 >> results/eval_v2_log.txt 2>&1
PROBE_N_EVAL=64 PROBE_N_REP=2 python -u - >> results/eval_v2_log.txt 2>&1 << 'PY'
import sys, json; sys.path.insert(0, ".")
import experiments.eval_policies as ev
from probe.tworole import ReferenceAwareRule
tuned = json.load(open("results/tune_rule.json"))["best"]
for e in ["lab", "warehouse", "forest", "urban", "shoreline"]:
    ev.evaluate(f"env_{e}_refaware", ReferenceAwareRule(**tuned), env_kwargs=dict(environment=e))
PY
PROBE_N_EVAL=64 PROBE_N_REP=2 python -u experiments/eval_policies.py agent_envs v2_s0 >> results/eval_v2_log.txt 2>&1
python -u experiments/motifs.py v2_s0 64 > results/motifs_v2_log.txt 2>&1
python -u experiments/motifs.py refaware 64 >> results/motifs_v2_log.txt 2>&1
python experiments/stats_report.py > results/stats_report.txt 2>&1
echo "v2 evaluation finished at $(date)" >> results/queue_log.txt
rm -f $LOCK
