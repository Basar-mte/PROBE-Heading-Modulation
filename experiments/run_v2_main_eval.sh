#!/usr/bin/env bash
# Lock-guarded: evaluate the five main v2 runs and their base rule as soon as they finish
# (run_v2.sh waits for the ablations too and will repeat these evaluations later; results are deterministic).
cd "$(dirname "$0")/.."
LOCK=results/run_v2_main_eval.lock
if [ -e "$LOCK" ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "already running"; exit 0; fi
echo $$ > $LOCK
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while true; do n=0; for s in 0 1 2 3 4; do grep -aq "done in\|Traceback" results/rl_v2_s$s.log 2>/dev/null && n=$((n+1)); done; [ "$n" -ge 5 ] && break; sleep 300; done
echo "main v2 runs finished, evaluating at $(date)" >> results/queue_log.txt
PROBE_N_EVAL=96 PROBE_N_REP=2 python -u - > results/eval_v2main_rules_log.txt 2>&1 << 'PY' &
import sys, json; sys.path.insert(0, ".")
import experiments.eval_policies as ev
from probe.tworole import ReferenceAwareRule
tuned = json.load(open("results/tune_rule.json"))["best"]
ev.evaluate("refaware_tuned", ReferenceAwareRule(**tuned))
PY
PROBE_N_EVAL=96 PROBE_N_REP=2 python -u experiments/eval_policies.py agent v2_s0 v2_s1 > results/eval_v2main_a_log.txt 2>&1 &
PROBE_N_EVAL=96 PROBE_N_REP=2 python -u experiments/eval_policies.py agent v2_s2 v2_s3 v2_s4 > results/eval_v2main_b_log.txt 2>&1 &
PROBE_N_EVAL=64 PROBE_N_REP=2 python -u experiments/eval_policies.py agent_envs v2_s0 > results/eval_v2main_envs_log.txt 2>&1 &
PROBE_N_EVAL=64 PROBE_N_REP=2 python -u - > results/eval_v2main_envrules_log.txt 2>&1 << 'PY' &
import sys, json; sys.path.insert(0, ".")
import experiments.eval_policies as ev
from probe.tworole import ReferenceAwareRule
tuned = json.load(open("results/tune_rule.json"))["best"]
for e in ["lab", "warehouse", "forest", "urban", "shoreline"]:
    ev.evaluate(f"env_{e}_refaware", ReferenceAwareRule(**tuned), env_kwargs=dict(environment=e))
PY
wait
python -u experiments/motifs.py v2_s0 64 > results/motifs_v2_log.txt 2>&1
python experiments/stats_report.py > results/stats_report.txt 2>&1
python experiments/make_tables.py > /dev/null 2>&1
echo "main v2 evaluation finished at $(date)" >> results/queue_log.txt
rm -f $LOCK
