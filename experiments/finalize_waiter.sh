#!/usr/bin/env bash
# Waits for all 16 training runs, then runs the final assembly once. Launches no training.
cd "$(dirname "$0")/.."
LOCK=results/finalize_waiter.lock
if [ -e "$LOCK" ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "waiter already running"; exit 0; fi
echo $$ > $LOCK
ALL="res_b090_s0 res_b075_s0 res_b060_s0 res_unc_s0 res_b075_s1 res_b075_s2 abs_b075_s0 res_b075_s3 res_b075_s4 res_meanonly_b075_s0 res_nohazard_b075_s0 res_norule_b075_s0 abs_b075_s1 abs_b075_s2 abs_b075_s3 abs_b075_s4"
while true; do
  n=0; for r in $ALL; do grep -aq "done in\|Traceback" results/rl_$r.log 2>/dev/null && n=$((n+1)); done
  [ "$n" -ge 16 ] && break
  sleep 300
done
echo "all 16 training runs finished at $(date)" >> results/queue_log.txt
grep -al Traceback results/rl_*.log >> results/queue_log.txt 2>/dev/null
bash experiments/finalize.sh > results/finalize_log.txt 2>&1
echo "finalize exit $? at $(date)" >> results/queue_log.txt
rm -f $LOCK
