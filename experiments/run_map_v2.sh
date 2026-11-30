#!/usr/bin/env bash
# Lock-guarded: once the two-role rule is tuned, re-run the probing map on the final code with all rules.
cd "$(dirname "$0")/.."
LOCK=results/run_map_v2.lock
if [ -e "$LOCK" ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "already running"; exit 0; fi
echo $$ > $LOCK
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until grep -q "^best " results/tune_carousel_log.txt 2>/dev/null && [ -s results/tune_dropdither.json ]; do sleep 120; done
echo "map v2 started at $(date)" >> results/queue_log.txt
PROBE_MAP_V2=1 PROBE_POOL=4 python -u experiments/exp3_map.py > results/exp3_map_v2_log.txt 2>&1
echo "map v2 finished at $(date) (exit $?)" >> results/queue_log.txt
rm -f $LOCK
