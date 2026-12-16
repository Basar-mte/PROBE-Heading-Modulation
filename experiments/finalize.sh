#!/usr/bin/env bash
# Final assembly after training: evaluate agents, transfer to the five environments, motifs, figures, summary, build.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PROBE_TORCH_THREADS=2
set -x
PROBE_N_EVAL=96 PROBE_N_REP=2 python -u experiments/eval_policies.py agent res_b090_s0 res_b075_s0 res_b060_s0 res_unc_s0 res_b075_s1 res_b075_s2 res_b075_s3 res_b075_s4 abs_b075_s0 abs_b075_s1 abs_b075_s2 abs_b075_s3 abs_b075_s4 res_meanonly_b075_s0 res_nohazard_b075_s0 res_norule_b075_s0 > results/eval_agents_log.txt 2>&1
PROBE_N_EVAL=64 PROBE_N_REP=2 python -u experiments/eval_policies.py agent_envs res_b075_s0 > results/eval_agent_envs_log.txt 2>&1
python -u experiments/motifs.py res_b075_s0 64 > results/motifs_res_b075_s0_log.txt 2>&1
python -u experiments/motifs.py analytic30 64 > results/motifs_analytic30_log.txt 2>&1
python experiments/fig_policies.py
python experiments/fig_estimator.py
python experiments/fig_information.py
python experiments/fig_schematics.py
python experiments/fig_snaps.py
python experiments/summarize_results.py > results/summary.txt 2>&1
python experiments/stats_report.py > results/stats_report.txt 2>&1
[ -f Manuscript/tools/build.py ] && python Manuscript/tools/build.py   # manuscript and supplement, if present
set +x
echo "finalize done"
