#!/usr/bin/env bash
# Re-evaluate all baselines on the current code with the same BLAS thread count as the agent evaluations,
# so every comparison in the paper is paired on identical code and identical episodes.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PROBE_N_EVAL=96 PROBE_N_REP=2 python -u - << 'PY'
import sys; sys.path.insert(0, ".")
import experiments.eval_policies as ev
from probe.baselines import Never, Always, Threshold, AnalyticRule, AnalyticRuleFull
ev.evaluate("never", Never())
for A in [20, 45, 90]: ev.evaluate(f"always_A{A}", Always(A_deg=A, f=0.5 if A < 90 else 0.4))
for th in [0.2, 0.35, 0.5, 0.8]: ev.evaluate(f"threshold_{th}", Threshold(theta=th, A_deg=45))
for lam in [3, 10, 30, 100, 300]: ev.evaluate(f"analytic_lam{lam}", AnalyticRule(lam=lam))
ev.evaluate("analytic_fa_lam30", AnalyticRule(lam=30, flow_aware=True))
for lam in [30, 100]: ev.evaluate(f"analyticfull_lam{lam}", AnalyticRuleFull(lam=lam, flow_aware=True))
ev.evaluate("inertial_never", Never(), env_kwargs=dict(estimator="inertial"))
PY
PROBE_N_EVAL=64 PROBE_N_REP=2 python -u - << 'PY'
import sys; sys.path.insert(0, ".")
import experiments.eval_policies as ev
from probe.baselines import Never, Always, AnalyticRule, AnalyticRuleFull
for e in ["lab", "warehouse", "forest", "urban", "shoreline"]:
    ev.evaluate(f"env_{e}_never", Never(), env_kwargs=dict(environment=e))
    ev.evaluate(f"env_{e}_always45", Always(A_deg=45, f=0.5), env_kwargs=dict(environment=e))
    ev.evaluate(f"env_{e}_analytic30", AnalyticRule(lam=30), env_kwargs=dict(environment=e))
    ev.evaluate(f"env_{e}_analyticfull30", AnalyticRuleFull(lam=30, flow_aware=True), env_kwargs=dict(environment=e))
PY
echo "rerun done"
