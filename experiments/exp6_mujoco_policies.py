"""Policy comparison re-run on the MuJoCo physics backend (paired episodes), to check that the
ranking of policies does not depend on the integrator. Writes results/eval/mj_<policy>.json.
Run: python -u experiments/exp6_mujoco_policies.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("PROBE_N_EVAL", "48"); os.environ.setdefault("PROBE_N_REP", "2")
import experiments.eval_policies as ev
from probe.baselines import Never, Always, AnalyticRule
for name, pol in [("never", Never()), ("always_A45", Always(A_deg=45, f=0.5)), ("analytic_lam30", AnalyticRule(lam=30))]:
    ev.evaluate(f"mj_{name}", pol, env_kwargs=dict(backend="mujoco"))
