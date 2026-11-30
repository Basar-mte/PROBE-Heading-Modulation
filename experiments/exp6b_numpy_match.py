"""Same 96 paired episodes as exp6 (N=48 x 2 seeds) on the numpy backend, so the two backends
can be compared episode by episode. Writes results/eval/np48_<policy>.json."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("PROBE_N_EVAL", "48"); os.environ.setdefault("PROBE_N_REP", "2")
import experiments.eval_policies as ev
from probe.baselines import Never, Always, AnalyticRule
for name, pol in [("never", Never()), ("always_A45", Always(A_deg=45, f=0.5)), ("analytic_lam30", AnalyticRule(lam=30))]:
    ev.evaluate(f"np48_{name}", pol)
