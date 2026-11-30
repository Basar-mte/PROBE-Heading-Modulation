"""Held-out evaluation of the dropout-only dither control and the tuned two-role rule.
Usage: python experiments/eval_rules.py <dropdither_tuned|dropdither_sweep|tworole_tuned|envs_dropdither|envs_tworole>
Parameters come only from the training-scenario selections (results/tune_dropdither.json, results/tune_carousel.json)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import experiments.eval_policies as ev
from probe.baselines import DropoutDither
from probe.tworole import CarouselTwoRoleRule

ROOT = os.path.join(os.path.dirname(__file__), "..")
what = sys.argv[1]
ENVS = ["lab", "warehouse", "forest", "urban", "shoreline"]


def best_A():
    return json.load(open(os.path.join(ROOT, "results", "tune_dropdither.json")))["best_A"]


def tworole():
    return CarouselTwoRoleRule(**json.load(open(os.path.join(ROOT, "results", "tune_carousel.json")))["best"])


if what == "dropdither_tuned":
    ev.evaluate("dropdither_tuned", DropoutDither(best_A()))
elif what == "dropdither_sweep":
    for A in [60, 75, 90, 105, 120]:
        ev.evaluate(f"dropdither_A{A}", DropoutDither(A))
elif what == "tworole_tuned":
    ev.evaluate("tworole_tuned", tworole())
elif what == "envs_dropdither":
    for e in ENVS:
        ev.evaluate(f"env_{e}_dropdither", DropoutDither(best_A()), env_kwargs=dict(environment=e))
elif what == "envs_tworole":
    for e in ENVS:
        ev.evaluate(f"env_{e}_tworole", tworole(), env_kwargs=dict(environment=e))
else:
    raise SystemExit(f"unknown target {what}")
