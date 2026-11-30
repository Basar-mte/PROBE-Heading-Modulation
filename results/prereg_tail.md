# Pre-registration: tail-risk test of in-dropout carouselling (seeds 781-782)

Written 2026-11-17, before any flight on seeds 781-782 was simulated. Simulation core fingerprint 809021d6d9ef
(experiments/eval_policies.py `code_hash`). Seeds 781 and 782 appear in no earlier script or result file.

## Why this test exists
The mean comparisons (seeds 777-778, and fresh seeds 779-780) showed that, with the position-state filter, a carousel
during dropouts lowers the mean settled drift but not the mean task cost, while it lowers the 90th percentile and the
maximum of the drift. A risk-sensitive criterion, the conditional value at risk (CVaR) of the per-flight outcome, was
proposed *after* seeing those percentiles. All earlier data have therefore been seen; this run is the confirmatory test.

## Design
- 192 paired episodes of the mixed domain: seeds 781 and 782, 96 episodes each (eval_policies.evaluate, `seeds=[781, 782]`).
- Policies, all parameters frozen as selected on training flights (results/recover/tune2.json, results/tune_carousel_pos.json):
  - position-state filter: never probe (reference); dropout dither at the re-selected amplitude (90 deg); dropout dither
    at 120 deg; time-gated carousel (120 deg, T_on = 1 s); two-role rule (position-state tuning).
  - original filter: never probe (for the filter comparison only).
- Output files: results/eval/cf_<name>.json, run by `experiments/exp11_posfilter.py confirm`.

## Endpoints and estimator
- CVaR_0.9 of a per-flight quantity = mean of its 20 largest values among the 192 flights (ceil(0.1 x 192)).
- Primary family A: CVaR_0.9 of the settled drift per flight.
- Primary family B: CVaR_0.9 of the task cost per flight (minus the return).
- Secondary: mean task cost (two-sided); CVaR_alpha of the task cost for alpha in {0, 0.5, 0.75, 0.9, 0.95}
  and the break-even level alpha* (smallest alpha on a 0.01 grid at which the carousel's CVaR_alpha of the task cost
  falls below never probing's), reported descriptively.

## Hypotheses (directional, each carousel against never probing, position-state filter)
- H1: CVaR_0.9 of the settled drift is lower.
- H2: CVaR_0.9 of the task cost is lower.
- H3 (expected from earlier data, not a claim): the mean task cost is not lower.

## Test
Paired bootstrap over flights: 10 000 resamples of the 192 flight indices, the same indices for both policies of a
pair; relative change of CVaR_0.9 with 95% percentile interval; one-sided p = (1 + #resamples with change >= 0) /
(1 + 10 000). Holm correction over the four carousels within each family (A, B) at alpha = 0.05. A hypothesis is
supported for a carousel if its Holm-adjusted p < 0.05.

## Predictions written before the run
- H1 supported for all four carousels, with CVaR_0.9 drift reductions of roughly 20-40%.
- H2 uncertain: the task cost is quadratic in path error, so a single lost flight dominates its tail; on the earlier
  seeds the median cost rose three- to four-fold under probing. Whatever the outcome, it is reported.
- H3: the mean task cost is not lower (as on seeds 779-780).
