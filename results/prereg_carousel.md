# Pre-registration: the optimal carousel in flight

Written 2026-11-23 05:10 UTC. At this time, none of the flights below had been simulated: `results/eval/` holds no
`c17_*` file and `results/exp17_corridor.json` does not exist. Code fingerprint b55cb647ed5b.

The only new code is the shaped carousels in `probe/controller.py` (modes 1 and 2) and an optional gyro scale-factor
error in `probe/sensors.py`, which is off by default and drawn from a child generator. Every result of the earlier
policies should therefore reproduce exactly. We check this first (R0) before reading any other result.

Scripts: `experiments/exp17_policies.py` (groups main, fresh, confirm, scale, shore) and
`experiments/exp17_corridor.py`. The model predictions come from `experiments/exp17_theory.py`
(`results/exp17_theory.json`), which was computed before this file was written.

## Theory being tested

Theorem 1 states that among balanced carousels (zero mean heading phasor), the coefficient of a slow error's long-dropout
drift, ⟨|U|²⟩, satisfies ⟨|U|²⟩⟨ψ̇²⟩ ≥ 1. Equality holds only for uniform rotation. A uniform spin at the yaw-rate cap
(4 rad/s) is therefore the best carousel the vehicle can fly.

At equal peak yaw rate, ⟨|U|²⟩r² is:
- 1 for the spin
- 2.08 for the reciprocating full turn as the tracker flies it
- 3.71 for the balanced sinusoid
- 1.67 for the 90° dither, plus a DC leakage of J0² = 0.22, which no other carousel here has

In the exact linear model at the simulator's parameters, with the vehicle's own tracker generating the headings, the
residual after the reacquisition update relative to holding the course is:

| dropout | 90° dither | spin | recip |
|---|---|---|---|
| 1.9 s | 1.11 | 1.09 | 0.92 |
| 3.8 s | 0.90 | 0.65 | 1.01 |
| 5.8 s | 0.64 | 0.45 | 0.50 |
| 8.5 s | 0.52 | 0.30 | 0.38 |

Model crossovers with holding the course: dither 3.1 s, spin 2.1 s, recip 3.9 s (recip oscillates around one before
that). The earlier corridor experiment found the filter's measured dither effects to be about half the model's (its
drag channel bounds the long-dropout error). We therefore predict signs and orderings, not magnitudes.

The gyro scale factor matters because a spin of duration T leaves a heading error s·r·T. For s = 0.5 % and T = 5.8 s,
that is 0.12 rad (6.6°) at 1σ, against none on average for the dither and the reciprocating turn.

## Hypotheses

All flights use the position-state filter. "Lower" means a lower mean of the stated endpoint on paired flights.

**R0 (reproduction, not a hypothesis).**
- `c17_main_never` and `c17_main_dither` should reproduce `results/eval/pos_never.json` and
  `results/eval/pos_dropdither_sel.json` episode by episode in `drift_settled`.
- `c17_confirm_*` should reproduce `cf_pos_never` and `cf_pos_dropdither_sel`.
- The corridor cells hold and dither should reproduce exp13's ukf_pos cells.

If any of these fails, the code change altered the simulation and every result below is reported as compromised.

**Corridor family (64 paired flights per cell; endpoint: settled drift).**
- C1. The spin lowers settled drift against holding the course at 5.8 s and at 8.5 s.
  - At 1.9 s we predict no reduction.
  - We also predict reductions at 3.8 s, but there the test is secondary.
- C2. The spin lowers settled drift against the 90° dither at 5.8 s and at 8.5 s.
- C3. The reciprocating turn lowers settled drift against the 90° dither at 5.8 s and at 8.5 s. The model margin is
  small (0.50 against 0.64 and 0.38 against 0.52), so we rate C3 as uncertain.
- C4 (gyro scale factor 0.5 %, 5.8 s). The spin's mean end-of-flight position error rises, relative to the same
  flights without the scale error, by more than the reciprocating turn's and more than the dither's.

**Mixed-domain family (endpoint: settled drift per flight).**
- Primary analysis: seeds 777–782 pooled, 576 paired flights.
- Secondary analysis: each 192-flight set separately, as a replication.
- M1. The spin is lower than never probing.
- M2. The spin is lower than the 90° dither. This is the new claim, and our prediction is confident in sign only.
- M3. The reciprocating turn is lower than never probing.
- M4 (two-sided, no directional prediction). Reciprocating turn against the dither. Many dropouts in this domain are
  shorter than 3 s, where the model gives the recip no edge.

**Price and tail (pooled 576 flights).**
- P1. The RMS heading deviation is higher for the spin and the recip than for the dither.
- P2 (two-sided). Mean task cost: spin against never probing. We expect no significant decrease.
- P3. The CVaR₀.₉ of the task cost is lower for the spin than for never probing.

**Gyro scale factor (group scale, seeds 777–778, s = 0.5 %, paired flight by flight with group main).**
- S1. The spin's path RMS error rises more, relative to group main, than the dither's and more than the recip's.

**Shoreline (seeds 777–778; long dropouts over water).**
- L1. The spin is lower in settled drift than the 90° dither.

## Analysis

The statistics are those of the paper:
- paired bootstrap (10 000 resamples) of the difference and of the ratio of means
- sign-flip permutation test, one-sided where a direction is predicted, two-sided otherwise
- Holm correction within each family: corridor {C1 5.8, C1 8.5, C2 5.8, C2 8.5, C3 5.8, C3 8.5}; mixed {M1, M2, M3};
  price/tail {P1 spin, P1 recip, P3}; C4, S1 and L1 tested alone
- CVaR₀.₉ is the mean of the worst 10 % of flights, bootstrapped over flights

A hypothesis is supported if its Holm-adjusted p < 0.05. Every hypothesis is reported, whether supported or not. No
parameter of the spin or the reciprocating turn is tuned: both run at the vehicle's yaw-rate cap (4 rad/s) and
acceleration cap (20 rad/s²). Nothing will be re-run with different settings after the results are seen. Any further
analysis is labelled exploratory.
