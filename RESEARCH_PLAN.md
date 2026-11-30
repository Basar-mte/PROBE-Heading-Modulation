# PROBE research plan (execution version)

Date: 2026-11-13
Scope: theory + simulation + learning study of active anemometry by heading dither for a GPS-denied nano-quadrotor. Hardware experiments (Phase 0 and Phase 1 hardware of PROBE_direction.md) are out of scope for this execution; they are listed as the next step and the manuscript says so explicitly.

Deliverable: one manuscript for a journal that accepts theory + simulation without hardware (target: IEEE Transactions on Aerospace and Electronic Systems, which publishes UAV wind-estimation and estimation-theory work; alternative: Aerospace Science and Technology; decided 2026-11-13 on the user's instruction) plus a reproducible code base, figures, result tables, and an internal review record.

---

## 1. Research questions and claims

| # | Question | Claim to test | Evidence |
|---|---|---|---|
| Q1 | How much wind information does a heading dither buy per unit of noise? | Closed form: Cov(w_hat) = sigma^2 / (N k^2 (1 - rho^2)) I, with rho the mean resultant length of the heading samples; for a sinusoid rho = J0(A), so the small-A law is 2 sigma^2/(N k^2 A^2) and there is a knee at A = 2.405 rad | Derivation; empirical Fisher information from numerical Jacobians of the full nonlinear sensor model (pybounds-style); Monte Carlo of the UKF |
| Q2 | Which manoeuvre identifies which parameter? | Yaw dither at hover: wind direction and k*abs(w) only (k and abs(w) collinear); lateral excursion: k; bias is rejected by any heading change | Fisher information rank and eigen-structure per manoeuvre |
| Q3 | What dither frequency is optimal when the wind drifts? | Periodic Riccati steady state gives the posterior variance as a function of (A, omega, tau_w); with a yaw-rate price the optimum omega scales with 1/tau_w | Exact periodic Kalman recursion vs. the time-averaged-information approximation |
| Q4 | Does a priced probe policy beat fixed rules on a task where wind precision has value? | Lagrangian-SAC residual on the analytic rule reaches a better tracking-error vs. drift Pareto front than never/always/threshold/analytic rule; if not, report that the rule is the contribution | Pareto fronts over the drift budget delta; map of where probing pays |
| Q5 | Do insect-like motifs emerge? | Probe amplitude rises before predicted flow dropouts (event-triggered); learned dither frequency decreases with tau_w; probe size rises with wind non-stationarity | Time series around dropouts; frequency vs. tau_w; amplitude vs. gust intensity |

## 2. System under study

- Vehicle: Crazyflie 2.1 class, m = 0.032 kg, J = diag(1.66e-5, 1.66e-5, 2.93e-5) kg m^2, rotor drag D/m = k per axis, nominal k = 0.30 1/s (unmeasured; swept 0.1 to 0.6), thrust-to-weight 1.9, first-order motor lag 30 ms.
- Sensors: IMU at 100 Hz (bias random walk, vibration noise 0.6 to 1.2 m/s^2 RMS), optic flow (PMW3901 model: body velocity from flow x height, quality-dependent noise, lever arm, dropouts from floor texture and from yaw rate), ToF height.
- Wind: mean vector + first-order Gauss-Markov gusts (sigma_g, tau_w) with optional veer; Dryden option for realism checks; step changes to emulate a swinging fan.
- Estimator: UKF, states [v (2), w (2), k (2), b (2), r (2)], attitude from a standard complementary filter (treated as known with small error), yaw from gyro integration (odometry frame).
- Controller: cascaded position -> tilt -> geometric attitude -> torques, nose-forward heading plus dither, lateral excursions as velocity reference offsets; CBF-style limits on yaw rate and tilt that tighten with uncertainty.
- Task: GPS-denied waypoint navigation at 1 m height with optic-flow dropouts caused by low-texture floor patches; position is dead-reckoned through dropouts with the drag-model airspeed plus the wind estimate; drift stays in the odometry frame and becomes real tracking error.

## 3. Work packages, order of execution, acceptance tests

| WP | Content | Acceptance test |
|---|---|---|
| WP1 | Simulator core: rigid body, drag, wind, sensors, controller (vectorised numpy) | Hover trim; tilt response; accelerometer horizontal equals -k v_air + b exactly in the noise-free case; energy and units check; yaw step and dither tracking |
| WP2 | Theory: information law, two-probe identifiability, periodic Riccati optimal frequency | Empirical Fisher information within 10% of closed form for A <= 60 deg; rank deficiencies as predicted; Riccati curve matches Monte Carlo |
| WP3 | Estimator: UKF; consistency; passive vs. dithered convergence; spectrum | NEES within chi-square bounds; UKF error variance within 1.5x CRLB; convergence time ratio reported |
| WP4 | Task environment, dropout model, hazard, costs, analytic rule, CBF, baselines | Baselines run end to end; cost terms logged; inertial-only baseline shows why the estimate is needed |
| WP5 | RL: Lagrangian SAC residual; ablations; Pareto fronts; map | Learning curves converge; seeds >= 3; constraint satisfied within tolerance; fronts dominate or equal baselines |
| WP6 | Biology figures | Event-triggered amplitude, frequency vs. tau_w, size vs. non-stationarity |
| WP7 | Sim-to-sim cross-check in MuJoCo (single env, same controller, drag as applied force) | Trajectory and accelerometer agreement within stated tolerance |
| WP8 | Publication figures and tables | All target figures 1 to 9 produced from results files |
| WP9 | Manuscript (LaTeX, IEEE), compiled PDF | Problem -> existing work -> gap -> contributions -> method -> results -> ablations -> comparison -> limitations |
| WP10 | Independent reviews (theory, code, manuscript), revision log | Each review answered or fixed |
| WP11 | README, reproducibility, recap | Scripts rerun from clean state |

## 4. Baselines and ablations

Baselines: never probe (Parrot-style passive filter), always probe (fixed A, omega), covariance-threshold gate (AI-KF style), analytic priced rule, implicit dual-control RL (task reward only), inertial-only dead reckoning (no drag model), RL residual (ours), RL from scratch.

Ablations: belief inputs mean-only vs. mean+covariance; hazard inputs removed; residual vs. scratch; flow-penalty strength; drag coefficient k; CBF on/off; constraint budget delta sweep.

## 5. Statistics and validation

- Monte Carlo with >= 200 episodes per cell for estimation studies, >= 100 for policy evaluation, 3 to 5 training seeds.
- Report mean with 95% bootstrap confidence intervals; paired comparisons on identical wind and floor seeds.
- Estimator consistency by NEES/NIS; theory vs. empirical Fisher information by relative error.
- Sensitivity to unmeasured constants (k, flow-yaw penalty) reported as sweeps, not point values.

## 6. Figure list (target)

1. Fisher information per state vs. manoeuvre type (bars) with closed-form overlay.
2. Accelerometer spectrum under dither: wind at omega, bias at DC, lever-arm at 2 omega.
3. Direction error vs. dither amplitude and window (theory curve + Monte Carlo points), with the J0 knee.
4. Convergence time passive vs. dithered.
5. Optimal dither frequency vs. tau_w (Riccati), fly casting rate marked.
6. Pareto fronts tracking error vs. dropout drift for all baselines and the delta sweep.
7. Map of where probing pays over (wind mean, gust intensity, tau_w).
8. Probe amplitude time series around predicted dropouts.
9. Lateral-probe timing vs. k drift.
Plus: system diagram, learning curves, ablation table, sim-to-sim agreement.

## 7. Manuscript structure

1. Introduction: the problem (GPS-denied nano-UAVs lose optic flow, wind makes dead reckoning fail; wind is unobservable to a passive IMU filter at constant heading); existing work (drag-based airspeed, Parrot passive filter, fixed-wing turning manoeuvres, active anemosensing in insects, information-driven RL); the gap (nobody commands the heading to make wind observable on a multirotor, no prospective information law, no priced continuous probe); contributions.
2. Physics and information law.
3. Estimator and probe design.
4. Priced probing: analytic rule and constrained RL.
5. Simulation study: setup, validation, results, ablations, comparison.
6. Emergent motifs and the biological reading.
7. Limitations (simulation only; k and flow-yaw penalty unmeasured) and hardware plan.
8. Conclusion.

## 8. Risks for this execution

| Risk | Mitigation |
|---|---|
| RL residual fails to beat analytic rule | Report honestly; the rule plus the information law remain the contribution |
| CPU-only training too slow | Vectorised environment, short decision horizon, small networks, 3 seeds |
| Unmeasured k and flow penalty | Sweeps; conclusions stated conditional on the measured range |
| Simulation-only credibility | Real Crazyflie parameters from literature, sim-to-sim check, consistency tests, open code |


## 9. Additions requested on 2026-11-13 (mid-execution)

- Physics validation in MuJoCo (sim-to-sim: numpy rigid body vs MuJoCo RK4 free body, same controller and noise seeds; result: 1 mm mean, 3 mm max position difference over 20 s) and MuJoCo renders of the vehicle, floor patches and fan bank as realistic snapshots.
- Figures: no figure numbers inside figures, no overlapping text, one-line legends at the bottom of each figure.
- Paper: overall system architecture figure, flowcharts (estimation loop, decision loop), the complete equation set with verification figures, main metric graphs, comparison graphs, realistic images where useful.
- Venue: no hardware, so IEEE TAES (primary) or Aerospace Science and Technology (alternative).

## 10. Progress log (2026-11-13)

- WP1 done: simulator acceptance (hover trim, 1.5 cm RMS tracking, exact accelerometer-drag identity, dither tracking to 1.7 deg, RK4 vs Heun 4e-5 m).
- WP2 done: information law exact against the Fisher bound for six heading sequences; identifiability per manoeuvre; periodic Riccati (20 to 25 % frequency dependence).
- WP3 done: 14-state UKF consistent (NEES); corridor convergence passive 19 deg vs dither 30 deg 1.5 s; wind-step re-acquisition; k-drift; sensitivity sweeps. Three model corrections recorded in README.
- WP4 done: environment, analytic rule, baselines; mixed-domain evaluation on 192 paired episodes (analytic rule lambda=30: -17 % drift, -16 % path at 19 deg heading price).
- WP5 running: SAC-Lagrangian residual, budgets 0.9/0.75/0.6 m and unconstrained, seeds 0 to 2, from-scratch ablation; observation ablations queued.
- WP6 partly done: motif analysis script and preliminary results (hazard-triggered rule; learned policy probes before turns and after long straights).
- WP7 done: MuJoCo backend cross-check (1 mm mean, 3 mm max over 20 s) and five rendered environments.
- WP8 mostly done: figures in the requested style (no numbers inside, one-row bottom legends).
- WP9 drafted: manuscript compiles (14 pages) with red placeholders for learned-policy results.
- WP10 running: independent theory and code reviews.

## 11. Progress log (2026-11-13, afternoon): rigour pass and the two roles

- Re-ran all baselines on one code version after a path-generator change broke pairing in the urban environment; every evaluation file now carries a core fingerprint (b57535e0bc67) checked by the statistics report.
- WP5 done (first learner): five seeds of the residual and of from-scratch learning. The first residual is dominated by the diagonal rule (+9.9 % drift, Holm p = 0.003); budgets did not trace a front.
- Two roles of the dither (exp7, exp9, exp9b). Before a dropout the dither buys the wind-bias split, which pays only across a turn. During a dropout it carousels the body-fixed errors in the inertial channel: squared drift = c0 + c1 rho_d^2 (R^2 0.89-1.00); freezing the filter's information (Schmidt consider states) keeps the benefit, removing inertial memory removes it. An intermediate information-based explanation failed its prediction test (R^2 0.03) and is kept as a rejected control.
- Decision layer, selected on training flights only (seeds 9000-9001): a dropout-only dither (amplitude 120 deg, the action bound; 138 deg, the first zero of J0, lowers drift further but costs more heading), the two-role rule (CMA-ES over mu, h0, T_d, T_c) and the reference-aware control. Held-out evaluation and the five environments queued (experiments/run_rules_eval.sh), map re-run with all rules queued (experiments/run_map_v2.sh).
- Variance-reduced learner (paired rollouts, potential shaping, fixed drift price) training at five seeds plus two ablations (experiments/run_v2.sh).
- Manuscript: two-role rule, improved learner, mechanism section and figure, map section, generated tables (make_tables.py), architecture and flowcharts updated; abstract to be cut to the IEEE limit of 250 words once the held-out numbers exist.
