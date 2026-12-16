# PROBE: conditions for beneficial heading probing in GPS-denied nano-quadrotor dead reckoning

Simulation study of active wind sensing by commanded heading oscillation on a
Crazyflie-class vehicle: an information law, a carouselling law and a recoverability
law; a 14-state UKF and its 16-state position-carrying version; priced and gated
probing rules; a constrained (SAC-Lagrangian) residual policy; and five MuJoCo
environments.

## Layout

| Path | Content |
|---|---|
| `probe/params.py` | vehicle, sensor, wind, control and simulation parameters |
| `probe/dynamics.py` | vectorised rigid body with linear rotor drag (numpy, RK4) |
| `probe/mujoco_sim.py` | MuJoCo backend with the same interface, plus the scene MJCF (vehicle, floor, zones, props) |
| `probe/mujoco_render.py` | offscreen renderer for snapshots |
| `probe/sensors.py` | IMU (bias, slow attitude error, bias-absorbing attitude estimate), optic flow with lever arm and dropouts, floor map |
| `probe/wind.py` | mean wind plus Gauss-Markov gusts, direction steps |
| `probe/reference.py` | waypoint paths, smooth carrot, nose-forward heading |
| `probe/controller.py` | geometric controller; dither and lateral-excursion probe signal; tick-rate gated carousel |
| `probe/estimator.py` | 14-state UKF (v, mean wind, gust, k, bias, lever arm, attitude error); 16-state `PosWindUKF` that also carries the position, with `unrecoverable()`; inertial-only baseline |
| `probe/information.py` | closed-form law, exact Fisher information with nuisance velocities, periodic Riccati |
| `probe/sim.py` | closed loop with drift bookkeeping per dropout, including the settled drift 1 s after reacquisition (`estimator="ukf_pos"` selects the position-carrying filter) |
| `probe/env.py` | decision environment (price, value, drift cost, 26-dim belief observation) |
| `probe/baselines.py` | never / always / covariance-threshold / dropout-only dither / diagonal and full-covariance rules / time- and recoverability-gated carousel |
| `probe/tworole.py` | two-role rule (information before a dropout, carouselling during it) and the reference-aware control |
| `probe/stats.py` | paired bootstrap, sign-flip permutation, Holm, two-level bootstrap over seeds, MDE, NEES bounds |
| `probe/rl/sac.py` | SAC-Lagrangian learner and training loop |
| `probe/environments.py` | the five environments: texture fields, wind regimes, path generators, scenery |
| `probe/textures.py` | procedural textures (concrete, asphalt, leaf litter, sand, water, ...) |
| `experiments/` | exp1 (information), exp2 (estimator Monte Carlo), exp3 (map), training, evaluation, motifs, renders, figure scripts |
| `tests/` | simulator acceptance tests, estimator smoke test, MuJoCo cross-check, drift scenarios |
| `results/` | JSON / NPZ result files and logs; `results/tex/` holds LaTeX tables written by the report scripts (not tracked) |
| `figures/` | publication figures (PDF + PNG) and `snaps/` renders |
| `assets/` | render assets for the photoreal scene figures |
| `docs/` | research direction and execution plan written at the start of the project |
| `Manuscript/` | manuscript and supplement as two Overleaf projects, with `tools/build.py` (local only, not tracked) |

## Reproduce

```bash
pip install numpy scipy matplotlib pandas torch mujoco pillow
python tests/test_core.py            # simulator acceptance
python tests/test_mujoco.py          # numpy vs MuJoCo cross-check
python experiments/exp1_information.py
python experiments/exp2_estimator.py
python experiments/exp3_map.py
python experiments/eval_policies.py baselines
python experiments/eval_policies.py inertial
python experiments/eval_policies.py envs
python experiments/train_rl.py --tag res_b075_s0 --mode residual --budget 0.75 --lam 5 --lam-lr 1.0 --epochs 50 --N 48 --seed 0
python experiments/eval_policies.py agent res_b075_s0
python experiments/eval_policies.py agent_envs res_b075_s0
python experiments/motifs.py res_b075_s0
# mechanism of the two roles (single-dropout corridor flights)
python experiments/exp7_mechanism.py
python experiments/exp9_discriminate.py      # carouselling law, drag-only control
python experiments/exp9b_frozen.py           # frozen-states (Schmidt consider) control
python experiments/exp9_analyze.py; python experiments/fig_mechanism.py
# rules selected on training flights (seeds 9000-9001), then evaluated once on held-out episodes
python experiments/tune_dropdither.py
PROBE_TUNE_RULE=carousel python experiments/tune_rule.py
python experiments/eval_rules.py dropdither_tuned   # also: dropdither_sweep, tworole_tuned, envs_dropdither, envs_tworole
PROBE_MAP_V2=1 python experiments/exp3_map.py
# variance-reduced residual learner (paired rollouts, potential shaping)
python experiments/train_rl_v2.py --tag v2_s0 --seed 0
# component ablations of the two-role rule, continuous carouselling, robustness to sigma and k (21 runs, ~45 min on 7 workers)
python experiments/exp10_ablations.py 7
python experiments/exp10_report.py          # tab_ablation.tex, tab_robust.tex, figures main_metrics + ablation
# recovery at reacquisition: position-state filter, gated carousels, settled drift
PROBE_TUNE_EST=ukf_pos python experiments/tune_rule.py    # re-tune the two-role rule for the position-state filter
python experiments/recoverability.py round2                  # select dither amplitude and gates on training flights, evaluate on fresh seeds 779-780
python experiments/exp11_posfilter.py all                    # every policy with both filters: mixed domain, five environments, robustness, learned policies
python experiments/exp11_report.py                           # tab_factorial, tab_stats_pos, tab_envs_pos, tab_robust_pos; figures factorial, where_pays, envs_pos
python experiments/exp11_sensitivity.py                      # without the take-off-dropout flight; fresh-seed replication; typical flight against the tail
python experiments/exp12_recover_validation.py               # filter's predicted against realized recovery on held-out dropouts
python experiments/exp13_recover_mechanism.py                # corridor: filter x dither x dropout length
python experiments/fig_recover.py                            # figure recoverability
python experiments/exp15_crossover.py                        # crossover law against the exact model on an 81-point grid
python experiments/fig_crossover.py                          # figure crossover (also writes results/crossover_figure.json)
python experiments/exp16_theory.py                           # checks of the theorems: anisotropic information law, recoverability floor, long-dropout limit
# risk-sensitive test: protocol fixed in results/prereg_tail.md BEFORE these flights were run
python experiments/exp11_posfilter.py confirm                # 192 new episodes on seeds 781-782
python experiments/exp14_tail.py                             # CVaR analysis: tab_tail.tex, figure tail
python experiments/stats_report.py; python experiments/make_tables.py
python experiments/render_envs.py
python experiments/fig_information.py; python experiments/fig_estimator.py; python experiments/fig_policies.py
python experiments/fig_schematics.py; python experiments/fig_snaps.py

# the optimal carousel (spectral law, heading uncertainty principle, price floor): theory checks
python experiments/exp17_theory.py                           # results/exp17_theory.json
# pre-registered flight test: protocol fixed in results/prereg_carousel.md BEFORE these flights were run
python experiments/exp17_policies.py all 8                   # spin, reciprocating turn, never, 90 deg dither; seeds 777-782, scale factor, shoreline
python experiments/exp17_corridor.py 4                       # corridor by dropout length, plus a 0.5 % gyro scale factor
python experiments/exp17_report.py                           # registered analysis -> results/exp17_summary.json
python experiments/exp17_table.py                            # LaTeX table of the carousel results
python experiments/fig_optimal_carousel.py; python experiments/fig_carousel_flight.py

# strengthening (exploratory): robustness of the new carousels, leakage-free reciprocating turn (+-161 deg), oracle bound, onboard cost
python experiments/exp18_strengthen.py all 9; python experiments/exp18_feasibility.py; python experiments/exp18_report.py
# real flight data: EuRoC MAV (public, doi:10.3929/ethz-b-000690084); only the IMU and ground-truth CSVs are fetched
python experiments/euroc_fetch.py V1_02_medium V1_03_difficult V1_01_easy   # or put the room zips in data/euroc and run euroc_extract_local.py
python experiments/exp19_euroc.py; python experiments/fig_euroc.py; python experiments/exp19_text.py
# real nano-quadrotor flight data: NanoBench (Crazyflie 2.1, BSD-3-Clause) and the IDSIA nano-drone benchmark (Crazyflie 2.1 Brushless)
git clone https://github.com/syediu/nanobench data/nanobench && git -C data/nanobench checkout 934a1ab
# IDSIA: the download commands for data/idsia/{processed,raw} and the pinned commits are in the docstring of exp21_idsia.py
python experiments/exp20_nanobench.py; python experiments/exp21_idsia.py; python experiments/fig_nano_real.py
# crossover at three yaw-rate caps (2, 3, 4 rad/s): hypotheses and exact-model predictions were written to
# results/exp22_crossover_caps_prediction.json BEFORE these flights were run (the committed file is the registration;
# re-running the prediction script reproduces its numbers but overwrites its timestamp). An earlier design, withdrawn
# before any flight, is kept as results/exp22_crossover_caps_prediction_v0_superseded.json
python experiments/exp22_crossover_caps_predict.py         # exact-model predictions and hypotheses H1-H4
python experiments/exp22_crossover_caps.py 10              # 3 caps x 5 dropout lengths x hold/dither, 128 paired flights per cell
python experiments/exp22_report.py; python experiments/fig_crossover_caps.py   # registered analysis (exp22_summary.json); figure crossover_caps
# comparison with related work: each family's principle against the reciprocating turn on the same 192 flights
python experiments/compare_families.py                     # results/compare_families.json
# photoreal renders of the simulated scenes (Blender 4.5 LTS, CC0 Poly Haven assets, Menagerie Crazyflie mesh)
python experiments/render_assets_fetch.py; python experiments/export_scenes.py
blender -b -P experiments/blender_render.py -- <env> 192 1600 900          # per environment: lab warehouse forest urban shoreline
python experiments/fig_photoreal_envs.py; python experiments/fig_architecture.py
```

The manuscript is not part of this repository. Scripts that write LaTeX tables or text (`exp10_report.py`,
`exp11_report.py`, `exp14_tail.py`, `exp17_table.py`, `exp18_report.py`, `exp19_text.py`, `make_tables.py`,
`stats_report.py`) write them to `results/tex/`.

Training runs take hours on a CPU; `results/rl/<tag>/agent.pt` is saved every epoch and any checkpoint can be evaluated.
Every evaluation file records a fingerprint of the simulation core (`code` field); `stats_report.py` warns when compared files differ.
Background queues (`experiments/run_*.sh`) are lock-guarded: on Windows, stopping a shell task can leave its child scripts alive.

## Key modelling facts (each found by a failed validation)

- An IMU-only attitude filter absorbs the accelerometer bias into its tilt; feeding the true attitude to the estimator makes wind and bias falsely separable at constant heading.
- The filter's wind must be a slow mean plus a zero-mean gust: a single Gauss-Markov state shrinks the mean, a single random walk wanders along the k-|w| direction a dither cannot resolve.
- The slow attitude-filter error must be modelled and estimated, otherwise inertial integration over short dropouts is unrealistically good.
- Nominal accelerometer noise 0.5 m/s^2 per 100 Hz sample and drag coefficient 0.3 1/s; both swept. On two real Crazyflies (`exp20_nanobench.py`, `exp21_idsia.py`) the drag coefficient was 0.39-0.46 1/s and the equivalent white noise 0.25-0.57 m/s^2 at 1-4 s averaging; the per-sample residual understates it because the logged accelerometer is low-pass filtered.
- A dither during a dropout helps by carouselling the body-fixed errors in the inertial channel, not by information: the benefit survives freezing the filter's wind and bias states and vanishes without inertial memory; squared drift is linear in the squared mean resultant of the dropout headings. An earlier information-based explanation failed its prediction test and is kept only as a rejected control (`ReferenceAwareRule`).
- If the attitude filter is drag-aware, the wind filter must model the drag coefficient the attitude filter uses, or the probing benefit vanishes.
- The 14-state filter integrates the position outside its state, so the drift a dropout leaves is never corrected. Carrying the position (`PosWindUKF`) halves the drift for every policy and beats every probing rule of the 14-state filter. On top of it a dither during dropouts still pays, but only in dropouts longer than a few seconds and in the tail. A held course keeps a constant body-fixed error recoverable at reacquisition, and a dither erases that signature.
- With recovery, the residual drift splits into a floor q T^3/12 that no heading history beats and a term set by the balance of the heading phasor about the dropout's midpoint. Against a constant body-fixed error a held course is therefore optimal, and so is any heading history symmetric about the midpoint.
- With recovery, a dither pays only in dropouts longer than about 1.4 of its own periods. That crossover hardly depends on the noise levels: it lies at 1.22-1.65 periods over a wide parameter grid. In long dropouts the dither's gain tends to J0(A)^2, the same mean resultant that sets the information law (`probe/recovery_theory.py`, `experiments/exp16_theory.py`).
- At the paper's heading price, probing does not lower the mean task cost. It does lower the tail: a pre-registered test cut the mean of the worst 10% of flights by 55-61% in task cost for the plain dropout dithers. The gated and priced carousels did not pass.
- Before the filter has converged, the reacquisition update can correct in the wrong direction: one held-out flight that starts inside an 18.7 s dropout ends with 16 m of drift without probing, and about 1 m with any carousel.
