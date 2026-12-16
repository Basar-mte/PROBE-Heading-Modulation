# PROBE research direction

## Active anemometry by heading dither for GPS-denied nano-quadrotors in wind

Date: 2026-11-12
Status: proposed direction, after the literature review and the claim checks of the same day
Working project name: PROBE (Priced Residual Observability-Based Excitation)

---

## 1. The direction in one paragraph

Build and prove a quadrotor controller that *deliberately yaws* to measure the wind with nothing but an IMU, a downward optic-flow sensor and a height sensor, and that decides *how much* to yaw by weighing information against cost. The physics is that rotor drag makes the body-frame accelerometer an airspeed sensor, wind is fixed in the world frame while every confounder (accelerometer bias, thrust misalignment) is fixed to the body, and yaw is decoupled from position on a quadrotor. A heading dither therefore turns the IMU into a lock-in wind sensor at almost no tracking cost. The work is staged as two papers: first an estimation paper that establishes the information law and demonstrates it on hardware, then a decision paper that learns a priced probe policy for a task where the wind estimate has real value (GPS-denied navigation through optic-flow dropouts) and tests whether insect-like probing motifs emerge.

---

## 2. Why this direction and not the alternatives

| Alternative | Why not first |
|---|---|
| Go straight to RL in MuJoCo (the original PROBE plan) | The whole result rests on an unmeasured drag coefficient and an unmodelled flow-sensor penalty for yaw. If either is wrong, months of RL work are wasted. The estimation paper retires both risks and is publishable on its own. |
| Lead with the insect comparison | Emergent casting is a figure, not a paper, until the mechanism that makes turning informative is shown on a vehicle. It becomes the headline of paper two. |
| Hovering in wind as the task | A disturbance observer or INDI inner loop rejects gusts without ever estimating wind, so reviewers will ask why wind is estimated at all. Dropout navigation gives the wind estimate explicit value. |
| Add an airflow sensor (FlowDrone style) | Solves the problem by hardware and removes the scientific question. Keep as a fallback only. |

Two facts from the claim checks shape the plan. Parrot's 2012 patent (US 9,488,978) already runs a passive filter with this exact sensor set and state structure, converging in "a few tens of seconds". The Crazyflie firmware has the drag hook in its Kalman core but ships it at zero for every platform except the Flapper. So the passive baseline exists, the hardware hook exists, and nobody has made the vehicle *act* to speed the estimate.

---

## 3. What is established and what is open

| Established (verified) | Open (nobody has done it) |
|---|---|
| Body-frame horizontal accelerometer measures drag, hence airspeed (Martin and Salaün 2010; Bristeau et al. 2011; Mueller et al. 2015; Fuller et al. 2022) | Commanding a heading dither to make wind observable on a multirotor |
| Bias and wind separate because they live in different frames (Parrot patent 2012) | A closed-form, prospective information law for that manoeuvre, validated against pybounds and hardware |
| Heading changes make wind direction observable; large frequent turns are best in shifting wind (van Breugel 2021, 2022; Cellini et al. 2025) | A continuous probe knob with a posted price, instead of a binary probe/no-probe gate |
| Fixed-wing wind estimation needs turning manoeuvres (Cho et al. 2011; Compere et al. 2023) | A task in which the wind estimate has computable value, and a policy that probes more when that value rises |
| RL plus observability metric plus CBF on a small UAV (Giri et al. 2026, gas source) | A quantitative test of whether a learned probe policy reproduces insect motifs: event-triggered turns and a dither rate tied to wind correlation time |
| Drag/mass ratio improves as vehicles shrink (Fuller et al. 2022) | A measured drag coefficient and a measured flow-versus-yaw penalty for a Crazyflie-class vehicle |

---

## 4. Technical core

### 4.1 Measurement model

Body-frame horizontal accelerometer, with ground velocity known from optic flow times height:

```
a_b = -k (v_b - R(psi)^T w) + b + n

k           drag coefficient over mass, per axis, drifts slowly with battery and payload
v_b         body-frame ground velocity, from optic flow x height
w           wind in the world frame, |w| at angle theta
R(psi)^T w  = |w| [cos(theta - psi), sin(theta - psi)], rotates with heading psi
b           accelerometer bias plus thrust misalignment, body-fixed
n           noise, dominated by vibration
```

### 4.2 Two probes, two targets, two timescales

```
Yaw dither:          psi(t) = psi0 + A sin(omega t)
                     wind term gains a component at omega with amplitude k|w|A
                     b and the lever-arm centripetal term stay at DC and 2 omega
                     -> wind direction and k|w|, bias rejected; needed often; nearly free in position

Lateral excursion:   dv_b at frequency omega2  ->  da_b = -k dv_b
                     -> drag coefficient k; needed rarely; costs position and energy
```

### 4.3 Information law (small dither amplitude)

```
var(theta_hat)  ~  2 sigma^2 / (N k^2 A^2 |w|^2)     direction, N samples of noise sigma
var(k_hat)      ~  2 sigma^2 / (N |dv_b|^2)          drag coefficient from a lateral excursion
```

Information grows with wind speed and vanishes in still air, which is physically right. For full rotations the fundamental saturates, so the law gives a knee in amplitude. With wind as a first-order Gauss-Markov process of correlation time tau_w, the steady-state posterior variance under continuous dither is a scalar Riccati equation and can be written in closed form; it sets the optimal dither frequency as a function of tau_w.

Back-of-envelope with k = 0.3 1/s (assumed, to be measured), 2 m/s wind, 30 degree dither, 1 m/s^2 RMS vibration noise, 2 s window at 100 Hz: signal 0.31 m/s^2, demodulated noise 0.10 m/s^2, ratio about 3.

### 4.4 Estimator

Unscented Kalman filter with states: body ground velocity, world wind (Gauss-Markov), drag coefficient per axis, accelerometer bias, flow-sensor lever arm. Measurements: accelerometer via the drag model, optic flow times height, height. Known confounders handled explicitly: lever-arm tangential acceleration at omega (subtracted using gyro-derived yaw acceleration), anisotropic drag (adds a 2 omega term). The lock-in view is the analysis and the dither design; the filter exploits the dither automatically. This is Cellini et al.'s AI-KF idea with an analytic gate instead of a learned one.

### 4.5 Task and value of information

GPS-denied waypoint navigation in turbulence with optic-flow dropouts triggered by low surface quality or long shutter time (both logged by the Crazyflie flow deck; Bitcraze found shutter the better error predictor). During a dropout the vehicle dead-reckons with velocity = airspeed from drag + wind estimate. Position drift variance over a dropout of duration T_d is approximately P_w * T_d^2, so the value of wind precision is explicit and depends on the dropout hazard h(t) estimated from the flow-quality signals.

### 4.6 Probe policy: analytic rule first, learned residual second

```
Analytic rule:   choose A, omega, dv to minimise
                 c_flow(A, omega) + c_energy(A, dv) + c_heading(A) + lambda * h(t) * T_d^2 * P_w(A, omega, dv)

Constrained RL:  min  E[ sum of tracking error + energy + heading penalty ]
                 s.t. E[ drift during dropouts ] <= delta
                 Lagrangian SAC; lambda learned by dual ascent; sweep delta for the Pareto front
```

The RL policy outputs residuals on A, omega and dv on top of the analytic rule. Inputs are the belief: wind mean and covariance, k and bias variances, surface quality, shutter, hazard, tracking error, energy. If the residual does not beat the rule, that is reported; the rule is then the contribution.

### 4.7 Safety envelope

Control-barrier-function filter: yaw-rate limit set by current flow quality, tilt and corridor limits set by wind uncertainty, both tightening as uncertainty grows. Builds on the disturbance-observer CBF of Cheng et al. 2023.

---

## 5. Plan by phase

### Phase 0, feasibility (weeks 1 to 4)

Goal: retire the two physics risks with numbers.

1. Identify k on a Crazyflie 2.x in still air from lateral excursions (accelerometer regression against flow-derived velocity). Repeat at three battery levels and with a 5 g payload.
2. Measure flow-deck drift against yaw *angle* and yaw *rate* separately. A forum report says drift scales with duration, not rate, which is what an off-axis sensor produces (drift = lever arm x total rotation). If confirmed, the yaw price is a calibration error and is compensable.
3. Run pybounds on the MuJoCo Crazyflie model with linear drag, bias and lever arm for hover, yaw dither, lateral excursions and offset turns. Compare Fisher information per state with the closed-form law.

Go/no-go: direction error standard deviation from a 2 s, 30 degree dither at 2 m/s wind at or below 10 degrees on hardware logs, and flow drift under dither compensable to under 5 cm. If k is too small, add a lightweight drag body to the airframe (a design lever Yu et al. 2025 used deliberately) before abandoning the approach.

### Phase 1, estimation paper (months 2 to 5)

"Heading dither as lock-in anemometry for GPS-denied nano-quadrotors."

- Theory: the information law, its saturation, the optimal dither frequency versus tau_w, the two-probe identifiability structure.
- Simulation: estimator alone under von Karman turbulence with shear and veer; compare passive (Parrot-style filter, no commanded yaw), fixed dither, and dither scheduled by the analytic rule.
- Hardware: Crazyflie in a fan bank, Lighthouse for ground truth, estimator fed only IMU + flow + height. Target: converge at least five times faster than the passive filter's "few tens of seconds", and track a fan-direction change within one dither period.
- Release: pybounds model, logs, and a Crazyflie firmware patch that adds the wind state to the stock Kalman core (the drag parameters already exist and default to zero).

### Phase 2, decision paper (months 5 to 10)

"A priced active-sensing policy for wind estimation in flight."

- Environment: MuJoCo with time-varying global wind, rotor drag applied as a body force, flow-sensor model with quality-dependent noise and dropouts, accelerometer bias and vibration, domain randomisation of mass and drag.
- Baselines: never probe, always probe, fixed covariance threshold, analytic rule, implicit dual-control reward (Lawrence and Mesbah), passive wind-aware RL (Al Tasim and Sun style), INDI without wind estimation (GustPilot style, to show the dropout task needs the estimate).
- Results: Pareto fronts across delta; a map of where probing pays across wind mean, gust intensity and correlation time; ablation mean-only versus mean-plus-uncertainty inputs.
- Biology figures: probe amplitude versus dropout hazard (event-triggered, cf. odour-onset saccades in Stupski and van Breugel 2024); learned dither frequency versus tau_w against fly casting near 0.5 Hz; probe size versus wind non-stationarity (van Breugel et al. 2022).
- Sim-to-sim cross-check in RotorPy, whose drag model was calibrated on Crazyflie-class vehicles.

### Phase 3, closed loop on hardware and release (months 10 to 12)

Run the analytic rule and the learned residual on the Crazyflie with a uniform floor patch to force flow dropouts. Release the environment, turbulence generator, sensor models, baselines and logs as a benchmark: "GPS-denied navigation in turbulence with optic flow".

---

## 6. Experiments and figures (target list)

1. Fisher information per state versus manoeuvre type: pybounds bars against the closed-form law.
2. Accelerometer spectrum during dither: wind line at omega, bias at DC, lever-arm term at 2 omega.
3. Direction error versus dither amplitude and window length, theory curve with hardware points.
4. Convergence time: passive versus dithered, simulation and hardware.
5. Optimal dither frequency versus wind correlation time, with the fly's casting rate marked.
6. Pareto front: tracking error versus dropout drift for each baseline and each delta.
7. Map of where probing pays (wind mean x gust intensity x tau_w).
8. Probe amplitude time series around predicted dropouts.
9. Lateral-probe timing: rare, bursty, tied to k drift (battery sag, payload change).

---

## 7. Hardware rig (you can build this)

- Airframe: Crazyflie 2.1 with Flow deck v2 (PMW3901 + VL53L1x) as the baseline. If k proves too small, a custom frame with a light drag body and the flow sensor placed on the yaw axis.
- Ground truth: Lighthouse positioning (two base stations) for position and velocity; a cheap ultrasonic or hot-wire anemometer at the hover point for wind.
- Wind: a bank of three or four box fans with a honeycomb straightener; a servo to swing fan direction for non-stationary tests.
- Floor: textured mat with a uniform patch to force optic-flow dropouts on demand.
- Logging at 100 Hz or more: accelerometer, gyro, flow deltas, surface quality, shutter, height, motor commands, Lighthouse pose, fan setpoint.
- Firmware: enable the existing drag parameters in the Kalman core, add a wind state, expose dither amplitude and frequency as runtime parameters.

---

## 8. Risks and kill criteria

| Risk | Signal | Response |
|---|---|---|
| Drag signal too weak at Crazyflie scale | Phase 0 variance above the go/no-go line | Add a drag body; if still too weak, pivot to motor-speed-based airspeed (Folk 2026) or an airflow sensor |
| Flow degradation under yaw is not compensable | Drift does not scale with lever arm x angle | Move the sensor to the yaw axis; use shorter, smaller dithers; raise flow noise during dither in the filter |
| Passive filter already converges fast enough | Parrot-style baseline under 5 s in your rig | Shift emphasis to non-stationary wind tracking and dropouts, where speed matters most |
| Reward hacking: constant probing or none | Degenerate Pareto front | The constraint formulation bounds this; report the full front, not one point |
| Wind changes faster than omega | Aliasing in demodulated signal | Adapt omega to the estimated tau_w; cap by flow-quality limit |
| Simulation-only credibility for paper two | Reviewer requests | Phase 1 hardware, real sensor-noise models, logged-data validation, sim-to-sim |

---

## 9. Venues and timeline

| When | Deliverable | Venue |
|---|---|---|
| Month 1 | Phase 0 tech note | Internal, becomes paper 1 appendix |
| Month 5 | Paper 1 (estimation, hardware) | IEEE L-CSS with CDC/ACC option, or RA-L |
| Month 10 | Paper 2 (priced active sensing, RL) | RA-L / IROS, or L4DC for the learning-plus-safety angle |
| Month 12 | Biology-facing version of paper 2 | Bioinspiration & Biomimetics or J. R. Soc. Interface |
| Month 12 | Benchmark release | GitHub, with pybounds model and Crazyflie patch |

---

## 10. References

Verified in the 2026-11-12 checks:

- Bristeau, Callou, Vissiere, Petit. The navigation and control technology inside the AR.Drone micro UAV. IFAC World Congress 2011, pp. 1477-1484.
- Callou, Foinet. Method for controlling a multi-rotor rotary-wing drone, with cross wind and accelerometer bias estimation and compensation. US Patent 9,488,978 (priority 2012, Parrot).
- Cellini, Boyacioglu, Lopez, van Breugel. Discovering and exploiting active sensing motifs for estimation. arXiv:2511.08766.
- Cheng, Zhao, Hovakimyan. Safe and efficient RL using disturbance-observer-based control barrier functions. L4DC 2023.
- Cho, Kim, Lee, Kee. Wind estimation and airspeed calibration using a UAV with a single-antenna GPS receiver and pitot tube. IEEE TAES 47(1), 2011.
- Compere et al. Go with the flow: estimating wind using uncrewed aircraft. Drones, 2023.
- Fuller et al. A gyroscope-free visual-inertial flight control and wind sensing system for 10-mg robots. Science Robotics, 2022.
- Giri, Zhao, Huynh, Chen. Information-guided safe RL for autonomous gas source localization using sUAS. arXiv:2609.05569.
- Hattenberger, Bronz, Condomines. Evaluation of drag coefficient for a quadrotor model. Int. J. Micro Air Vehicles, 2023.
- Klenske, Hennig. Dual control for approximate Bayesian reinforcement learning. JMLR 17(127), 2016.
- Lawrence, Mesbah. Why goal-conditioned RL works: relation to dual control. arXiv:2512.06471.
- Martin, Salaun. The true role of accelerometer feedback in quadrotor control. ICRA 2010, pp. 1623-1629.
- Mueller, Hamer, D'Andrea. Fusing ultra-wideband range measurements with accelerometers and rate gyroscopes for quadrocopter state estimation. ICRA 2015.
- Neumann, Bartholmai. Real-time wind estimation on a micro UAV using its IMU. Sensors and Actuators A, 2015.
- Sikkel, de Croon, De Wagter, Chu. A novel online model-based wind estimation approach for quadrotor MAVs using low cost MEMS IMUs. IROS 2016 (ground speed from motion capture).
- Singh, van Breugel, Rao, Brunton. Emergent behaviour and neural dynamics in artificial agents tracking odour plumes. Nature Machine Intelligence 5, 2023.
- Song, Shi, Penicka, Scaramuzza. Learning perception-aware agile flight in cluttered environments. ICRA 2023.
- Stupski, van Breugel. Wind gates olfaction-driven search states in free flight. Current Biology, 2024.
- Tomic et al. Simultaneous contact and aerodynamic force estimation (s-CAFE) for aerial robots. IJRR 2020.
- van Breugel. A nonlinear observability analysis of ambient wind estimation with uncalibrated sensors. CDC 2021.
- van Breugel, Jewell, Houle. Active anemosensing hypothesis. J. R. Soc. Interface 19, 2022.
- Al Tasim, Sun. Wind-aware RL control of a small quadrotor using learned onboard wind estimation. arXiv:2607.01528.
- Bitcraze crazyflie-firmware: kalman_core.c (drag term present), platform_defaults.h (drag defaults zero except Flapper).

Not yet verified, read before citing:

- Lopez, Tung, van Breugel. Upwind detection of ambient wind using biomimetic antenna sensors through active sensing. AIAA AVIATION 2020 (access blocked; confirm whether the vehicle yaws to find upwind).
- Folk. Real time local wind inference for robust autonomous navigation. arXiv:2604.00343 (Crazyflie drag coefficient reported, units unclear).
- Alwalan et al. Wind estimation in UAVs with causal machine learning. 2025 (manoeuvre optimisation for wind-regime classification; check overlap).
- Yu et al. Design and implementation of a high-precision wind-estimation UAV with onboard sensors. Measurement, 2025 (the added drag body idea).
