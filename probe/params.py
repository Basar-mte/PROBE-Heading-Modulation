"""Physical, sensor, wind, control and simulation parameters.

Nominal values are for a Crazyflie 2.1 with a Flow deck v2. Mass and inertia
follow Forster (2015) and the Bitcraze documentation; the drag coefficient k
(rotor drag divided by mass) is NOT measured for this airframe and is swept.
"""
from dataclasses import dataclass


@dataclass
class VehicleParams:
    mass: float = 0.032                      # kg, with flow deck and battery
    J: tuple = (1.66e-5, 1.66e-5, 2.93e-5)   # kg m^2
    k_drag: tuple = (0.30, 0.30, 0.0)        # 1/s, rotor drag / mass per body axis (nominal)
    thrust_max: float = 0.60                 # N  (thrust-to-weight ~ 1.9)
    thrust_min: float = 0.02                 # N
    tau_xy_max: float = 4.0e-3               # N m
    tau_z_max: float = 1.2e-3                # N m
    motor_tau: float = 0.030                 # s, first-order actuator lag
    g: float = 9.81


@dataclass
class SensorParams:
    rate: float = 100.0            # Hz, IMU / flow / estimator tick
    acc_noise: float = 0.5         # m/s^2 RMS per horizontal axis per 100 Hz sample after the firmware's 1 kHz averaging (swept 0.3 to 0.8)
    acc_bias0: float = 0.15        # m/s^2, initial bias std (includes thrust misalignment)
    acc_bias_rw: float = 0.002     # m/s^2 per sqrt(s), bias random walk
    gyro_noise: float = 0.005      # rad/s per sample
    gyro_bias: float = 0.0005      # rad/s, residual constant bias after start-up calibration
    gyro_scale: float = 0.0        # per-axis gyro scale-factor error std (e.g. 0.005 = 0.5 %); 0 disables it and leaves every random stream unchanged
    flow_noise: float = 0.04       # m/s at 1 m height on good texture
    flow_yaw_rate_c: float = 3.0   # rad/s, flow noise grows as sqrt(1 + (wz/c)^2)
    flow_yaw_rate_max: float = 6.0 # rad/s, flow declared invalid above this yaw rate
    flow_quality_th: float = 0.35  # texture quality below which the flow drops out
    flow_lever_arm: tuple = (0.010, 0.0)  # m, sensor offset from the yaw axis in body frame
    squal_noise: float = 0.04      # noise on the reported texture quality
    height_noise: float = 0.01     # m
    attitude_noise: float = 0.0017 # rad, roll/pitch estimate error, white part (0.1 deg)
    att_drag_residual: bool = False   # attitude filter is drag-aware with the calibrated k; absorb the residual (k_true - k_cal) v_air like a bias
    att_drag_modelled: bool = True    # the wind filter knows the attitude filter's k and models the absorbed residual (kinematic drag 2k - k_cal)
    flow_sigma_from_squal: bool = False  # filter derives the flow noise from the reported quality, height and gyro instead of the true value
    att_slow_sigma: float = 0.0087 # rad, slowly varying roll/pitch error of an IMU-only attitude filter (0.5 deg)
    att_slow_tau: float = 5.0      # s, correlation time of the slow attitude error


@dataclass
class WindParams:
    mean_speed: float = 1.5        # m/s
    mean_dir: float = 0.0          # rad, direction the wind blows toward (world frame)
    sigma_g: float = 0.4           # m/s, gust std per axis (first-order Gauss-Markov)
    tau_w: float = 4.0             # s, gust correlation time
    veer_rate: float = 0.0         # rad/sqrt(s), random-walk drift of the mean direction
    step_time: float = -1.0        # s, if > 0 the mean direction jumps by step_angle at this time
    step_angle: float = 0.0        # rad


@dataclass
class ControlParams:
    kp_pos: float = 4.0            # 1/s^2
    kd_pos: float = 3.6            # 1/s
    kp_z: float = 8.0
    kd_z: float = 5.0
    K_R: tuple = (0.015, 0.015, 0.0066)   # N m / rad
    K_w: tuple = (8e-4, 8e-4, 7e-4)       # N m s / rad
    tilt_max: float = 0.45         # rad
    yaw_rate_max: float = 6.0      # rad/s, limit on commanded heading rate
    drag_ff: bool = True           # feed forward the estimated drag force
    ref_tau: float = 0.6           # s, carrot smoothing time constant
    speed: float = 0.7             # m/s cruise speed along the path


@dataclass
class SimParams:
    dt_phys: float = 1.0 / 200.0   # s, physics step
    n_sub: int = 2                 # physics substeps per sensor tick (200 Hz / 100 Hz)
    height: float = 1.0            # m, flight height
    integrator: str = "rk4"
