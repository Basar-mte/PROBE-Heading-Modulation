"""Information theory of heading dither as lock-in anemometry.

Measurement model per sample n (horizontal, body frame), heading psi_n,
body ground velocity v_n, yaw rate omega_n:

    acc_n  = -k (.) (v_n - R(psi_n)^T w) + b + e_a,     e_a ~ N(0, sa^2 I)
    flow_n =  v_n + omega_n [-r_y, r_x]       + e_f,     e_f ~ N(0, sf^2 I)

Unknown parameters theta = (w_x, w_y, b_x, b_y, k_x, k_y, r_x, r_y); the
body velocities v_n are nuisance parameters, one pair per sample. The
Fisher information for theta is the Schur complement of the joint
information, which is exact for this Gaussian model and local (evaluated at
the true parameters).

Closed form (k and v known, k isotropic):
    Cov(w_hat) = sa^2 / (N k^2 (1 - rho^2)) I_2,
    rho = |mean_n exp(i psi_n)|  (mean resultant length of the headings).
For a sinusoidal dither psi = psi0 + A sin(omega t) sampled over whole
periods, rho = J0(A); for small A, 1 - J0(A)^2 ~ A^2/2, giving the small
amplitude law 2 sa^2 / (N k^2 A^2). With noisy v (flow noise sf), sa^2 is
replaced by sa^2 + k^2 sf^2.
"""
import numpy as np
from scipy.special import j0, j1, jv

PARAM_NAMES = ["w_x", "w_y", "b_x", "b_y", "k_x", "k_y", "r_x", "r_y"]


def rho_from_headings(psi):
    return np.abs(np.mean(np.exp(1j * np.asarray(psi))))


def rho_sinusoid(A):
    return np.abs(j0(A))


def closed_form_wind_var(N, k, sigma_a, rho, sigma_f=0.0):
    """Variance of each wind component (m/s)^2 for N samples, closed form."""
    s2 = sigma_a ** 2 + k ** 2 * sigma_f ** 2
    return s2 / (N * k ** 2 * np.maximum(1.0 - rho ** 2, 1e-300))


def small_A_wind_var(N, k, sigma_a, A, sigma_f=0.0):
    s2 = sigma_a ** 2 + k ** 2 * sigma_f ** 2
    return 2.0 * s2 / (N * k ** 2 * A ** 2)


def direction_var_from_wind_cov(P, w):
    """Variance of the wind direction given wind covariance and wind vector."""
    wn = np.linalg.norm(w)
    u_perp = np.array([-w[1], w[0]]) / wn
    return u_perp @ P @ u_perp / wn ** 2


def speed_var_from_wind_cov(P, w):
    u = w / np.linalg.norm(w)
    return u @ P @ u


def fisher_information(psi, v_b, om_z, k, w, b, r, sigma_a, sigma_f, flow_valid=None, nuisance=True):
    """Exact local Fisher information for theta given a trajectory.

    psi, om_z: (T,); v_b: (T, 2) true body ground velocity; k, w, b, r: (2,)
    sigma_f may be a scalar or (T,). Returns F (8, 8).
    """
    T = len(psi)
    k = np.asarray(k, float)
    w = np.asarray(w, float)
    sigma_f = np.broadcast_to(np.asarray(sigma_f, float), (T,))
    if flow_valid is None:
        flow_valid = np.ones(T, dtype=bool)
    c, s = np.cos(psi), np.sin(psi)
    F = np.zeros((8, 8))
    for n in range(T):
        if not flow_valid[n]:
            continue  # without flow the sample's v_n absorbs all information (local analysis)
        RT = np.array([[c[n], s[n]], [-s[n], c[n]]])          # R(psi)^T
        v_air = v_b[n] - RT @ w
        # acc = -k(.)v_air + b
        Ha = np.zeros((2, 8))
        Ha[:, 0:2] = np.diag(k) @ RT                          # d acc / d w
        Ha[:, 2:4] = np.eye(2)                                # d acc / d b
        Ha[:, 4:6] = -np.diag(v_air)                          # d acc / d k
        # flow = v + om [-r_y, r_x]
        Hf = np.zeros((2, 8))
        Hf[0, 7] = -om_z[n]                                   # d flow_x / d r_y
        Hf[1, 6] = om_z[n]                                    # d flow_y / d r_x
        Sa_inv = np.eye(2) / sigma_a ** 2
        Sf_inv = np.eye(2) / sigma_f[n] ** 2
        if nuisance:
            Hv_a = -np.diag(k)                                # d acc / d v
            Hv_f = np.eye(2)                                  # d flow / d v
            Ivv = Hv_a.T @ Sa_inv @ Hv_a + Hv_f.T @ Sf_inv @ Hv_f
            Itv = Ha.T @ Sa_inv @ Hv_a + Hf.T @ Sf_inv @ Hv_f
            Itt = Ha.T @ Sa_inv @ Ha + Hf.T @ Sf_inv @ Hf
            F += Itt - Itv @ np.linalg.solve(Ivv, Itv.T)
        else:
            F += Ha.T @ Sa_inv @ Ha + Hf.T @ Sf_inv @ Hf
    return F


def crlb(F, idx=None, prior_var=None):
    """Pseudo-inverse CRLB; optional diagonal prior to regularise unobservable directions."""
    if prior_var is not None:
        F = F + np.diag(1.0 / np.asarray(prior_var))
    if idx is None:
        return np.linalg.pinv(F)
    return np.linalg.pinv(F)[np.ix_(idx, idx)]


def manoeuvre(name, T=4.0, dt=0.01, A=np.radians(30), omega=2 * np.pi * 0.5, dv=0.3, omega2=2 * np.pi * 0.5,
              speed=0.7, turn_rate=0.5, psi0=0.0):
    """Analytic heading / body-velocity / yaw-rate trajectories for the canonical manoeuvres."""
    t = np.arange(0, T, dt)
    n = len(t)
    if name == "hover":
        psi = np.full(n, psi0); v = np.zeros((n, 2)); om = np.zeros(n)
    elif name == "straight":
        psi = np.full(n, psi0); v = np.tile([speed, 0.0], (n, 1)); om = np.zeros(n)
    elif name == "dither":
        psi = psi0 + A * np.sin(omega * t); v = np.zeros((n, 2)); om = A * omega * np.cos(omega * t)
    elif name == "dither_moving":
        psi = psi0 + A * np.sin(omega * t); om = A * omega * np.cos(omega * t)
        # ground velocity along the mean course, expressed in the (dithering) body frame
        vw = np.array([speed * np.cos(psi0), speed * np.sin(psi0)])
        v = np.stack([np.cos(psi) * vw[0] + np.sin(psi) * vw[1], -np.sin(psi) * vw[0] + np.cos(psi) * vw[1]], axis=1)
    elif name == "lateral":
        psi = np.full(n, psi0); v = np.stack([np.zeros(n), dv * np.sin(omega2 * t)], axis=1); om = np.zeros(n)
    elif name == "rotation":
        psi = psi0 + turn_rate * t; v = np.zeros((n, 2)); om = np.full(n, turn_rate)
    elif name == "offset_turn":   # forward flight on a circle, nose forward
        psi = psi0 + turn_rate * t; v = np.tile([speed, 0.0], (n, 1)); om = np.full(n, turn_rate)
    elif name == "dither+lateral":
        psi = psi0 + A * np.sin(omega * t); om = A * omega * np.cos(omega * t)
        v = np.stack([np.zeros(n), dv * np.sin(omega2 * t)], axis=1)
    else:
        raise ValueError(name)
    return t, psi, v, om


# ---------------------------------------------------------------- Riccati analysis

def periodic_riccati_wind_var(A, omega, tau_w, sigma_w, k, sigma_eff, dt=0.01, bias_rw=0.0,
                              n_periods_settle=60, psi0=0.0):
    """Exact discrete Kalman covariance recursion for x = (w, b) under a
    sinusoidal dither, iterated to the periodic steady state. Returns the
    time-averaged posterior variance of one wind component and the full
    time-averaged P. The wind is first-order Gauss-Markov (tau_w, sigma_w),
    the bias a random walk (bias_rw per sqrt(s)); the sufficient statistic
    y_n = acc_n + k flow_n has noise sigma_eff^2 = sa^2 + k^2 sf^2."""
    a = np.exp(-dt / tau_w)
    Phi = np.diag([a, a, 1.0, 1.0])
    Q = np.diag([sigma_w ** 2 * (1 - a * a)] * 2 + [bias_rw ** 2 * dt] * 2)
    Rm = np.eye(2) * sigma_eff ** 2
    P = np.diag([sigma_w ** 2 * 4, sigma_w ** 2 * 4, 0.04, 0.04])
    period = 2 * np.pi / omega if omega > 0 else 1.0
    steps_per_period = max(int(round(period / dt)), 1)
    n_total = steps_per_period * n_periods_settle
    Pw_acc = 0.0
    P_acc = np.zeros((4, 4))
    cnt = 0
    for n in range(n_total):
        t = n * dt
        psi = psi0 + A * np.sin(omega * t)
        c, s = np.cos(psi), np.sin(psi)
        H = np.zeros((2, 4))
        H[:, 0:2] = k * np.array([[c, s], [-s, c]])
        H[:, 2:4] = np.eye(2)
        # predict
        P = Phi @ P @ Phi.T + Q
        # update
        S = H @ P @ H.T + Rm
        K = P @ H.T @ np.linalg.inv(S)
        P = (np.eye(4) - K @ H) @ P
        P = 0.5 * (P + P.T)
        if n >= n_total - steps_per_period * 5:
            Pw_acc += 0.5 * (P[0, 0] + P[1, 1])
            P_acc += P
            cnt += 1
    return Pw_acc / cnt, P_acc / cnt


def averaged_riccati_wind_var(A, tau_w, sigma_w, k, sigma_eff, dt=0.01):
    """Closed-form steady state of the scalar continuous Riccati equation with
    the time-averaged information rate r = k^2 (1 - J0(A)^2) / (sigma_eff^2 dt)."""
    r = k ** 2 * (1 - j0(A) ** 2) / (sigma_eff ** 2 * dt)
    q = 2 * sigma_w ** 2 / tau_w
    # 0 = -2P/tau + q - r P^2
    return (-1.0 / tau_w + np.sqrt(1.0 / tau_w ** 2 + r * q)) / r


def bessel_harmonics(A, nmax=4):
    """Amplitudes of the harmonics of cos(theta - psi0 - A sin(omega t)) relative to |w| k."""
    return {n: 2 * jv(n, A) if n > 0 else j0(A) for n in range(nmax + 1)}


def periodic_riccati_wind_var_mg(A, omega, tau_w, sigma_g, k, sigma_eff, dt=0.01, wm_rw=0.02, bias_rw=2e-3,
                                 n_periods_settle=60, psi0=0.0, P0_wm=4.0, P0_b=0.04, settle_time=None):
    """Exact discrete Kalman covariance recursion for x = (wm, g, b): slow
    mean wind (random walk wm_rw per sqrt(s)), zero-mean Gauss-Markov gust
    (tau_w, sigma_g) and bias random walk, under a sinusoidal dither.
    Returns the time-averaged posterior variance of one component of the
    total wind w = wm + g at the periodic steady state."""
    a = np.exp(-dt / tau_w)
    Phi = np.diag([1.0, 1.0, a, a, 1.0, 1.0])
    Q = np.diag([wm_rw ** 2 * dt] * 2 + [sigma_g ** 2 * (1 - a * a)] * 2 + [bias_rw ** 2 * dt] * 2)
    Rm = np.eye(2) * sigma_eff ** 2
    P = np.diag([P0_wm] * 2 + [sigma_g ** 2] * 2 + [P0_b] * 2)
    period = 2 * np.pi / omega if omega > 0 else 1.0
    steps_per_period = max(int(round(period / dt)), 1)
    n_total = steps_per_period * n_periods_settle
    if settle_time is not None:
        n_total = max(n_total, (int(np.ceil(settle_time / period)) + 5) * steps_per_period)
    acc = 0.0
    cnt = 0
    I6 = np.eye(6)
    for n in range(n_total):
        t = n * dt
        psi = psi0 + A * np.sin(omega * t)
        c, s_ = np.cos(psi), np.sin(psi)
        H = np.zeros((2, 6))
        kRT = k * np.array([[c, s_], [-s_, c]])
        H[:, 0:2] = kRT
        H[:, 2:4] = kRT
        H[:, 4:6] = np.eye(2)
        P = Phi @ P @ Phi.T + Q
        S = H @ P @ H.T + Rm
        K = P @ H.T @ np.linalg.inv(S)
        P = (I6 - K @ H) @ P
        P = 0.5 * (P + P.T)
        if n >= n_total - steps_per_period * 5:
            acc += 0.5 * (P[0, 0] + P[1, 1] + P[2, 2] + P[3, 3] + 2 * (P[0, 2] + P[1, 3]))
            cnt += 1
    return acc / cnt


def averaged_riccati_wind_var_mg(A, tau_w, sigma_g, k, sigma_eff, dt=0.01, wm_rw=0.02):
    """Time-averaged-information approximation for the mean + gust model:
    mean wind random walk steady state sqrt(q_m / r) plus the Gauss-Markov
    gust steady state, with information rate r = k^2 (1 - J0(A)^2) / (sigma_eff^2 dt)."""
    r = k ** 2 * (1 - j0(A) ** 2) / (sigma_eff ** 2 * dt)
    P_m = np.sqrt(wm_rw ** 2 / r)
    q = 2 * sigma_g ** 2 / tau_w
    P_g = (-1.0 / tau_w + np.sqrt(1.0 / tau_w ** 2 + r * q)) / r
    return P_m + P_g
