"""Recovery at reacquisition against carouselling: exact residual and closed-form crossover.

Model (complex planar notation, per-axis variances). During a dropout of length T the velocity error obeys
    d(dv)/dt = u(t) beta(t) + w(t),   u = exp(i psi),   beta = b + e(t)  (body-fixed),   w white, intensity q,
with b constant (per-axis variance sb^2) and e a first-order Gauss-Markov error (stationary std se, correlation time
tau, onset std se0). When the flow returns, the velocity error dv(T) is revealed and the minimum-variance correction
leaves the position residual  V = Var dp - |Cov(dp, dv)|^2 / Var dv  (Proposition 2).

Centred form (Proposition 2 and Corollary 1 of the manuscript; residual_centroid, checked in exp16_theory.py):
    V = q T^3/12 + sb^2 q T |mu|^2 / (sb^2 |m1|^2 + q T),   mu = int_0^T (T/2 - t) u dt,
a floor no heading history beats against a constant error, reached iff the heading phasor is balanced (mu = 0).

Crossover law (Corollary 2 of the manuscript; checked in experiments/exp15_crossover.py; long-dropout limit
ratio -> J0(A)^2 in exp16_theory.py). If the slow error dominates
(white noise and onset uncertainty small, T << tau), e(t) - e(0) is a Wiener process of intensity qe = 2 se^2/tau,
and substituting t = s/w makes every moment qe w^-5 times a function of A and wT alone. The ratio of the residuals after
dithering and after holding the course is therefore a universal function of (A, wT), and the dropout length beyond
which a dither pays is a fixed number of its own periods,
    T* = kappa(A) 2 pi / w,     at the yaw-rate limit (w = rate/A)   T* = 2 pi kappa(A) A / rate,
with kappa(A) = 1.15 to 1.33 for A = 30 to 135 deg (results/exp15_kappa_limit.json). White noise and onset uncertainty
move kappa to 1.22-1.65 over an 81-point grid of q, se and tau (median 1.38).

Moment approximations (kept for reference; their white-noise-based crossover estimate T_star below did NOT reproduce
the exact crossover's parameter dependence, see exp15). Over a dropout short against tau, e(t) ~ e(0) + W(t) with W a Wiener process of intensity
qe = 2 se^2 / tau, and the constant part c = b + e(0) has variance sc^2 = sb^2 + se0^2. A sinusoidal dither
psi = A sin(w t) is replaced, for the slowly varying error, by its mean resultant rho = |J0(A)|; its harmonics enter
only through the exact moments m1 = int u, m2 = int (T - t) u (Bessel series). Every moment is then explicit:
    hold:   Vv = sc^2 T^2      + qe T^3/3      + q T,   Vp = sc^2 T^4/4    + qe T^5/20      + q T^3/3,
            C  = sc^2 T^3/2    + qe T^4/8      + q T^2/2
    dither: Vv = sc^2 |m1|^2   + rho^2 qe T^3/3 + q T,  Vp = sc^2 |m2|^2   + rho^2 qe T^5/20 + q T^3/3,
            C  = sc^2 m2 m1*   + rho^2 qe T^4/8 + q T^2/2
For a large onset uncertainty (sc -> infinity) and averaged over the dither's end phase,
    V_hold = q T^3/12 + qe T^5/120,
    V_dith = q T^3/12 + rho^2 qe T^5/120 + D2 (q T + rho^2 qe T^3/3),   D2 = G(A) / (rho^2 w^2),
    G(A)   = (sum_{n odd} J_n(A)/n)^2 + 1/2 sum_{n>=1} J_n(A)^2/n^2,
so the dither pays beyond the crossover length
    T*^2 = [ b + sqrt(b^2 + 4 a c) ] / (2 a),   a = (1 - rho^2) qe/120,  b = D2 rho^2 qe/3,  c = D2 q,
and, when the white-noise penalty dominates, T* ~ (60 G q tau / ((1 - rho^2) rho^2 w^2 se^2))^(1/4).
"""
import numpy as np
from scipy.special import jv


def omega_max(A, rate=4.0, acc=20.0, cap=np.pi):
    """Fastest dither frequency (rad/s) within the yaw-rate and yaw-acceleration caps for amplitude A (rad)."""
    A = max(float(A), 1e-9)
    return min(cap, rate / A, np.sqrt(acc / A))


def G_harm(A, nmax=40):
    n = np.arange(1, nmax + 1)
    Jn = jv(n, A)
    odd = n % 2 == 1
    return float(np.sum(Jn[odd] / n[odd]) ** 2 + 0.5 * np.sum(Jn ** 2 / n ** 2))


def moments(T, A, om, nmax=40):
    """Exact m1 = int_0^T u dt and m2 = int_0^T (T - t) u dt for u = exp(i A sin(om t)) (Jacobi-Anger series)."""
    m1 = jv(0, A) * T + 0j
    m2 = jv(0, A) * T * T / 2 + 0j
    for n in range(1, nmax + 1):
        for k in (n, -n):
            Jk = jv(k, A)
            if abs(Jk) < 1e-16:
                continue
            s = 1j * k * om
            e = np.exp(s * T)
            m1 += Jk * (e - 1) / s
            m2 += Jk * (e - 1 - s * T) / s ** 2
    return m1, m2


def residual_exact(T, psi, sb, se, se0, tau, q, dt=0.02):
    """Per-axis position variance at reacquisition after (V) and before (Vp) the correction; numerical quadrature of
    the Gauss-Markov kernel (the reference against which the closed forms are checked)."""
    n = max(int(round(T / dt)), 2)
    t = (np.arange(n) + 0.5) * (T / n)
    h = T / n
    u = np.exp(1j * psi(t))
    a = np.exp(-1.0 / tau)
    ti, tj = np.meshgrid(t, t, indexing="ij")
    C = sb ** 2 + se0 ** 2 * a ** (ti + tj) + se ** 2 * (a ** np.abs(ti - tj) - a ** (ti + tj))
    wv, wp = np.full(n, h), (T - t) * h
    Vp = np.real((wp * u) @ C @ np.conj(wp * u)) + q * T ** 3 / 3
    Vv = np.real((wv * u) @ C @ np.conj(wv * u)) + q * T
    Cpv = (wp * u) @ C @ np.conj(wv * u) + q * T ** 2 / 2
    return float(Vp - abs(Cpv) ** 2 / Vv), float(Vp)


def residual_centroid(T, m1, m2, sb, q):
    """Proposition 2 in centred form (constant body-fixed error, white noise q):
        V = q T^3/12 + sb^2 q T |mu|^2 / (sb^2 |m1|^2 + q T),   mu = int_0^T (T/2 - t) u dt = m2 - T m1 / 2.
    q T^3/12 is a floor for every heading history; it is reached iff mu = 0 (held course, or any history symmetric
    about the dropout's midpoint)."""
    mu = m2 - T / 2 * m1
    return float(q * T ** 3 / 12 + sb ** 2 * q * T * abs(mu) ** 2 / (sb ** 2 * abs(m1) ** 2 + q * T))


def wiener_residual(x, A, n_per=200, pre=False):
    """Slow-error (Wiener) residual for qe = 1, w = 1 after the heading A sin(t) over a dropout 0..x, through the
    kernels F1(s) = int_s^x u dt, F2(s) = int_s^x (x - t) u dt. Hold (A = 0): x^5/320 after, x^5/20 before (pre=True).
    Long dropouts: ratio to the hold -> J0(A)^2 + (10 J0 / x) sum_{n even} J_n sin(n x)/n + O(x^-2)."""
    n = max(int(x * n_per), 2000)
    t = np.linspace(0.0, x, n + 1)
    u = np.exp(1j * A * np.sin(t))
    h = t[1] - t[0]

    def rcum(f):
        c = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2 * h)])
        return c[-1] - c

    F1, F2 = rcum(u), rcum((x - t) * u)
    Vp = np.trapezoid(np.abs(F2) ** 2, t)
    if pre:
        return float(Vp)
    Vv = np.trapezoid(np.abs(F1) ** 2, t)
    C = np.trapezoid(F2 * np.conj(F1), t)
    return float(Vp - abs(C) ** 2 / Vv)


def wiener_ratio_expansion(x, A, nmax=40):
    """Two-term long-dropout expansion of the slow-error residual ratio, dither over hold."""
    J0 = jv(0, A)
    s = sum(jv(n, A) * np.sin(n * x) / n for n in range(2, nmax + 1, 2))
    return float(J0 ** 2 + 10 * J0 * s / x)


def information_eigs(psi, kx, ky, sigma=1.0):
    """Proposition 1(b): eigenvalues of the wind information with the bias eliminated, anisotropic drag,
    (N/sigma^2) [kbar^2 (1 - |z1|^2) -+ |delta| |z2 - z1^2|],  z_j = mean exp(i j psi)."""
    psi = np.asarray(psi, float)
    N = len(psi)
    z1, z2 = np.mean(np.exp(1j * psi)), np.mean(np.exp(2j * psi))
    kb2, dl = (kx ** 2 + ky ** 2) / 2, (kx ** 2 - ky ** 2) / 2
    base, split = kb2 * (1 - abs(z1) ** 2), abs(dl) * abs(z2 - z1 ** 2)
    return N / sigma ** 2 * (base - split), N / sigma ** 2 * (base + split)


def residual_closed(T, A, om, sc, se, tau, q):
    """Closed-form residual (hold if A == 0); see the module docstring."""
    qe = 2 * se ** 2 / tau
    if A == 0:
        m1, m2, r2 = T + 0j, T * T / 2 + 0j, 1.0
    else:
        m1, m2 = moments(T, A, om)
        r2 = jv(0, A) ** 2
    Vv = sc ** 2 * abs(m1) ** 2 + r2 * qe * T ** 3 / 3 + q * T
    Vp = sc ** 2 * abs(m2) ** 2 + r2 * qe * T ** 5 / 20 + q * T ** 3 / 3
    Cpv = sc ** 2 * m2 * np.conj(m1) + r2 * qe * T ** 4 / 8 + q * T ** 2 / 2
    return float(Vp - abs(Cpv) ** 2 / Vv)


def T_star(A, om, se, tau, q):
    """Explicit crossover length (large onset uncertainty, averaged over the dither's end phase)."""
    qe = 2 * se ** 2 / tau
    rho2 = jv(0, A) ** 2
    D2 = G_harm(A) / (rho2 * om ** 2)
    a, b, c = (1 - rho2) * qe / 120, D2 * rho2 * qe / 3, D2 * q
    return float(np.sqrt((b + np.sqrt(b * b + 4 * a * c)) / (2 * a)))


def T_star_lead(A, om, se, tau, q):
    """Leading-order crossover when the white-noise penalty dominates."""
    rho2 = jv(0, A) ** 2
    return float((60 * G_harm(A) * q * tau / ((1 - rho2) * rho2 * om ** 2 * se ** 2)) ** 0.25)


def crossover(f_hold, f_dith, T_grid, period):
    """First dropout length beyond which the dither's residual, averaged over one dither period, stays below the
    held course's. f_hold, f_dith: arrays on T_grid."""
    T_grid = np.asarray(T_grid)
    dT = T_grid[1] - T_grid[0]
    w = max(int(round(period / dT)), 1)
    r = np.asarray(f_dith) / np.asarray(f_hold)
    rs = np.convolve(r, np.ones(w) / w, mode="same")
    ok = rs < 1.0
    for i in range(len(T_grid) - w // 2 - 1, -1, -1):
        if not ok[i]:
            return float(T_grid[i + 1]) if i + 1 < len(T_grid) else float("nan")
    return float(T_grid[0])
