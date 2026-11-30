"""Render paper-quality snapshots of the five environments.
Usage: python experiments/render_envs.py [env ...]   (default: all)
Per environment: <env>_chase.png (three-quarter view of the vehicle), <env>_context.png
(wider view along the course), <env>_top.png (top view framed on the flown path), and
<env>_strip_<k>.png (frames across one dither period). The flown path is a line, blue while
optic flow is valid and orange during a dropout; the orange arrow on the vehicle is its
heading; thin dark arrows show the wind at that instant (length proportional to speed)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image
from probe.env import ProbeEnv
from probe.environments import ENVIRONMENTS, scene_kwargs
from probe.mujoco_render import Scene
from probe.baselines import Always

OUT = os.path.join(os.path.dirname(__file__), "..", "figures", "snaps")
os.makedirs(OUT, exist_ok=True)
names = sys.argv[1:] or list(ENVIRONMENTS)
T_FLY = float(os.environ.get("PROBE_RENDER_T", "26"))
BLUE = np.array([0.13, 0.42, 0.80, 1.0])
ORANGE = np.array([0.93, 0.40, 0.18, 1.0])
WIND_RGBA = (0.86, 0.08, 0.10, 1.0)   # thin red arrows


def course_deg(P, i, n=40):
    d = P[i, :2] - P[max(i - n, 0), :2]
    return np.degrees(np.arctan2(d[1], d[0])) if np.linalg.norm(d) > 1e-3 else 0.0


def path_cols(V):
    return np.where(V[:, None], BLUE[None], ORANGE[None])


for name in names:
    t0 = time.time()
    spec = ENVIRONMENTS[name]
    env = ProbeEnv(1, seed=3, rule=Always(A_deg=45, f=0.5), action_mode="rule", environment=name)
    env.reset()
    sim = env.sim
    zones = sim.floor.zones(0)
    wps = sim.wps[0]
    logs = sim.run(T_FLY, A=np.radians(45), omega=2 * np.pi * 0.5, keys=["p_true", "flow_valid", "yaw_true", "w_true"])
    P = logs["p_true"][:, 0, :]; V = logs["flow_valid"][:, 0]; W = logs["w_true"][:, 0, :]
    step = 4
    pts3 = np.c_[P[::step, :2], np.full(len(P[::step]), 1.0)]
    rng = np.random.default_rng(7)
    sk = scene_kwargs(spec, rng, zones, waypoints=wps, trail=min(len(pts3), 900))
    sc = Scene(scene=sk, width=1920, height=1080)
    sc.set_trail(pts3, colors=path_cols(V[::step]), radius=0.007)
    i_end = len(P) - 1
    p_end, q_end = sim.body.p[0].copy(), sim.body.q[0].copy()
    sc.set_pose(p_end, q_end)
    crs = course_deg(P, i_end)
    w_end = W[-1]
    ch = spec.chase
    # chase: three-quarter view from behind and above; wind arrows on a small lattice beyond the vehicle
    az = crs + 180 + ch["az_off"]
    fwd = np.array([np.cos(np.radians(az)), np.sin(np.radians(az))])          # camera viewing direction (horizontal)
    arr = Scene.wind_arrows(w_end, p_end[:2] + 0.35 * fwd, 0.25, n=3, z=p_end[2] + 0.10, scale=0.12 / max(np.linalg.norm(w_end), 0.5), width=0.0013, rgba=WIND_RGBA)
    img = sc.render(lookat=[p_end[0], p_end[1], p_end[2] - 0.03], distance=ch["dist"], azimuth=az, elevation=ch["el"],
                    trail_size=0.004, arrows=arr)
    Image.fromarray(img).save(os.path.join(OUT, f"{name}_chase.png"))
    az = crs + 180 + ch["ctx_az_off"]
    fwd = np.array([np.cos(np.radians(az)), np.sin(np.radians(az))])
    arr = Scene.wind_arrows(w_end, p_end[:2] + 1.2 * fwd, 1.2, n=4, z=1.4, scale=0.65 / max(np.linalg.norm(w_end), 0.5), width=0.008, rgba=WIND_RGBA)
    img = sc.render(lookat=[p_end[0], p_end[1], 0.6], distance=ch["ctx_dist"], azimuth=az, elevation=ch["ctx_el"], trail_size=0.012, arrows=arr)
    Image.fromarray(img).save(os.path.join(OUT, f"{name}_context.png"))
    # top view framed on the flown path (fovy 45 deg: visible height = 0.83 * distance)
    lo, hi = P[:, :2].min(axis=0), P[:, :2].max(axis=0)
    ctr = 0.5 * (lo + hi)
    ext = max(hi[0] - lo[0], (hi[1] - lo[1]) * 16 / 9 * 0.62, 3.0)
    dist = 1.35 * ext / 0.83 + 1.0
    wmag = max(np.linalg.norm(w_end), 0.3)
    arr = Scene.wind_arrows(w_end, ctr, 0.36 * ext, n=4, z=2.0, scale=0.15 * ext / wmag, width=0.0022 * dist, rgba=WIND_RGBA)
    img = sc.render(lookat=[ctr[0], ctr[1], 0.0], distance=dist, azimuth=90, elevation=-89.9,
                    hide_groups=(3,), trail_size=0.0028 * dist, arrows=arr)
    Image.fromarray(img).save(os.path.join(OUT, f"{name}_top.png"))
    # strip across one dither period (2 s) ending at the final pose, fixed camera
    n_fr = 6
    idxs = np.linspace(i_end - 200, i_end, n_fr).astype(int)
    for k, i in enumerate(idxs):
        yaw = logs["yaw_true"][i, 0]
        q = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        p = np.array([P[i, 0], P[i, 1], 1.0])
        sc.set_trail(np.c_[P[:i + 1:step, :2], np.full(len(P[:i + 1:step]), 1.0)], colors=path_cols(V[:i + 1:step]), radius=0.005)
        sc.set_pose(p, q)
        arr = Scene.wind_arrows(W[i], P[i_end, :2], 0.45, n=3, z=1.15, scale=0.14 / max(np.linalg.norm(W[i]), 0.5), width=0.002, rgba=WIND_RGBA)
        img = sc.render(lookat=[P[i_end, 0], P[i_end, 1], 0.95], distance=1.1, azimuth=crs + 180 + 40, elevation=-35,
                        trail_size=0.005, arrows=arr)
        Image.fromarray(img).save(os.path.join(OUT, f"{name}_strip_{k}.png"))
    sc.close()
    print(f"{name:10s} flight {T_FLY:.0f}s: flow valid {V.mean():.2f}, dropouts {sim.drop_count[0]}, drop time {sim.drop_duration[0]:.1f}s, "
          f"drift {sim.drift_total[0]:.2f} m, wind {np.linalg.norm(w_end):.1f} m/s  [{time.time() - t0:.0f}s]", flush=True)
print("done")
