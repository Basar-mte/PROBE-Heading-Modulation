"""Export the simulated scenes for photoreal rendering: the same flights as experiments/render_envs.py (seed 3, 45 deg
dither, 26 s), and for each environment every scenery geom of the MuJoCo model (type, size, world pose, colour,
material), the flown path with its flow-valid flags, the final vehicle pose, the wind and the three camera views.
Writes results/render_scenes/<env>.json. Usage: python experiments/export_scenes.py [env ...]"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import mujoco
from probe.env import ProbeEnv
from probe.environments import ENVIRONMENTS, scene_kwargs
from probe.mujoco_render import Scene
from probe.baselines import Always

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "render_scenes")
os.makedirs(OUT, exist_ok=True)
T_FLY = 26.0
GT = {0: "plane", 2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box", 7: "mesh"}


def course_deg(P, i, n=40):
    d = P[i, :2] - P[max(i - n, 0), :2]
    return float(np.degrees(np.arctan2(d[1], d[0]))) if np.linalg.norm(d) > 1e-3 else 0.0


def cam(lookat, distance, az, el):
    a, e = np.radians(az), np.radians(el)
    fwd = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return dict(lookat=list(map(float, lookat)), position=list(map(float, np.asarray(lookat) - distance * fwd)), fovy=45.0)


for name in (sys.argv[1:] or list(ENVIRONMENTS)):
    t0 = time.time()
    spec = ENVIRONMENTS[name]
    env = ProbeEnv(1, seed=3, rule=Always(A_deg=45, f=0.5), action_mode="rule", environment=name)
    env.reset()
    sim = env.sim
    zones = sim.floor.zones(0)
    wps = sim.wps[0]
    logs = sim.run(T_FLY, A=np.radians(45), omega=2 * np.pi * 0.5, keys=["p_true", "flow_valid", "yaw_true", "w_true"])
    P = logs["p_true"][:, 0, :]; V = logs["flow_valid"][:, 0]; W = logs["w_true"][:, 0, :]; Y = logs["yaw_true"][:, 0]
    rng = np.random.default_rng(7)
    sk = scene_kwargs(spec, rng, zones, waypoints=wps, trail=0)
    sc = Scene(scene=sk, width=64, height=36)
    m, d = sc.model, sc.data
    p_end, q_end = sim.body.p[0].copy(), sim.body.q[0].copy()
    sc.set_pose(p_end, q_end)
    cf = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cf")
    geoms = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == cf:
            continue
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if gname.startswith("trail"):
            continue
        mid = int(m.geom_matid[g])
        mname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mid) if mid >= 0 else ""
        rgba = (m.mat_rgba[mid] if mid >= 0 else m.geom_rgba[g]).tolist()
        geoms.append(dict(name=gname, type=GT.get(int(m.geom_type[g]), str(int(m.geom_type[g]))), size=m.geom_size[g].tolist(),
                          pos=d.geom_xpos[g].tolist(), mat=d.geom_xmat[g].reshape(3, 3).tolist(), rgba=rgba, material=mname or "",
                          group=int(m.geom_group[g]), body=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""))
    i_end = len(P) - 1
    crs = course_deg(P, i_end)
    ch = spec.chase
    lo, hi = P[:, :2].min(axis=0), P[:, :2].max(axis=0)
    ctr = 0.5 * (lo + hi)
    ext = max(hi[0] - lo[0], (hi[1] - lo[1]) * 16 / 9 * 0.62, 3.0)
    cams = dict(chase=cam([p_end[0], p_end[1], p_end[2] - 0.03], ch["dist"], crs + 180 + ch["az_off"], ch["el"]),
                context=cam([p_end[0], p_end[1], 0.6], ch["ctx_dist"], crs + 180 + ch["ctx_az_off"], ch["ctx_el"]),
                top=cam([ctr[0], ctr[1], 0.0], 1.35 * ext / 0.83 + 1.0, 90, -89.9))
    out = dict(env=name, geoms=geoms, path=P[::4].tolist(), valid=V[::4].astype(int).tolist(), pose=dict(p=p_end.tolist(), q=q_end.tolist()),
               yaw_end=float(Y[-1]), course_deg=crs, wind=W[-1].tolist(), cameras=cams,
               zones=[dict(c=list(map(float, z["c"])), rx=float(z["rx"]), ry=float(z["ry"]), th=float(z["th"])) for z in zones],
               floor_size=float(m.geom_size[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")][0]))
    json.dump(out, open(os.path.join(OUT, f"{name}.json"), "w"))
    sc.close()
    print(f"{name:10s} {len(geoms)} geoms, path {len(P)} samples, dropout share {1 - V.mean():.2f}  [{time.time() - t0:.0f}s]", flush=True)
