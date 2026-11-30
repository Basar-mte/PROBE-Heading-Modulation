"""Offscreen rendering of the MuJoCo scene for snapshots and strips."""
import numpy as np
import mujoco
from .params import VehicleParams
from .mujoco_sim import MujocoBody


class Scene:
    def __init__(self, patches=None, trail=600, width=1600, height=900, fans=True, scene=None):
        self.vp = VehicleParams()
        sc = dict(fans=fans)
        if scene:
            sc.update(scene)
            trail = sc.pop("trail", trail)
            patches = sc.pop("patches", patches)
        self.body = MujocoBody(1, self.vp, patches=patches, trail=trail, scene=sc)
        self.model = self.body.models[0]
        self.data = self.body.datas[0]
        # znear/zfar are relative to the model extent; large outdoor scenes would clip a close-up
        ext = max(float(self.model.stat.extent), 1e-3)
        self.model.vis.map.znear = 0.01 / ext
        self.model.vis.map.zfar = 250.0 / ext
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.trail_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"trail{i}") for i in range(trail)]
        # geoms compiled with identity pose are flagged "same frame as body" and ignore later
        # changes of geom_quat; clear the flag so path segments can be oriented at render time
        if hasattr(self.model, "geom_sameframe"):
            for gid in self.trail_ids:
                self.model.geom_sameframe[gid] = 0
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_LIGHT] = 1
        self.width, self.height = width, height

    def set_pose(self, p, q, v=None, om=None):
        self.data.qpos[:3] = p
        self.data.qpos[3:7] = q
        if v is not None:
            self.data.qvel[:3] = v
        if om is not None:
            self.data.qvel[3:6] = om
        mujoco.mj_forward(self.model, self.data)

    def set_trail(self, points, colors=None, z=0.02, radius=0.006):
        """Draw the flown path as a continuous line of capsule segments.
        points: (M, 2) or (M, 3); colors: per-point rgba (segment takes the colour
        of its end point). Unused segments are hidden below the floor."""
        n = len(self.trail_ids)
        pts = np.asarray(points, float)
        if pts.shape[1] == 2:
            pts = np.c_[pts, np.full(len(pts), z)]
        if pts.shape[0] > n + 1:
            idx = np.linspace(0, pts.shape[0] - 1, n + 1).astype(int)
            pts = pts[idx]
            colors = None if colors is None else np.asarray(colors)[idx]
        for i, gid in enumerate(self.trail_ids):
            if i + 1 < pts.shape[0]:
                a, b = pts[i], pts[i + 1]
                d = b - a
                L = np.linalg.norm(d)
                self.model.geom_type[gid] = mujoco.mjtGeom.mjGEOM_CAPSULE
                self.model.geom_size[gid] = [radius, max(L / 2, 1e-4), 0]
                self.model.geom_pos[gid] = 0.5 * (a + b)
                if L > 1e-6:
                    zaxis = d / L
                    ref = np.array([0.0, 0.0, 1.0])
                    v = np.cross(ref, zaxis)
                    sv = np.linalg.norm(v)
                    c = float(np.dot(ref, zaxis))
                    if sv < 1e-9:
                        q = np.array([1.0, 0, 0, 0]) if c > 0 else np.array([0.0, 1.0, 0, 0])
                    else:
                        ang = np.arctan2(sv, c)
                        axis = v / sv
                        q = np.array([np.cos(ang / 2), *(np.sin(ang / 2) * axis)])
                    self.model.geom_quat[gid] = q
                if colors is not None:
                    self.model.geom_rgba[gid] = colors[i + 1]
            else:
                self.model.geom_pos[gid] = [0, 0, -5]
                self.model.geom_size[gid] = [radius, 0.001, 0]
        mujoco.mj_forward(self.model, self.data)

    def render(self, lookat, distance=1.2, azimuth=135.0, elevation=-25.0, track_body=False, hide_groups=(), trail_size=None,
               arrows=None):
        """arrows: list of (p0, p1, rgba, width) drawn as overlay arrows (e.g. the wind)."""
        for g_ in range(6):
            self.opt.geomgroup[g_] = 0 if g_ in hide_groups else 1
        if trail_size is not None:
            for gid in self.trail_ids:
                self.model.geom_size[gid][0] = trail_size
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = lookat
        self.cam.distance = distance
        self.cam.azimuth = azimuth
        self.cam.elevation = elevation
        self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.opt)
        if arrows:
            scn = self.renderer.scene
            for p0, p1, rgba, width in arrows:
                if scn.ngeom >= scn.maxgeom:
                    break
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                    np.asarray(rgba, np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, float(width), np.asarray(p0, float), np.asarray(p1, float))
                scn.ngeom += 1
        return self.renderer.render().copy()

    @staticmethod
    def wind_arrows(wind_xy, center, half_extent, n=4, z=1.35, scale=0.25, width=0.006, rgba=(0.22, 0.24, 0.30, 0.9)):
        """A lattice of parallel arrows showing a spatially uniform horizontal wind.
        Arrow length is scale * |w| (m per m/s); arrows are centred on their lattice points."""
        w = np.asarray(wind_xy, float)
        L = scale * w
        xs = np.linspace(center[0] - half_extent, center[0] + half_extent, n)
        ys = np.linspace(center[1] - half_extent, center[1] + half_extent, n)
        out = []
        for x in xs:
            for y in ys:
                p0 = np.array([x - L[0] / 2, y - L[1] / 2, z])
                p1 = np.array([x + L[0] / 2, y + L[1] / 2, z])
                out.append((p0, p1, rgba, width))
        return out

    def render_onboard(self):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "onboard")
        self.renderer.update_scene(self.data, camera=cam, scene_option=self.opt)
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()
