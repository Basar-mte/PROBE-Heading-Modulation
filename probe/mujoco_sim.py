"""MuJoCo physics backend and scene for the Crazyflie-class vehicle.

MujocoBody is a drop-in replacement for dynamics.RigidBody: same state
arrays (p, v, q, om, T, tau, a, f_b), same set_command / step / reset
interface. Each environment owns an MjData (and its own MjModel when masses
differ). Collective thrust, body torque and the linear rotor-drag force are
applied through xfrc_applied; MuJoCo integrates the free-flying rigid body
(gyroscopic terms included) with RK4. The same MJCF carries the scenery of
the five environments (textured floor, low-texture zones, props) so that the
physics model and the rendered snapshots are one and the same.
"""
import os
import numpy as np
import mujoco
from .mathutil import quat_to_rot, mTv, mv

ARM = 0.046          # m, centre to motor
MOTOR_XY = ARM / np.sqrt(2.0)
TEXDIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "textures"))


def build_xml(mass=0.032, J=(1.66e-5, 1.66e-5, 2.93e-5), timestep=0.005, patches=None, fans=True, walls=True,
              arena=20.0, trail=0, floor_texture=None, floor_params=None, assets_xml="", world_xml="",
              patch_rgba=(0.55, 0.55, 0.54), patch_alpha=(0.5, 0.95), patch_reflect=0.0,
              sky=("0.72 0.80 0.90", "0.95 0.96 0.98"), light_dir="-0.3 0.45 -1", ambient="0.25 0.25 0.25"):
    """MJCF string. patches: list of (x, y, rx, ry, theta_deg, depth, power) low-texture zones."""
    fp = dict(texrepeat=60, reflectance=0.03, specular=0.1, shininess=0.1, rgba="1 1 1 1")
    if floor_params:
        fp.update(floor_params)
    if floor_texture:
        floor_asset = (f'<texture name="floortex" type="2d" file="{floor_texture}.png"/>'
                       f'<material name="floor" texture="floortex" texrepeat="{fp["texrepeat"]} {fp["texrepeat"]}" rgba="{fp["rgba"]}" '
                       f'reflectance="{fp["reflectance"]}" specular="{fp["specular"]}" shininess="{fp["shininess"]}"/>')
    else:
        floor_asset = ('<texture name="floortex" type="2d" builtin="checker" rgb1="0.46 0.43 0.38" rgb2="0.40 0.37 0.33" '
                       'mark="random" markrgb="0.62 0.6 0.56" random="0.35" width="1024" height="1024"/>'
                       f'<material name="floor" texture="floortex" texrepeat="60 60" texuniform="true" reflectance="{fp["reflectance"]}" '
                       'specular="0.1" shininess="0.1"/>')
    r, g, b = patch_rgba
    patch_xml = ""
    for i, (x, y, rx, ry, th, d, pw) in enumerate(patches or []):
        a_out = patch_alpha[0]
        a_in = patch_alpha[1] * (0.4 + 0.6 * d)
        gtype = "box" if pw >= 5 else "ellipsoid"
        mat = ' material="patchmat"' if patch_reflect > 0 else ''
        patch_xml += (f'<geom name="patch{i}o" type="{gtype}" pos="{x} {y} 0.0006" euler="0 0 {th}" size="{rx} {ry} 0.0005" '
                      f'rgba="{r} {g} {b} {a_out:.2f}"{mat} contype="0" conaffinity="0"/>\n')
        patch_xml += (f'<geom name="patch{i}i" type="{gtype}" pos="{x} {y} 0.001" euler="0 0 {th}" size="{0.66 * rx} {0.66 * ry} 0.0005" '
                      f'rgba="{r} {g} {b} {a_in:.2f}"{mat} contype="0" conaffinity="0"/>\n')
    fan_xml = ""
    if fans:
        for j, y in enumerate([-0.6, 0.0, 0.6]):
            fan_xml += (f'<body name="fan{j}" pos="-7 {y} 0.9">'
                        f'<geom type="box" size="0.06 0.28 0.28" rgba="0.2 0.2 0.22 1" contype="0" conaffinity="0"/>'
                        f'<geom type="cylinder" pos="0.065 0 0" euler="0 90 0" size="0.24 0.005" rgba="0.08 0.08 0.1 1" contype="0" conaffinity="0"/>'
                        f'<geom type="cylinder" pos="0.07 0 0" euler="0 90 0" size="0.05 0.01" rgba="0.6 0.6 0.62 1" contype="0" conaffinity="0"/>'
                        f'<geom type="box" pos="0 0 -0.6" size="0.05 0.05 0.32" rgba="0.3 0.3 0.3 1" contype="0" conaffinity="0"/>'
                        f'</body>\n')
    wall_xml = ""
    if walls:
        wall_xml = (f'<geom name="wallN" type="box" pos="0 {arena / 2} 1.5" size="{arena / 2} 0.02 1.5" material="wall" contype="0" conaffinity="0"/>'
                    f'<geom name="wallW" type="box" pos="{-arena / 2} 0 1.5" size="0.02 {arena / 2} 1.5" material="wall" contype="0" conaffinity="0"/>')
    trail_xml = ""
    if trail > 0:
        # a static child body: geoms of the world body keep their compile-time orientation,
        # geoms of a child body are re-posed at every mj_forward
        trail_xml = '<body name="trailbody" pos="0 0 0">\n' + "".join(
            f'<geom name="trail{i}" type="capsule" pos="0 0 -5" size="0.006 0.01" rgba="0.16 0.47 0.84 1" '
            f'contype="0" conaffinity="0"/>\n' for i in range(trail)) + '</body>\n'
    motors = ""
    for i, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        x, y = sx * MOTOR_XY, sy * MOTOR_XY
        motors += (f'<geom type="cylinder" pos="{x:.4f} {y:.4f} 0.004" size="0.0035 0.009" material="motor" contype="0" conaffinity="0"/>\n'
                   f'<geom type="cylinder" pos="{x:.4f} {y:.4f} 0.0145" size="0.0228 0.0005" material="prop" contype="0" conaffinity="0"/>\n'
                   f'<geom type="cylinder" pos="{x:.4f} {y:.4f} 0.0145" size="0.004 0.0012" material="motor" contype="0" conaffinity="0"/>\n'
                   f'<site name="motor{i}" pos="{x:.4f} {y:.4f} 0.013" size="0.002"/>\n')
    return f"""
<mujoco model="crazyflie_probe">
  <compiler angle="degree" texturedir="{TEXDIR}"/>
  <option timestep="{timestep}" gravity="0 0 -9.81" integrator="RK4" density="0" viscosity="0"/>
  <visual>
    <headlight ambient="{ambient}" diffuse="0.35 0.35 0.35" specular="0.05 0.05 0.05"/>
    <quality shadowsize="8192" offsamples="8"/>
    <global offwidth="1920" offheight="1080"/>
    <map znear="0.005" zfar="120"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="{sky[0]}" rgb2="{sky[1]}" width="512" height="512"/>
    {floor_asset}
    <material name="pcb" rgba="0.12 0.34 0.20 1" specular="0.3" shininess="0.4"/>
    <material name="motor" rgba="0.15 0.15 0.17 1" specular="0.4" shininess="0.6"/>
    <material name="prop" rgba="0.75 0.75 0.78 0.75" specular="0.3"/>
    <material name="batt" rgba="0.92 0.92 0.94 1" specular="0.5" shininess="0.6"/>
    <material name="deck" rgba="0.1 0.1 0.12 1"/>
    <material name="wall" rgba="0.88 0.88 0.9 1" reflectance="0.0"/>
    <material name="patchmat" rgba="{r} {g} {b} 1" reflectance="{patch_reflect}" specular="0.8" shininess="0.8"/>
    {assets_xml}
  </asset>
  <worldbody>
    <light directional="true" pos="2 -3 8" dir="{light_dir}" castshadow="true" diffuse="0.75 0.75 0.72" specular="0.2 0.2 0.2"/>
    <light directional="true" pos="-4 4 6" dir="0.5 -0.4 -1" diffuse="0.25 0.25 0.28" castshadow="false"/>
    <geom name="floor" type="plane" size="{arena} {arena} 0.1" material="floor" condim="1"/>
    {wall_xml}
    {patch_xml}
    {fan_xml}
    {world_xml}
    {trail_xml}
    <body name="cf" pos="0 0 1">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="{J[0]} {J[1]} {J[2]}"/>
      <geom type="box" size="0.046 0.0075 0.0008" euler="0 0 45" material="pcb" contype="0" conaffinity="0"/>
      <geom type="box" size="0.046 0.0075 0.0008" euler="0 0 -45" material="pcb" contype="0" conaffinity="0"/>
      <geom type="box" size="0.014 0.009 0.0008" pos="0.012 0 0.0" material="pcb" contype="0" conaffinity="0"/>
      <geom type="box" size="0.013 0.018 0.0035" pos="-0.002 0 0.0055" material="batt" contype="0" conaffinity="0"/>
      <geom type="box" size="0.012 0.012 0.0008" pos="0 0 -0.006" material="deck" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0.010 0 -0.0075" size="0.003 0.0008" rgba="0.3 0.3 0.35 1" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="0.03 0 0.004" size="0.0015" rgba="1 0.1 0.1 1" contype="0" conaffinity="0"/>
      <geom name="heading_arrow" type="capsule" fromto="0 0 0.012 0.075 0 0.012" size="0.0025" rgba="0.38 0.31 0.84 1" contype="0" conaffinity="0" group="4"/>
      <geom name="heading_tip" type="sphere" pos="0.078 0 0.012" size="0.006" rgba="0.38 0.31 0.84 1" contype="0" conaffinity="0" group="4"/>
      {motors}
      <camera name="onboard" pos="0.03 0 0.01" xyaxes="0 -1 0 0 0 1" fovy="90"/>
    </body>
  </worldbody>
</mujoco>
"""


class MujocoBody:
    def __init__(self, N, vp, rng=None, k_drag=None, mass=None, dt=1.0 / 200.0, patches=None, trail=0, scene=None):
        self.N = N
        self.vp = vp
        self.g = vp.g
        self.J = np.asarray(vp.J, dtype=float)
        self.m = np.full(N, vp.mass) if mass is None else np.asarray(mass, dtype=float).copy()
        self.k = np.tile(np.asarray(vp.k_drag, dtype=float), (N, 1)) if k_drag is None else np.asarray(k_drag, dtype=float).copy()
        kw = dict(mass=vp.mass, J=vp.J, timestep=dt, patches=patches, trail=trail)
        if scene:
            kw.update(scene)
        xml = build_xml(**kw)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cf")
        self.models = []
        self.datas = []
        for i in range(N):
            if mass is not None and abs(self.m[i] - vp.mass) > 1e-9:
                mi = mujoco.MjModel.from_xml_string(xml)
                mi.body_mass[self.bid] = self.m[i]
                mi.body_inertia[self.bid] = self.J * self.m[i] / vp.mass
            else:
                mi = self.model
            self.models.append(mi)
            self.datas.append(mujoco.MjData(mi))
        self.dt_model = dt
        self.p = np.zeros((N, 3)); self.v = np.zeros((N, 3))
        self.q = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (N, 1)); self.om = np.zeros((N, 3))
        self.T = self.m * self.g; self.tau = np.zeros((N, 3))
        self.T_cmd = self.T.copy(); self.tau_cmd = np.zeros((N, 3))
        self.a = np.zeros((N, 3)); self.f_b = np.zeros((N, 3)); self.f_b[:, 2] = self.g

    def reset(self, p0, yaw0, v0=None):
        p0 = np.asarray(p0, float); yaw0 = np.asarray(yaw0, float)
        v0 = np.zeros((self.N, 3)) if v0 is None else np.asarray(v0, float)
        for i, d in enumerate(self.datas):
            mujoco.mj_resetData(self.models[i], d)
            d.qpos[:3] = p0[i]
            d.qpos[3:7] = [np.cos(yaw0[i] / 2), 0, 0, np.sin(yaw0[i] / 2)]
            d.qvel[:3] = v0[i]
            d.qvel[3:6] = 0.0
            mujoco.mj_forward(self.models[i], d)
        self.T = self.m * self.g; self.tau = np.zeros((self.N, 3))
        self.T_cmd = self.T.copy(); self.tau_cmd = np.zeros((self.N, 3))
        self._read()
        self.a = np.zeros((self.N, 3)); self.f_b = np.zeros((self.N, 3)); self.f_b[:, 2] = self.g

    def set_command(self, T_cmd, tau_cmd):
        vp = self.vp
        self.T_cmd = np.clip(T_cmd, vp.thrust_min, vp.thrust_max)
        tau = np.asarray(tau_cmd, dtype=float).copy()
        tau[:, :2] = np.clip(tau[:, :2], -vp.tau_xy_max, vp.tau_xy_max)
        tau[:, 2] = np.clip(tau[:, 2], -vp.tau_z_max, vp.tau_z_max)
        self.tau_cmd = tau

    def forces(self, v, q, T, w):
        R = quat_to_rot(q)
        v_air_b = mTv(R, v - w)
        f_b = -self.k * v_air_b
        f_b[:, 2] += T / self.m
        a = mv(R, f_b)
        a[:, 2] -= self.g
        return a, f_b

    def _read(self):
        for i, d in enumerate(self.datas):
            self.p[i] = d.qpos[:3]
            self.q[i] = d.qpos[3:7]
            self.v[i] = d.qvel[:3]
            self.om[i] = d.qvel[3:6]

    def step(self, dt, w, integrator=None):
        if abs(dt - self.dt_model) > 1e-12:
            for mi in self.models:
                mi.opt.timestep = dt
            self.dt_model = dt
        alpha = 1.0 - np.exp(-dt / self.vp.motor_tau)
        self.T = self.T + alpha * (self.T_cmd - self.T)
        self.tau = self.tau + alpha * (self.tau_cmd - self.tau)
        R = quat_to_rot(self.q)
        _, f_b = self.forces(self.v, self.q, self.T, w)
        F_w = mv(R, f_b) * self.m[:, None]
        tau_w = mv(R, self.tau)
        for i, d in enumerate(self.datas):
            d.xfrc_applied[self.bid, :3] = F_w[i]
            d.xfrc_applied[self.bid, 3:] = tau_w[i]
            mujoco.mj_step(self.models[i], d)
        self._read()
        self.a, self.f_b = self.forces(self.v, self.q, self.T, w)

    @property
    def R(self):
        return quat_to_rot(self.q)
