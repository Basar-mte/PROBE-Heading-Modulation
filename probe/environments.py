"""Five GPS-denied environments: floor-texture (optic-flow quality) fields,
wind regimes, path geometry and MuJoCo scenery for rendering.

  lab        indoor flight arena with a fan bank; uniform mats on a dotted mat
  warehouse  long polished-concrete aisles between shelving; glossy strips kill
             optic flow; drafts along the aisle with door-opening steps
  forest     winding flight under a canopy over leaf litter with dark shadow
             pools; gusty, short-correlation wind
  urban      street grid between buildings; puddles and a smooth plaza; strong
             channelled wind that changes direction around corners
  shoreline  survey transects across a beach; no texture over the water,
             steady onshore wind, turns executed over the water

Each environment supplies: a generator of low-texture zones (anisotropic
super-Gaussian depressions of the texture quality), a waypoint generator, a
wind domain, and scene builder arguments for mujoco_sim.build_xml.
"""
import numpy as np
from dataclasses import dataclass, field
from .reference import random_waypoints


# ---------------------------------------------------------------- quality field
class QualityField:
    """Texture quality q(x, y) = prod_i (1 - d_i exp(-(|xi|^p + |eta|^p))) with
    (xi, eta) the local coordinates of zone i scaled by its radii."""

    def __init__(self, N, zones_per_env, pmax=None):
        self.N = N
        P = max(max(len(z) for z in zones_per_env), 1) if pmax is None else pmax
        self.P = P
        self.c = np.zeros((N, P, 2)); self.rx = np.ones((N, P)); self.ry = np.ones((N, P))
        self.th = np.zeros((N, P)); self.d = np.zeros((N, P)); self.pw = np.full((N, P), 2.0)
        for i, zl in enumerate(zones_per_env):
            for j, z in enumerate(zl[:P]):
                self.c[i, j] = z["c"]; self.rx[i, j] = z["rx"]; self.ry[i, j] = z["ry"]
                self.th[i, j] = z.get("th", 0.0); self.d[i, j] = z["d"]; self.pw[i, j] = z.get("p", 2.0)
        self.cos, self.sin = np.cos(self.th), np.sin(self.th)

    def quality(self, pxy):
        dx = pxy[:, None, 0] - self.c[:, :, 0]
        dy = pxy[:, None, 1] - self.c[:, :, 1]
        xi = (self.cos * dx + self.sin * dy) / self.rx
        eta = (-self.sin * dx + self.cos * dy) / self.ry
        r = np.abs(xi) ** self.pw + np.abs(eta) ** self.pw
        q = np.prod(1.0 - self.d * np.exp(-r), axis=1)
        return np.clip(q, 0.0, 1.0)

    def zones(self, i):
        out = []
        for j in range(self.P):
            if self.d[i, j] > 0:
                out.append(dict(c=self.c[i, j].copy(), rx=self.rx[i, j], ry=self.ry[i, j], th=self.th[i, j],
                                d=self.d[i, j], p=self.pw[i, j]))
        return out


def _round(rng, box, n, r=(0.6, 2.0), d=(0.75, 1.0), exclude=0.8, p=2.0):
    out = []
    for _ in range(n):
        for _ in range(100):
            c = rng.uniform(-box, box, 2)
            if np.linalg.norm(c) > exclude:
                break
        out.append(dict(c=c, rx=rng.uniform(*r), ry=None, th=0.0, d=rng.uniform(*d), p=p))
        out[-1]["ry"] = out[-1]["rx"]
    return out


# ---------------------------------------------------------------- zone generators (one env each)
def zones_lab(rng):
    return _round(rng, 5.0, rng.integers(2, 6), r=(0.6, 2.5))


def zones_warehouse(rng):
    z = []
    for _ in range(rng.integers(1, 4)):
        z.append(dict(c=np.array([rng.uniform(-11, 11), rng.choice([0.0, 4.0]) + rng.uniform(-0.3, 0.3)]),
                      rx=rng.uniform(3.0, 7.0), ry=rng.uniform(0.6, 1.1), th=0.0, d=rng.uniform(0.8, 1.0), p=6.0))
    z += _round(rng, 11.0, rng.integers(1, 3), r=(0.5, 1.2), d=(0.7, 0.95))
    return z


def zones_forest(rng):
    z = _round(rng, 6.0, rng.integers(7, 13), r=(0.3, 1.0), d=(0.6, 1.0), exclude=0.5)
    z += _round(rng, 6.0, rng.integers(1, 3), r=(1.5, 2.6), d=(0.7, 0.9), exclude=1.0)
    return z


def zones_urban(rng):
    z = []
    for _ in range(rng.integers(2, 5)):
        st = rng.choice(["x", "y"])
        i = rng.integers(-1, 2) * 8.0
        along = rng.uniform(-12, 12)
        c = np.array([along, i + rng.uniform(-1.2, 1.2)]) if st == "x" else np.array([i + rng.uniform(-1.2, 1.2), along])
        z.append(dict(c=c, rx=rng.uniform(1.0, 3.0), ry=rng.uniform(0.5, 1.4), th=0.0 if st == "x" else np.pi / 2,
                      d=rng.uniform(0.85, 1.0), p=4.0))
    # a smooth plaza at one street crossing
    i, j = rng.integers(-1, 2, 2) * 8.0
    z.append(dict(c=np.array([i, j]), rx=rng.uniform(3.0, 4.5), ry=rng.uniform(3.0, 4.5), th=0.0, d=rng.uniform(0.75, 0.9), p=6.0))
    return z


def zones_shoreline(rng):
    x_shore = rng.uniform(-0.5, 0.5)
    return [dict(c=np.array([x_shore + 30.0, 0.0]), rx=30.0, ry=80.0, th=0.0, d=1.0, p=12.0),
            dict(c=np.array([x_shore - 0.6, 0.0]), rx=0.6, ry=80.0, th=0.0, d=0.5, p=8.0)]   # wet sand strip


# ---------------------------------------------------------------- path generators
def aisle_waypoints(N, rng, **kw):
    wps = np.zeros((N, 5, 2))
    for i in range(N):
        s = rng.choice([-1.0, 1.0])
        wps[i] = [[-12.0 * s, 0.0], [12.0 * s, 0.0], [12.0 * s, 4.0], [-12.0 * s, 4.0], [-12.0 * s, 8.0]]
    return wps


def grid_waypoints(N, rng, L=8.0, M=9, **kw):
    """Walk on a street grid with spacing L; 90 degree turns, no immediate reversal."""
    wps = np.zeros((N, M, 2))
    dirs = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], float)
    for i in range(N):
        p = np.array([rng.integers(-1, 2) * L, rng.integers(-1, 2) * L])
        d = rng.integers(0, 4)
        wps[i, 0] = p
        for j in range(1, M):
            n_straight = rng.integers(1, 3)
            step = dirs[d] * L * n_straight
            cand = p + step
            # stay on the inner streets (buildings on both sides)
            if np.abs(cand).max() > L + 1e-6:
                d = (d + rng.choice([1, 3])) % 4
                step = dirs[d] * L
                cand = p + step
                if np.abs(cand).max() > L + 1e-6:
                    d = (d + 2) % 4
                    cand = p + dirs[d] * L
            p = cand
            wps[i, j] = p
            d = (d + rng.choice([1, 3])) % 4
    return wps


def transect_waypoints(N, rng, x_land=-7.0, x_sea=3.0, spacing=4.0, rows=7, **kw):
    wps = np.zeros((N, 2 * rows, 2))
    for i in range(N):
        y0 = -spacing * (rows - 1) / 2
        xs = [x_land, x_sea]
        k = 0
        for r in range(rows):
            y = y0 + r * spacing
            a, b = (xs[0], xs[1]) if r % 2 == 0 else (xs[1], xs[0])
            wps[i, k] = [a, y]; wps[i, k + 1] = [b, y]; k += 2
    return wps


def forest_waypoints(N, rng, **kw):
    return random_waypoints(N, 8, rng, box=6.0, min_seg=2.5, turn_min=np.radians(25), turn_max=np.radians(120),
                            min_total=kw.get("min_total", 50.0))


def lab_waypoints(N, rng, **kw):
    return random_waypoints(N, 6, rng, box=5.0, min_seg=3.0, min_total=kw.get("min_total", 50.0))


# ---------------------------------------------------------------- scenes
def scene_lab(rng, zones, waypoints=None):
    world = ""
    # poster boards and a table along one wall for scale
    world += '<geom type="box" pos="0 7.6 0.4" size="0.6 0.3 0.4" rgba="0.55 0.45 0.35 1" contype="0" conaffinity="0"/>\n'
    world += '<geom type="box" pos="2.5 7.9 1.3" size="0.6 0.02 0.45" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>\n'
    for (x, y) in [(-6, -6), (6, -6), (-6, 6), (6, 6)]:
        world += (f'<geom type="cylinder" pos="{x} {y} 1.0" size="0.03 1.0" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0"/>'
                  f'<geom type="box" pos="{x} {y} 2.05" size="0.06 0.06 0.05" rgba="0.1 0.1 0.1 1" contype="0" conaffinity="0"/>\n')
    return dict(floor_texture="lab_mat", floor_params=dict(texrepeat=16, reflectance=0.02, rgba="0.85 0.85 0.87 1"), fans=True, walls=True,
                arena=16.0, world_xml=world, patch_rgba=(0.58, 0.60, 0.62), sky=("0.75 0.78 0.82", "0.95 0.95 0.96"))


def scene_warehouse(rng, zones, waypoints=None):
    world = ""
    for y in [-2.2, 2.0, 6.2]:
        for x in np.arange(-10.5, 10.6, 1.5):     # shelving ends before the cross-aisles at x = +-12
            world += (f'<geom type="box" pos="{x} {y} 1.5" size="0.7 0.5 0.02" material="shelf" contype="0" conaffinity="0"/>'
                      f'<geom type="box" pos="{x} {y} 0.8" size="0.7 0.5 0.02" material="shelf" contype="0" conaffinity="0"/>'
                      f'<geom type="box" pos="{x} {y} 2.3" size="0.7 0.5 0.02" material="shelf" contype="0" conaffinity="0"/>'
                      f'<geom type="box" pos="{x - 0.68} {y} 1.5" size="0.03 0.5 1.5" material="shelf" contype="0" conaffinity="0"/>'
                      f'<geom type="box" pos="{x + 0.68} {y} 1.5" size="0.03 0.5 1.5" material="shelf" contype="0" conaffinity="0"/>\n')
            for zc in [0.82, 1.52, 2.32]:
                if rng.uniform() < 0.75:
                    w = rng.uniform(0.25, 0.6); h = rng.uniform(0.2, 0.5)
                    world += (f'<geom type="box" pos="{x + rng.uniform(-0.2, 0.2)} {y} {zc + h}" size="{w} {rng.uniform(0.3, 0.45)} {h}" '
                              f'material="cardboard" contype="0" conaffinity="0"/>\n')
    for x in np.arange(-10, 10.1, 5):
        for y in [0.0, 4.0]:
            world += f'<geom type="box" pos="{x} {y} 5.0" size="0.6 0.15 0.04" rgba="1 1 0.95 1" contype="0" conaffinity="0"/>\n'
    for x in np.arange(-10, 10.1, 5):
        world += f'<geom type="cylinder" pos="{x} -5 2.5" size="0.15 2.5" material="plaster" contype="0" conaffinity="0"/>\n'
    assets = ('<texture name="shelf_tex" type="2d" file="shelf_metal.png"/><material name="shelf" texture="shelf_tex" specular="0.5" shininess="0.5"/>'
              '<texture name="cb_tex" type="2d" file="cardboard.png"/><material name="cardboard" texture="cb_tex" texrepeat="2 2"/>'
              '<texture name="pl_tex" type="2d" file="plaster.png"/><material name="plaster" texture="pl_tex" texrepeat="4 4"/>')
    return dict(floor_texture="polished_concrete", floor_params=dict(texrepeat=12, reflectance=0.08, specular=0.3, shininess=0.4, rgba="0.72 0.72 0.74 1"),
                fans=False, walls=True, arena=28.0, world_xml=world, assets_xml=assets, patch_rgba=(0.78, 0.78, 0.80),
                sky=("0.6 0.6 0.62", "0.85 0.85 0.86"), light_dir="-0.1 0.2 -1")


def scene_forest(rng, zones, waypoints=None):
    world, assets = "", ""
    assets += ('<texture name="bark_tex" type="2d" file="bark.png"/><material name="bark" texture="bark_tex" texrepeat="1 4"/>'
               '<texture name="can_tex" type="2d" file="canopy.png"/><material name="canopy" texture="can_tex" texrepeat="3 3"/>')
    pts = None if waypoints is None else np.asarray(waypoints)
    n_tree = 0
    for _ in range(400):
        if n_tree >= 60:
            break
        x, y = rng.uniform(-13, 13, 2)
        if pts is not None:
            # keep trunks 1 m away from the path polyline
            seg = pts[1:] - pts[:-1]
            rel = np.array([x, y]) - pts[:-1]
            t = np.clip(np.sum(rel * seg, axis=1) / np.maximum(np.sum(seg * seg, axis=1), 1e-9), 0, 1)
            dist = np.linalg.norm(rel - t[:, None] * seg, axis=1).min()
            if dist < 1.0:
                continue
        r = rng.uniform(0.10, 0.28); h = rng.uniform(3.5, 6.5)
        world += f'<geom type="cylinder" pos="{x} {y} {h / 2}" size="{r} {h / 2}" material="bark" contype="0" conaffinity="0"/>\n'
        for kk in range(rng.integers(2, 4)):
            cz = h + rng.uniform(-0.5, 1.5); cr = rng.uniform(1.2, 2.4)
            world += (f'<geom type="ellipsoid" group="3" pos="{x + rng.uniform(-0.6, 0.6)} {y + rng.uniform(-0.6, 0.6)} {cz}" '
                      f'size="{cr} {cr * rng.uniform(0.8, 1.2)} {cr * 0.6}" material="canopy" contype="0" conaffinity="0"/>\n')
        n_tree += 1
    for _ in range(6):
        x, y = rng.uniform(-10, 10, 2); ang = rng.uniform(0, 180)
        world += (f'<geom type="capsule" pos="{x} {y} 0.12" euler="0 90 {ang}" size="0.12 {rng.uniform(0.8, 1.6)}" '
                  f'material="bark" contype="0" conaffinity="0"/>\n')
    for _ in range(25):
        x, y = rng.uniform(-12, 12, 2)
        r = rng.uniform(0.06, 0.22)
        world += f'<geom type="sphere" pos="{x} {y} {-0.4 * r}" size="{r}" rgba="0.45 0.45 0.42 1" contype="0" conaffinity="0"/>\n'
    return dict(floor_texture="leaf_litter", floor_params=dict(texrepeat=28, reflectance=0.0), fans=False, walls=False,
                arena=30.0, world_xml=world, assets_xml=assets, patch_rgba=(0.12, 0.10, 0.07), patch_alpha=(0.55, 0.9),
                sky=("0.55 0.65 0.55", "0.80 0.88 0.80"), light_dir="-0.5 0.3 -1", ambient="0.25 0.28 0.25")


def scene_urban(rng, zones, waypoints=None):
    world, assets = "", ""
    assets += ('<texture name="fac_tex" type="2d" file="glass_facade.png"/><material name="facade" texture="fac_tex" texrepeat="3 6" specular="0.6" shininess="0.6"/>'
               '<texture name="br_tex" type="2d" file="brick.png"/><material name="brick" texture="br_tex" texrepeat="4 4"/>')
    L = 8.0
    for i in range(-2, 2):
        for j in range(-2, 2):
            cx, cy = i * L + L / 2, j * L + L / 2
            hx, hy = L / 2 - 2.0, L / 2 - 2.0
            h = rng.uniform(6, 16)
            mat = "facade" if rng.uniform() < 0.5 else "brick"
            world += f'<geom type="box" pos="{cx} {cy} {h / 2}" size="{hx} {hy} {h / 2}" material="{mat}" contype="0" conaffinity="0"/>\n'
    # lane markings along streets
    for i in range(-1, 2):
        for s in np.arange(-15, 15, 2.0):
            world += f'<geom type="box" pos="{s} {i * L} 0.002" size="0.5 0.05 0.001" rgba="0.9 0.9 0.85 1" contype="0" conaffinity="0"/>\n'
            world += f'<geom type="box" pos="{i * L} {s} 0.002" size="0.05 0.5 0.001" rgba="0.9 0.9 0.85 1" contype="0" conaffinity="0"/>\n'
    for _ in range(14):
        x = rng.integers(-1, 2) * L + rng.choice([-1.7, 1.7]); y = rng.uniform(-14, 14)
        if rng.uniform() < 0.5:
            x, y = y, x
        world += (f'<geom type="cylinder" pos="{x} {y} 2.0" size="0.05 2.0" rgba="0.3 0.3 0.3 1" contype="0" conaffinity="0"/>'
                  f'<geom type="sphere" pos="{x} {y} 4.05" size="0.12" rgba="1 0.95 0.8 1" contype="0" conaffinity="0"/>\n')
    return dict(floor_texture="asphalt", floor_params=dict(texrepeat=24, reflectance=0.05), fans=False, walls=False,
                arena=32.0, world_xml=world, assets_xml=assets, patch_rgba=(0.30, 0.36, 0.42), patch_alpha=(0.6, 0.95),
                patch_reflect=0.5, sky=("0.62 0.70 0.82", "0.9 0.92 0.95"), light_dir="0.4 0.3 -1")


def scene_shoreline(rng, zones, waypoints=None):
    x_shore = zones[0]["c"][0] - 30.0
    world, assets = "", ""
    assets += '<texture name="water_tex" type="2d" file="water.png"/><material name="watermat" texture="water_tex" texrepeat="10 10" reflectance="0.35" specular="0.8" shininess="0.8"/>'
    assets += '<texture name="grass_tex" type="2d" file="grass.png"/><material name="grassmat" texture="grass_tex" texrepeat="10 10"/>'
    world += f'<geom type="box" pos="{x_shore + 30} 0 -0.0015" size="30 60 0.002" material="watermat" contype="0" conaffinity="0"/>\n'
    world += f'<geom type="box" pos="{x_shore - 0.6} 0 0.0005" size="0.6 60 0.0005" rgba="0.62 0.55 0.42 1" contype="0" conaffinity="0"/>\n'
    world += f'<geom type="box" pos="{x_shore - 16} 0 0.002" size="5 60 0.002" material="grassmat" contype="0" conaffinity="0"/>\n'
    for _ in range(40):
        x = rng.uniform(x_shore - 13, x_shore - 1); y = rng.uniform(-18, 18)
        r = rng.uniform(0.04, 0.22)
        world += f'<geom type="sphere" pos="{x} {y} {-0.45 * r}" size="{r}" rgba="0.5 0.48 0.45 1" contype="0" conaffinity="0"/>\n'
    for _ in range(5):
        x = rng.uniform(x_shore - 9, x_shore - 2); y = rng.uniform(-14, 14)
        world += f'<geom type="capsule" pos="{x} {y} 0.1" euler="0 90 {rng.uniform(0, 180)}" size="0.1 {rng.uniform(0.6, 1.4)}" rgba="0.5 0.4 0.3 1" contype="0" conaffinity="0"/>\n'
    for y in [-10, 0, 10]:
        world += (f'<geom type="cylinder" pos="{x_shore - 4} {y} 1.0" size="0.06 1.0" rgba="0.6 0.6 0.6 1" contype="0" conaffinity="0"/>'
                  f'<geom type="box" pos="{x_shore - 4} {y} 2.05" size="0.25 0.25 0.03" rgba="0.9 0.3 0.2 1" contype="0" conaffinity="0"/>\n')
    return dict(floor_texture="sand", floor_params=dict(texrepeat=50, reflectance=0.02), fans=False, walls=False,
                arena=60.0, world_xml=world, assets_xml=assets, draw_patches=False,
                sky=("0.55 0.70 0.90", "0.92 0.95 0.98"), light_dir="0.3 -0.4 -1")


# ---------------------------------------------------------------- specs
@dataclass
class EnvSpec:
    name: str
    title: str
    zones: callable
    waypoints: callable
    wind: dict
    scene: callable
    hero_cam: dict = field(default_factory=lambda: dict(distance=0.38, azimuth=140, elevation=-14))
    chase: dict = field(default_factory=lambda: dict(dist=0.55, az_off=35.0, el=-24.0, ctx_dist=4.5, ctx_az_off=30.0, ctx_el=-30.0))
    top_distance: float = 18.0
    notes: str = ""


ENVIRONMENTS = {
    "lab": EnvSpec("lab", "Indoor arena with fan bank", zones_lab, lab_waypoints,
                   dict(speed=(0.5, 2.5), sigma_g=(0.05, 0.3), tau_w=(2.0, 10.0), p_step=0.3),
                   scene_lab, top_distance=11.0,
                   notes="dotted test mat with uniform patches; fan bank gives steady wind with occasional swings"),
    "warehouse": EnvSpec("warehouse", "Warehouse aisles", zones_warehouse, aisle_waypoints,
                         dict(speed=(0.5, 2.5), sigma_g=(0.1, 0.4), tau_w=(2.0, 8.0), p_step=0.4, dir=(-np.pi / 6, np.pi / 6)),
                         scene_warehouse, top_distance=26.0,
                         chase=dict(dist=0.75, az_off=12.0, el=-20.0, ctx_dist=3.2, ctx_az_off=8.0, ctx_el=-22.0),
                         notes="long straight aisles (no passive excitation), glossy strips, drafts along the aisle"),
    "forest": EnvSpec("forest", "Forest under canopy", zones_forest, forest_waypoints,
                      dict(speed=(0.3, 2.0), sigma_g=(0.3, 0.8), tau_w=(0.5, 3.0), p_step=0.2),
                      scene_forest, top_distance=16.0,
                      notes="winding path, many shadow pools, gusty short-correlation wind"),
    "urban": EnvSpec("urban", "Urban street canyon", zones_urban, grid_waypoints,
                     dict(speed=(1.0, 4.0), sigma_g=(0.2, 0.6), tau_w=(2.0, 8.0), p_step=0.8,
                          step_ang=(np.radians(60), np.radians(120))),
                     scene_urban, top_distance=34.0,
                     notes="street grid with 90 degree turns, puddles and a plaza, channelled wind that turns at corners"),
    "shoreline": EnvSpec("shoreline", "Shoreline transects", zones_shoreline, transect_waypoints,
                         dict(speed=(1.5, 4.0), sigma_g=(0.1, 0.4), tau_w=(4.0, 16.0), p_step=0.1,
                              dir=(np.pi - np.pi / 6, np.pi + np.pi / 6)),
                         scene_shoreline, top_distance=30.0,
                         notes="transects crossing the water line; no texture over water; turns over water"),
}


def make_field(N, rng, spec):
    return QualityField(N, [spec.zones(rng) for _ in range(N)])


def scene_kwargs(spec, rng, field_i_zones, waypoints=None, trail=0):
    kw = spec.scene(rng, field_i_zones, waypoints)
    if kw.get("draw_patches", True):
        kw["patches"] = [(z["c"][0], z["c"][1], z["rx"], z["ry"], np.degrees(z["th"]), z["d"], z["p"]) for z in field_i_zones]
    kw.pop("draw_patches", None)
    kw["trail"] = trail
    return kw
