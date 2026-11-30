"""Photoreal renders of the simulated scenes (Blender Cycles). Run inside Blender:
    blender -b -P experiments/blender_render.py -- <env> [samples] [width] [height]
Reads results/render_scenes/<env>.json (experiments/export_scenes.py): every scenery geom of the simulated MuJoCo scene,
the flown path (blue: optic flow valid, orange: dropout), the vehicle pose and three cameras (chase, context, top).
Geometry, positions, path and pose are those of the simulation; only appearance is replaced by CC0 photographic materials
(Poly Haven), an HDRI sky, CC0 tree/rock models and the Crazyflie 2 mesh of MuJoCo Menagerie (Apache-2.0).
Writes figures/photoreal/<env>_<view>.png."""
import bpy, sys, os, json, math, re, glob
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ENV = argv[0] if argv else "shoreline"
SAMPLES = int(argv[1]) if len(argv) > 1 else 160
W_PX = int(argv[2]) if len(argv) > 2 else 1600
H_PX = int(argv[3]) if len(argv) > 3 else 900
ROOT = os.path.abspath(os.path.join(os.path.dirname(bpy.data.filepath or __file__), ".."))
if not os.path.exists(os.path.join(ROOT, "results")):
    ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ASSETS = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "probe_render", "assets")
OUT = os.path.join(ROOT, "figures", "photoreal")
os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(ROOT, "results", "render_scenes", f"{ENV}.json")))

HDRI = {"lab": "aerodynamics_workshop", "warehouse": "empty_warehouse_01", "forest": "forest_slope",
        "urban": "german_town_street", "shoreline": "fish_hoek_beach"}
FLOOR = {"lab": ("concrete_floor_worn_001", 2.5), "warehouse": ("brushed_concrete", 3.5), "forest": ("forest_leaves_02", 2.0),
         "urban": ("asphalt_02", 3.0), "shoreline": ("coast_sand_01", 3.0)}
HDRI_STRENGTH = {"lab": 1.2, "warehouse": 1.3, "forest": 1.2, "urban": 1.6, "shoreline": 1.0}
EXPOSURE = {"lab": -0.3, "warehouse": 0.0, "forest": 0.4, "urban": 1.0, "shoreline": 0.0}

# ------------------------------------------------------------------ scene, render settings
bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
scn.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for dev_type in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = dev_type
        prefs.get_devices()
        if any(d.type == dev_type for d in prefs.devices):
            break
    except Exception:
        continue
for d in prefs.devices:
    d.use = d.type != "CPU"
scn.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
scn.cycles.samples = SAMPLES
scn.cycles.use_denoising = True
scn.cycles.max_bounces = 8
scn.render.resolution_x, scn.render.resolution_y = W_PX, H_PX
scn.render.film_transparent = False
scn.view_settings.view_transform = "AgX"
scn.view_settings.look = "AgX - Medium High Contrast"
scn.view_settings.exposure = EXPOSURE[ENV]

# ------------------------------------------------------------------ world (HDRI)
world = bpy.data.worlds.new("world"); scn.world = world; world.use_nodes = True
nt = world.node_tree; nt.nodes.clear()
env_tex = nt.nodes.new("ShaderNodeTexEnvironment")
env_tex.image = bpy.data.images.load(os.path.join(ASSETS, "hdri", HDRI[ENV] + "_2k.hdr"))
bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs["Strength"].default_value = HDRI_STRENGTH[ENV]
outw = nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(env_tex.outputs["Color"], bg.inputs["Color"]); nt.links.new(bg.outputs["Background"], outw.inputs["Surface"])


# ------------------------------------------------------------------ materials
def pbr(name, tex, scale_m=2.0, tint=None, rough_mul=1.0, rough_add=0.0, normal_strength=1.0):
    """World-space box-projected PBR material from a Poly Haven texture folder (diff / nor_gl / rough)."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    n = m.node_tree.nodes; l = m.node_tree.links
    bsdf = n["Principled BSDF"]
    geo = n.new("ShaderNodeNewGeometry")
    mp = n.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / scale_m, 1 / scale_m, 1 / scale_m)
    l.new(geo.outputs["Position"], mp.inputs["Vector"])
    d = os.path.join(ASSETS, "tex", tex)

    def img(fname, color=True):
        f = glob.glob(os.path.join(d, fname + ".*"))
        if not f:
            return None
        t = n.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(f[0]); t.projection = "BOX"; t.projection_blend = 0.25
        if not color:
            t.image.colorspace_settings.name = "Non-Color"
        l.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t
    c = img("diff")
    if c is not None and name == "floor":
        mp2 = n.new("ShaderNodeMapping"); mp2.inputs["Scale"].default_value = (0.37 / scale_m, 0.37 / scale_m, 0.37 / scale_m)
        mp2.inputs["Rotation"].default_value = (0, 0, 0.7)
        l.new(geo.outputs["Position"], mp2.inputs["Vector"])
        c2 = n.new("ShaderNodeTexImage"); c2.image = c.image; c2.projection = "BOX"; c2.projection_blend = 0.25
        l.new(mp2.outputs["Vector"], c2.inputs["Vector"])
        nz = n.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 0.12; nz.inputs["Detail"].default_value = 3.0
        l.new(geo.outputs["Position"], nz.inputs["Vector"])
        mixd = n.new("ShaderNodeMix"); mixd.data_type = "RGBA"
        l.new(nz.outputs["Fac"], mixd.inputs["Factor"]); l.new(c.outputs["Color"], mixd.inputs[6]); l.new(c2.outputs["Color"], mixd.inputs[7])
        c = type("C", (), {"outputs": {"Color": mixd.outputs[2]}})()
    if c is not None:
        if tint:
            mix = n.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"; mix.inputs["Factor"].default_value = 1.0
            l.new(c.outputs["Color"], mix.inputs[6]); mix.inputs[7].default_value = (*tint, 1)
            l.new(mix.outputs[2], bsdf.inputs["Base Color"])
        else:
            l.new(c.outputs["Color"], bsdf.inputs["Base Color"])
    r = img("rough", False)
    if r is not None:
        mth = n.new("ShaderNodeMath"); mth.operation = "MULTIPLY_ADD"; mth.inputs[1].default_value = rough_mul; mth.inputs[2].default_value = rough_add
        l.new(r.outputs["Color"], mth.inputs[0]); l.new(mth.outputs[0], bsdf.inputs["Roughness"])
    nm = img("nor_gl", False)
    if nm is not None:
        nmap = n.new("ShaderNodeNormalMap"); nmap.inputs["Strength"].default_value = normal_strength
        l.new(nm.outputs["Color"], nmap.inputs["Color"]); l.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def plain(name, rgb, rough=0.5, metal=0.0, emit=None, emit_strength=0.0, alpha=1.0, coat=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = emit_strength
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
    return m


def water():
    m = bpy.data.materials.new("water"); m.use_nodes = True
    n = m.node_tree.nodes; l = m.node_tree.links; b = n["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.02, 0.09, 0.11, 1); b.inputs["Roughness"].default_value = 0.04
    b.inputs["IOR"].default_value = 1.33; b.inputs["Coat Weight"].default_value = 0.3
    geo = n.new("ShaderNodeNewGeometry")
    wv = n.new("ShaderNodeTexWave"); wv.inputs["Scale"].default_value = 0.9; wv.inputs["Distortion"].default_value = 6.0; wv.inputs["Detail"].default_value = 6.0
    ns = n.new("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = 3.0; ns.inputs["Detail"].default_value = 8.0
    mx = n.new("ShaderNodeMath"); mx.operation = "ADD"
    bump = n.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.25; bump.inputs["Distance"].default_value = 0.05
    l.new(geo.outputs["Position"], wv.inputs["Vector"]); l.new(geo.outputs["Position"], ns.inputs["Vector"])
    l.new(wv.outputs["Fac"], mx.inputs[0]); l.new(ns.outputs["Fac"], mx.inputs[1])
    l.new(mx.outputs[0], bump.inputs["Height"]); l.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


floor_tex, floor_scale = FLOOR[ENV]
M = {"floor": pbr("floor", floor_tex, floor_scale, rough_mul=0.7 if ENV == "warehouse" else 1.0)}
M["wall"] = pbr("wall", "concrete_block_wall", 2.0, tint=(0.95, 0.95, 0.93))
M["shelf"] = plain("shelf", (0.05, 0.18, 0.55), rough=0.35, metal=0.6)
M["cardboard"] = plain("cardboard", (0.48, 0.33, 0.18), rough=0.8)
M["plaster"] = pbr("plaster", "brushed_concrete", 1.5)
M["bark"] = pbr("bark", "bark_brown_02", 0.8)
M["brick"] = pbr("brick", "brick_4", 2.0)
M["facade"] = pbr("facade", "concrete_block_wall", 2.5, tint=(0.85, 0.82, 0.78))
M["grass"] = pbr("grass", "grass_path_2", 2.0)
M["rock"] = pbr("rock", "aerial_grass_rock", 1.0, tint=(0.6, 0.58, 0.55))
M["water"] = water()
M["paint"] = plain("paint", (0.85, 0.85, 0.8), rough=0.5)
M["dark"] = plain("dark", (0.04, 0.04, 0.045), rough=0.4, metal=0.5)
M["metal"] = plain("metal", (0.55, 0.56, 0.58), rough=0.3, metal=1.0)
M["lampglow"] = plain("lampglow", (1, 0.95, 0.85), emit=(1, 0.92, 0.8), emit_strength=8.0)
M["sign"] = plain("sign", (0.8, 0.18, 0.1), rough=0.5)
M["wood"] = pbr("wood", "bark_willow", 0.8, tint=(0.75, 0.7, 0.62))
M["wetsand"] = pbr("wetsand", "coast_sand_01", 3.0, tint=(0.6, 0.55, 0.48), rough_mul=0.4)
# low-texture zones: what makes optic flow fail in each place
M["patch"] = {"lab": plain("patch", (0.16, 0.165, 0.17), rough=0.6),             # uniform vinyl mat
              "warehouse": plain("patch", (0.30, 0.31, 0.33), rough=0.05, coat=1.0),  # polished glossy strip
              "forest": pbr("patch", "forest_leaves_02", 2.0, tint=(0.16, 0.14, 0.12), rough_mul=0.6),   # dark, damp shadow pool
              "urban": M["water"], "shoreline": M["water"]}[ENV]


# ------------------------------------------------------------------ geometry
def place(obj, g):
    R = Matrix([g["mat"][0], g["mat"][1], g["mat"][2]])
    obj.matrix_world = Matrix.Translation(Vector(g["pos"])) @ R.to_4x4() @ obj.matrix_world


def prim(g):
    t, s = g["type"], g["size"]
    if t == "box":
        bpy.ops.mesh.primitive_cube_add(size=2); o = bpy.context.object; o.scale = (s[0], s[1], s[2])
    elif t == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=s[0], segments=48, ring_count=24); o = bpy.context.object
    elif t == "ellipsoid":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=48, ring_count=24); o = bpy.context.object; o.scale = (s[0], s[1], s[2])
    elif t == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(radius=s[0], depth=2 * s[1], vertices=48); o = bpy.context.object
    elif t == "capsule":
        bpy.ops.mesh.primitive_cylinder_add(radius=s[0], depth=2 * s[1], vertices=32); o = bpy.context.object
        for z in (s[1], -s[1]):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=s[0], location=(0, 0, z), segments=32, ring_count=16)
        bpy.ops.object.select_all(action="DESELECT")
        for ob in bpy.context.scene.objects:
            if ob.name.startswith(("Sphere", "Cylinder")) and ob.parent is None and ob.get("placed") is None:
                ob.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.join()
    else:
        return None
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if t != "box":
        bpy.ops.object.shade_smooth()
    o["placed"] = 1
    place(o, g)
    return o


def material_for(g):
    m, rgba, name, t = g["material"], g["rgba"], g["name"], g["type"]
    if name.startswith("patch"):
        return M["patch"]
    if m in M:
        return M[m]
    if m in ("watermat",):
        return M["water"]
    if m in ("grassmat",):
        return M["grass"]
    r, gg, b = rgba[:3]
    if t == "sphere" and ENV in ("forest", "shoreline"):
        return M["rock"]
    if t == "capsule":
        return M["wood"]
    if ENV == "urban" and t == "box" and r > 0.8 and gg > 0.8 and g["size"][2] < 0.01:
        return M["paint"]                                            # lane markings
    if t == "sphere" and r > 0.9 and gg > 0.85:
        return M["lampglow"]
    if r > 0.8 and gg < 0.4:
        return M["sign"]
    if ENV == "shoreline" and t == "box" and abs(r - 0.62) < 0.02:
        return M["wetsand"]
    if max(r, gg, b) < 0.35:
        return M["dark"]
    if t == "cylinder":
        return M["metal"]
    return plain(f"rgba_{len(bpy.data.materials)}", (r ** 2.2, gg ** 2.2, b ** 2.2), rough=0.6)


TREE = None


def tree_instance(g):
    """Replace a simulated trunk (bark cylinder) by a CC0 tree model of the same height at the same place."""
    global TREE
    if TREE is None:
        f = glob.glob(os.path.join(ASSETS, "models", "island_tree_02", "*.gltf"))
        if not f:
            return None
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=f[0])
        objs = [o for o in bpy.data.objects if o not in before]
        coll = bpy.data.collections.new("tree_src")
        for o in objs:
            for c in o.users_collection:
                c.objects.unlink(o)
            coll.objects.link(o)
        zs = [(o.matrix_world @ Vector(v)).z for o in objs if o.type == "MESH" for v in o.bound_box]
        TREE = (coll, max(zs) - min(zs))
    coll, h0 = TREE
    inst = bpy.data.objects.new("tree", None); inst.instance_type = "COLLECTION"; inst.instance_collection = coll
    h = 2 * g["size"][1]
    k = min(max(0.45 * h / max(h0, 1e-3), 1.0), 1.6) * (0.9 + 0.2 * ((hash(tuple(round(x, 1) for x in g['pos'])) % 100) / 100))
    inst.scale = (k, k, k)
    inst.location = (g["pos"][0], g["pos"][1], 0.0)
    inst.rotation_euler = (0, 0, (hash(tuple(round(x, 2) for x in g["pos"])) % 360) * math.pi / 180)
    scn.collection.objects.link(inst)
    return inst


FS = S["floor_size"]
bpy.ops.mesh.primitive_plane_add(size=2 * FS, location=(0, 0, 0)); fl = bpy.context.object; fl.data.materials.append(M["floor"])
for g in S["geoms"]:
    if g["name"] == "floor" or g["type"] == "plane":
        continue
    if ENV == "forest" and g["material"] == "canopy":
        continue                                                     # canopy comes with the tree models
    if ENV == "forest" and g["material"] == "bark" and g["type"] == "cylinder":
        if tree_instance(g) is not None:
            continue
    o = prim(g)
    if o is None:
        continue
    o.data.materials.append(material_for(g))
    if g["material"] in ("watermat",) or (ENV == "shoreline" and g["name"].startswith("patch")):
        o.location.z = max(o.location.z, 0.003)

# ------------------------------------------------------------------ the flown path (blue: flow valid, orange: dropout)
P = S["path"]; Vf = S["valid"]


def path_curve(points, rgb, radius, name):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = radius; cu.bevel_resolution = 4
    sp = cu.splines.new("POLY"); sp.points.add(len(points) - 1)
    for i, p in enumerate(points):
        sp.points[i].co = (p[0], p[1], p[2] if len(p) > 2 else S["pose"]["p"][2], 1)
    ob = bpy.data.objects.new(name, cu); scn.collection.objects.link(ob)
    ob.data.materials.append(plain(name + "_m", rgb, rough=0.35, emit=rgb, emit_strength=0.5))
    return ob


def path_objects(radius):
    objs, seg, cur = [], [P[0]], Vf[0]
    for p, v in zip(P[1:], Vf[1:]):
        seg.append(p)
        if v != cur:
            objs.append(path_curve(seg, (0.02, 0.18, 0.85) if cur else (0.95, 0.22, 0.01), radius, f"path{len(objs)}"))
            seg, cur = [p], v
    objs.append(path_curve(seg, (0.02, 0.18, 0.85) if cur else (0.95, 0.22, 0.01), radius, f"path{len(objs)}"))
    return objs


# ------------------------------------------------------------------ the vehicle (Crazyflie 2 mesh, simulated pose)
def crazyflie():
    d = os.path.join(ASSETS, "crazyflie")
    xml = open(os.path.join(d, "cf2.xml")).read()
    mats = {m.group(1): tuple(float(x) for x in m.group(2).split()) for m in re.finditer(r'<material name="([^"]+)"[^>]*rgba="([^"]+)"', xml)}
    root = bpy.data.objects.new("cf", None); scn.collection.objects.link(root)
    for m in re.finditer(r'<geom[^>]*mesh="(cf2_\d+)"[^>]*material="([^"]+)"', xml):
        before = set(bpy.data.objects)
        bpy.ops.wm.obj_import(filepath=os.path.join(d, "assets", m.group(1) + ".obj"), forward_axis="Y", up_axis="Z")
        for o in [o for o in bpy.data.objects if o not in before]:
            o.data.materials.clear()
            rgba = mats.get(m.group(2), (0.2, 0.2, 0.2, 1))
            o.data.materials.append(plain("cf_" + m.group(2), tuple(c ** 2.2 for c in rgba[:3]), rough=0.35,
                                          metal=0.8 if "gold" in m.group(2) or "chrome" in m.group(2) else 0.0))
            o.parent = root
    q = S["pose"]["q"]
    from mathutils import Quaternion
    root.rotation_mode = "QUATERNION"; root.rotation_quaternion = Quaternion((q[0], q[1], q[2], q[3]))
    root.location = S["pose"]["p"]
    return root


cf = crazyflie()

# ------------------------------------------------------------------ cameras and renders
def camera(c, dof=None):
    cam = bpy.data.cameras.new("cam"); cam.sensor_fit = "VERTICAL"; cam.angle_y = math.radians(c["fovy"])
    cam.clip_start, cam.clip_end = 0.01, 500
    ob = bpy.data.objects.new("cam", cam); scn.collection.objects.link(ob)
    ob.location = Vector(c["position"])
    ob.rotation_euler = (Vector(c["lookat"]) - Vector(c["position"])).to_track_quat("-Z", "Y").to_euler()
    if dof:
        cam.dof.use_dof = True; cam.dof.focus_distance = (Vector(c["lookat"]) - Vector(c["position"])).length; cam.dof.aperture_fstop = dof
    scn.camera = ob
    return ob


if ENV in ("lab", "warehouse"):
    for x, y in ((0, 0), (6, 6), (-6, -6), (6, -6), (-6, 6)):
        bpy.ops.object.light_add(type="AREA", location=(x, y, 4.5)); L = bpy.context.object
        L.data.energy = 350; L.data.size = 3.0; L.visible_camera = False

for view, radius, dof in (("chase", 0.006, 2.8), ("context", 0.02, None), ("top", None, None)):
    for o in [o for o in bpy.data.objects if o.name.startswith("path")]:
        bpy.data.objects.remove(o, do_unlink=True)
    c = S["cameras"][view]
    if view == "top":
        radius = 0.003 * (Vector(c["position"]) - Vector(c["lookat"])).length
        for o in bpy.data.objects:                                    # canopy hidden from the top, as in the simulator's top view
            if o.name.startswith("tree"):
                o.hide_render = True
    if ENV == "forest" and view != "top":
        cp, la = Vector(c["position"]), Vector(c["lookat"])
        for o in bpy.data.objects:
            if o.name.startswith("tree"):
                q = Vector((o.location.x, o.location.y, 0)); a = Vector((cp.x, cp.y, 0)); b = Vector((la.x, la.y, 0))
                ab = b - a; t = max(0.0, min(1.0, (q - a).dot(ab) / max(ab.length_squared, 1e-9)))
                o.hide_render = (q - (a + t * ab)).length < 1.6
    path_objects(radius)
    cam = camera(c, dof)
    scn.render.filepath = os.path.join(OUT, f"{ENV}_{view}.png")
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam, do_unlink=True)
    print("rendered", scn.render.filepath, flush=True)
