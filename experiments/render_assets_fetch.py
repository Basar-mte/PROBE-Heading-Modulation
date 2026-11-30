"""Download the open-licence assets used by the photoreal renders (outside the synced project folder):
  - Poly Haven (CC0): HDRIs (2k .hdr), PBR textures (2k diffuse / normal (GL) / roughness), one tree model (glTF, 1k)
  - MuJoCo Menagerie bitcraze_crazyflie_2 (Apache-2.0): visual meshes cf2_0..6.obj and cf2.xml
Writes %LOCALAPPDATA%/probe_render/assets/... and manifest.json (asset, source URL, licence)."""
import os, json, time, urllib.request

BASE = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "probe_render", "assets")
UA = {"User-Agent": "probe-render/1.0"}
HDRIS = {"lab": "aerodynamics_workshop", "warehouse": "empty_warehouse_01", "forest": "forest_slope",
         "urban": "german_town_street", "shoreline": "fish_hoek_beach"}
TEXTURES = ["concrete_floor_worn_001", "concrete_floor_painted", "forest_leaves_02", "bark_brown_02", "asphalt_02",
            "brick_4", "brick_pavement", "coast_sand_01", "grass_path_2", "rock_face_01" if False else "aerial_grass_rock",
            "bark_willow", "blue_metal_plate", "concrete_block_wall", "brushed_concrete"]
MODELS = ["island_tree_02", "cardboard_box_01", "coast_rocks_01"]
MENAGERIE = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/bitcraze_crazyflie_2/"


def get(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(dest + ".part", "wb") as f:
                while True:
                    c = r.read(1 << 20)
                    if not c:
                        break
                    f.write(c)
            os.replace(dest + ".part", dest)
            return
        except Exception as e:
            print("  retry", url, repr(e), flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(url)


def ph_files(asset):
    with urllib.request.urlopen(urllib.request.Request(f"https://api.polyhaven.com/files/{asset}", headers=UA), timeout=120) as r:
        return json.load(r)


if __name__ == "__main__":
    man = []
    for env, h in HDRIS.items():
        f = ph_files(h)
        url = f["hdri"]["2k"]["hdr"]["url"]
        get(url, os.path.join(BASE, "hdri", h + "_2k.hdr"))
        man.append(dict(asset=h, kind="hdri", env=env, url=url, licence="CC0 (Poly Haven)"))
        print("hdri", h, flush=True)
    for t in TEXTURES:
        f = ph_files(t)
        for key, name in (("Diffuse", "diff"), ("nor_gl", "nor_gl"), ("Rough", "rough")):
            if key not in f:
                continue
            res = "2k" if "2k" in f[key] else sorted(f[key])[0]
            fmt = "jpg" if "jpg" in f[key][res] else sorted(f[key][res])[0]
            url = f[key][res][fmt]["url"]
            get(url, os.path.join(BASE, "tex", t, f"{name}.{fmt}"))
        man.append(dict(asset=t, kind="texture", url=f"https://polyhaven.com/a/{t}", licence="CC0 (Poly Haven)"))
        print("texture", t, flush=True)
    for m in MODELS:
        f = ph_files(m)
        g = f["gltf"]["1k"]["gltf"]
        get(g["url"], os.path.join(BASE, "models", m, os.path.basename(g["url"])))
        for rel, inc in g.get("include", {}).items():
            get(inc["url"], os.path.join(BASE, "models", m, rel))
        man.append(dict(asset=m, kind="model", url=f"https://polyhaven.com/a/{m}", licence="CC0 (Poly Haven)"))
        print("model", m, flush=True)
    for fn in ["cf2.xml", "LICENSE"] + [f"assets/cf2_{i}.obj" for i in range(7)]:
        get(MENAGERIE + fn, os.path.join(BASE, "crazyflie", fn))
    man.append(dict(asset="bitcraze_crazyflie_2", kind="mesh", url=MENAGERIE, licence="Apache-2.0 (MuJoCo Menagerie)"))
    json.dump(man, open(os.path.join(BASE, "manifest.json"), "w"), indent=1)
    print("done", BASE, flush=True)
