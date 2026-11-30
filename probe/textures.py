"""Procedural PNG textures for the MuJoCo scenes (no external assets needed)."""
import os
import numpy as np
from scipy.ndimage import zoom, gaussian_filter
from PIL import Image

ASSETS = os.path.join(os.path.dirname(__file__), "..", "assets", "textures")


def value_noise(size, octaves=5, persistence=0.55, base=4, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size))
    amp, total = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        if n > size:
            break
        g = rng.random((n, n))
        g = np.pad(g, ((0, 1), (0, 1)), mode="wrap")
        z = zoom(g, (size + 1) / (n + 1), order=3)[:size, :size]
        out += amp * z
        total += amp
        amp *= persistence
    out /= total
    out = (out - out.min()) / (out.max() - out.min() + 1e-9)
    return out


def _save(name, rgb):
    os.makedirs(ASSETS, exist_ok=True)
    img = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    path = os.path.join(ASSETS, name + ".png")
    Image.fromarray(img).save(path)
    return path


def _mix(a, b, t):
    return a * (1 - t[..., None]) + b * t[..., None]


def concrete(size=1024, seed=1):
    n = value_noise(size, 6, 0.6, 4, seed)
    f = value_noise(size, 8, 0.5, 64, seed + 1)
    base = np.array([0.62, 0.61, 0.58])
    dark = np.array([0.48, 0.47, 0.45])
    rgb = _mix(base, dark, 0.6 * n + 0.4 * f)
    # expansion joints
    for p in np.linspace(0, size, 5)[1:-1].astype(int):
        rgb[p - 2:p + 2, :] *= 0.75
        rgb[:, p - 2:p + 2] *= 0.75
    return _save("concrete", rgb)


def polished_concrete(size=1024, seed=2):
    n = value_noise(size, 4, 0.5, 4, seed)
    base = np.array([0.70, 0.70, 0.69])
    dark = np.array([0.60, 0.60, 0.60])
    return _save("polished_concrete", _mix(base, dark, 0.5 * n))


def asphalt(size=1024, seed=3):
    f = value_noise(size, 9, 0.5, 128, seed)
    n = value_noise(size, 4, 0.6, 4, seed + 1)
    base = np.array([0.30, 0.30, 0.31])
    light = np.array([0.42, 0.42, 0.42])
    return _save("asphalt", _mix(base, light, 0.7 * f + 0.3 * n))


def leaf_litter(size=1024, seed=4):
    rng = np.random.default_rng(seed)
    f1 = value_noise(size, 8, 0.55, 32, seed)
    f2 = value_noise(size, 7, 0.55, 16, seed + 1)
    f3 = value_noise(size, 5, 0.6, 4, seed + 2)
    brown = np.array([0.36, 0.25, 0.14])
    orange = np.array([0.55, 0.36, 0.16])
    green = np.array([0.30, 0.38, 0.17])
    dark = np.array([0.18, 0.13, 0.08])
    rgb = _mix(brown, orange, f1)
    rgb = _mix(rgb, green, 0.5 * f2 ** 2)
    rgb = _mix(rgb, dark, 0.5 * (1 - f3))
    # twigs
    for _ in range(60):
        x0, y0 = rng.integers(0, size, 2)
        ang = rng.uniform(0, np.pi)
        L = rng.integers(20, 80)
        for s in range(L):
            x = int(x0 + s * np.cos(ang)) % size
            y = int(y0 + s * np.sin(ang)) % size
            rgb[y, x] = dark * 0.8
    return _save("leaf_litter", rgb)


def sand(size=1024, seed=5):
    f = value_noise(size, 8, 0.5, 64, seed)
    y = np.linspace(0, 1, size)[:, None]
    ripples = 0.5 + 0.5 * np.sin(2 * np.pi * (y * 40 + 0.15 * value_noise(size, 3, 0.5, 4, seed + 1)))
    base = np.array([0.80, 0.72, 0.56])
    dark = np.array([0.68, 0.60, 0.46])
    g = value_noise(size, 9, 0.5, 128, seed + 2)
    return _save("sand", _mix(base, dark, 0.15 * ripples + 0.35 * f + 0.4 * g))


def water(size=1024, seed=6):
    f = value_noise(size, 6, 0.6, 8, seed)
    g = gaussian_filter(value_noise(size, 4, 0.5, 4, seed + 1), 3)
    deep = np.array([0.12, 0.30, 0.42])
    light = np.array([0.30, 0.52, 0.62])
    return _save("water", _mix(deep, light, 0.5 * f + 0.5 * g))


def grass(size=1024, seed=7):
    f = value_noise(size, 9, 0.5, 64, seed)
    base = np.array([0.30, 0.45, 0.18])
    dark = np.array([0.18, 0.30, 0.10])
    return _save("grass", _mix(base, dark, f))


def brick(size=1024, seed=8):
    rng = np.random.default_rng(seed)
    rgb = np.ones((size, size, 3)) * np.array([0.78, 0.76, 0.72])  # mortar
    bh, bw = size // 16, size // 8
    for r in range(16):
        off = (bw // 2) if r % 2 else 0
        for c in range(-1, 9):
            x0 = c * bw + off + 3
            y0 = r * bh + 3
            col = np.array([0.55, 0.28, 0.22]) * rng.uniform(0.85, 1.1)
            rgb[max(y0, 0):y0 + bh - 6, max(x0, 0):x0 + bw - 6] = col
    n = value_noise(size, 7, 0.5, 32, seed)
    return _save("brick", rgb * (0.85 + 0.3 * n[..., None]))


def plaster(size=512, seed=9):
    n = value_noise(size, 5, 0.5, 8, seed)
    return _save("plaster", _mix(np.array([0.90, 0.90, 0.88]), np.array([0.82, 0.82, 0.80]), n))


def glass_facade(size=512, seed=10):
    rgb = np.ones((size, size, 3)) * np.array([0.35, 0.45, 0.55])
    for y in range(0, size, size // 10):
        rgb[y:y + 4, :] = [0.2, 0.2, 0.22]
    for x in range(0, size, size // 6):
        rgb[:, x:x + 4] = [0.2, 0.2, 0.22]
    n = value_noise(size, 3, 0.5, 4, seed)
    return _save("glass_facade", rgb * (0.8 + 0.4 * n[..., None]))


def lab_mat(size=1024, seed=11):
    f = value_noise(size, 8, 0.5, 64, seed)
    n = value_noise(size, 4, 0.6, 4, seed + 1)
    base = np.array([0.42, 0.44, 0.47])
    light = np.array([0.56, 0.58, 0.60])
    rgb = _mix(base, light, 0.7 * f + 0.3 * n)
    # printed random dot pattern used on flow-deck test mats
    rng = np.random.default_rng(seed + 2)
    for _ in range(4000):
        x, y = rng.integers(0, size - 3, 2)
        rgb[y:y + 3, x:x + 3] = np.array([0.15, 0.15, 0.17])
    return _save("lab_mat", rgb)


def shelf_metal(size=256, seed=12):
    n = value_noise(size, 4, 0.5, 4, seed)
    return _save("shelf_metal", _mix(np.array([0.25, 0.45, 0.70]), np.array([0.18, 0.35, 0.58]), n))


def cardboard(size=256, seed=13):
    n = value_noise(size, 5, 0.5, 8, seed)
    return _save("cardboard", _mix(np.array([0.72, 0.56, 0.36]), np.array([0.60, 0.46, 0.28]), n))


def bark(size=256, seed=14):
    n = value_noise(size, 6, 0.6, 8, seed)
    y = np.linspace(0, 1, size)[None, :]
    stripes = 0.5 + 0.5 * np.sin(2 * np.pi * y * 30)
    return _save("bark", _mix(np.array([0.40, 0.30, 0.20]), np.array([0.22, 0.16, 0.10]), 0.6 * n + 0.4 * stripes))


def canopy(size=256, seed=15):
    n = value_noise(size, 6, 0.55, 8, seed)
    return _save("canopy", _mix(np.array([0.20, 0.42, 0.16]), np.array([0.10, 0.26, 0.08]), n))


def all_textures():
    paths = {}
    for fn in [concrete, polished_concrete, asphalt, leaf_litter, sand, water, grass, brick, plaster, glass_facade,
               lab_mat, shelf_metal, cardboard, bark, canopy]:
        p = fn()
        paths[os.path.splitext(os.path.basename(p))[0]] = p
    return paths


if __name__ == "__main__":
    print(all_textures())
