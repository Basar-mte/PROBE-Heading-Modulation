"""Composites of the environment renders for the paper.
environments_render: one row per environment with a chase view, a context view and a top view.
dither_strip: six frames across one dither period in one environment (the heading arrow rotates)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrow
from matplotlib.legend_handler import HandlerPatch
from PIL import Image
from probe import plotstyle as ps

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
SN = os.path.join(FIG, "snaps")
ps.setup()
envs = [("lab", "indoor arena with fan bank"), ("warehouse", "warehouse aisles"), ("forest", "forest under canopy"),
        ("urban", "urban street canyon"), ("shoreline", "shoreline transects")]
views = [("chase", "vehicle and path, three-quarter view"), ("context", "along the course"), ("top", "top view with flown path")]


def crop(img, frac_w=1.0, frac_h=1.0, cy=0.5):
    h, w = img.shape[:2]
    cw, ch = int(w * frac_w), int(h * frac_h)
    x0 = (w - cw) // 2
    y0 = int(np.clip(cy * h - ch / 2, 0, h - ch))
    return img[y0:y0 + ch, x0:x0 + cw]


def _arrow_handler(legend=None, orig_handle=None, xdescent=0, ydescent=0, width=10, height=5, fontsize=7, **kw):
    return FancyArrow(0, height / 2, width, 0, width=0.8, head_width=height * 0.75, head_length=height * 0.6,
                      length_includes_head=True, color="#db1419")


def legend(fig, fontsize=6.6):
    handles = [Line2D([], [], color="#2a78d6", lw=2.5), Line2D([], [], color="#eb6834", lw=2.5),
               Line2D([], [], color="#6250d6", marker=">", lw=0, ms=6), FancyArrow(0, 0, 1, 0, color="#db1419")]
    labels = ["flown path, optic flow valid", "flown path, optic-flow dropout", "vehicle heading",
              "wind at that instant (arrow length grows with speed)"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=fontsize,
               handlelength=1.8, columnspacing=1.0, handletextpad=0.5,
               handler_map={FancyArrow: HandlerPatch(patch_func=_arrow_handler)})


fig, axes = plt.subplots(len(envs), len(views), figsize=(7.0, 1.5 * len(envs)))
for i, (e, title) in enumerate(envs):
    for j, (v, vt) in enumerate(views):
        ax = axes[i, j]
        ax.axis("off")
        p = os.path.join(SN, f"{e}_{v}.png")
        if os.path.exists(p):
            img = np.asarray(Image.open(p))
            ax.imshow(crop(img, 0.6, 1.0) if v == "top" else crop(img, 0.8, 0.8, cy=0.52))
        if j == 0:
            ax.text(-0.02, 0.5, title, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=7, color=ps.INK)
        if i == 0:
            ax.set_title(vt, fontsize=7.5, color=ps.INK2)
legend(fig)
fig.subplots_adjust(left=0.04, right=0.995, top=0.96, bottom=0.05, wspace=0.03, hspace=0.06)
ps.save(fig, "environments_render", FIG)

# ------------------------------------------------------------------ dither strip
env_strip = os.environ.get("PROBE_STRIP_ENV", "urban")
frames = [os.path.join(SN, f"{env_strip}_strip_{k}.png") for k in range(6)]
if all(os.path.exists(f) for f in frames):
    fig, axes = plt.subplots(1, 6, figsize=(7.0, 1.75))
    for k, (ax, f) in enumerate(zip(axes, frames)):
        img = np.asarray(Image.open(f))
        ax.imshow(crop(img, 0.55, 0.75, cy=0.5))
        ax.axis("off")
        ax.set_title(f"t = {0.4 * k:.1f} s", fontsize=7, color=ps.INK2)
    legend(fig, fontsize=6.2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.17, wspace=0.03)
    ps.save(fig, "dither_strip", FIG)
print("saved environments_render, dither_strip")
