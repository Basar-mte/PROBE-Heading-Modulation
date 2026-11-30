"""Figure 'environments_render' from the photoreal renders (figures/photoreal/<env>_<view>.png, experiments/blender_render.py):
five rows (environments) x three columns (close-up chase view, view along the course, top view of the flown path).
The earlier MuJoCo version is kept as figures/environments_render_mujoco.{pdf,png}."""
import os, sys, shutil
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
PR = os.path.join(ROOT, "figures", "photoreal")
ENVS = [("lab", "indoor arena"), ("warehouse", "warehouse"), ("forest", "forest"), ("urban", "urban canyon"), ("shoreline", "shoreline")]
VIEWS = [("chase", "vehicle"), ("context", "along the course"), ("top", "top view, flown path")]

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from probe import plotstyle as ps
    ps.setup()
    for ext in ("pdf", "png"):
        src = os.path.join(ROOT, "figures", "environments_render." + ext)
        dst = os.path.join(ROOT, "figures", "environments_render_mujoco." + ext)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
    fig, axes = plt.subplots(len(ENVS), 3, figsize=(7.0, 7.0))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.965, bottom=0.05, wspace=0.025, hspace=0.04)
    for i, (env, lab) in enumerate(ENVS):
        for j, (view, vlab) in enumerate(VIEWS):
            ax = axes[i, j]
            f = os.path.join(PR, f"{env}_{view}.png")
            if os.path.exists(f):
                im = Image.open(f).convert("RGB")
                im.thumbnail((1200, 675))
                ax.imshow(np.asarray(im))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(vlab, fontsize=7.5, pad=3)
        axes[i, 0].set_ylabel(lab, fontsize=7.5, labelpad=4)
    handles = [Line2D([], [], color="#0b2fd9", lw=2.2, label="flown path, optic flow valid"),
               Line2D([], [], color="#f23803", lw=2.2, label="flown path, optic-flow dropout")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(ROOT, "figures", "environments_render.pdf"), dpi=300)
    fig.savefig(os.path.join(ROOT, "figures", "environments_render.png"), dpi=200)
    print("saved figures/environments_render.{pdf,png}")
