"""Figure 'environments_render_compact': the photoreal renders (figures/photoreal/<env>_<view>.png,
experiments/blender_render.py) in a compact layout for the length-limited manuscript: five columns
(environments) x two rows (close-up chase view, top view of the flown path). The full three-view version
is figures/environments_render.{pdf,png} (experiments/fig_photoreal_envs.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
PR = os.path.join(ROOT, "figures", "photoreal")
ENVS = [("lab", "indoor arena"), ("warehouse", "warehouse"), ("forest", "forest"), ("urban", "urban canyon"), ("shoreline", "shoreline")]
VIEWS = [("chase", "vehicle"), ("top", "top view")]

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from probe import plotstyle as ps
    ps.setup()
    fig, axes = plt.subplots(len(VIEWS), len(ENVS), figsize=(7.0, 2.08))
    fig.subplots_adjust(left=0.035, right=0.998, top=0.915, bottom=0.115, wspace=0.03, hspace=0.03)
    for j, (env, elab) in enumerate(ENVS):
        for i, (view, vlab) in enumerate(VIEWS):
            ax = axes[i, j]
            f = os.path.join(PR, f"{env}_{view}.png")
            if os.path.exists(f):
                im = Image.open(f).convert("RGB")
                im.thumbnail((900, 506))
                ax.imshow(np.asarray(im))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(elab, fontsize=8, pad=3)
            if j == 0:
                ax.set_ylabel(vlab, fontsize=8, labelpad=3)
    handles = [Line2D([], [], color="#0b2fd9", lw=2.2, label="flown path, optic flow valid"),
               Line2D([], [], color="#f23803", lw=2.2, label="flown path, optic-flow dropout")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.savefig(os.path.join(ROOT, "figures", "environments_render_compact.pdf"), dpi=300)
    fig.savefig(os.path.join(ROOT, "figures", "environments_render_compact.png"), dpi=200)
    print("saved figures/environments_render_compact.{pdf,png}")
