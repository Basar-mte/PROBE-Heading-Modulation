"""Schematic of the physical mechanism (Introduction figure): heading pose, rotor yaw torque, wind and rotor drag;
why a held heading confounds wind and bias while turning separates them; and how turning during a dropout averages a
body-fixed error. All four panels are schematic (no data)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, Arc
from probe import plotstyle as ps

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
ps.setup()
C_W, C_B, C_D = ps.PALETTE[0], ps.PALETTE[1], ps.PALETTE[2]


def arrow(ax, p0, p1, color=ps.INK, lw=1.4, ms=9, ls="-", z=3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=z))


def quad(ax, psi, c=(0, 0), arm=0.42, r=0.15, alpha=1.0, spin=True, lw=1.8, nose=True, nose_len=0.62, hub=0.07):
    """Top view of an X quadrotor whose nose points along psi (rad); spin arrows alternate CW/CCW."""
    cx, cy = c
    for k, off in enumerate([np.pi / 4, 3 * np.pi / 4, 5 * np.pi / 4, 7 * np.pi / 4]):
        a = psi + off
        x, y = cx + arm * np.cos(a), cy + arm * np.sin(a)
        ax.plot([cx, x], [cy, y], color=ps.INK, lw=lw, alpha=alpha, solid_capstyle="round", zorder=2)
        ax.add_patch(Circle((x, y), r, fill=True, fc="white", ec=ps.INK, lw=0.9, alpha=alpha, zorder=2))
        if spin:
            ccw = k % 2 == 0
            t0, t1 = (20, 300) if ccw else (300, 20)
            ax.add_patch(Arc((x, y), 1.35 * r, 1.35 * r, theta1=min(t0, t1), theta2=max(t0, t1), color=ps.INK2,
                             lw=0.7, zorder=3))
            te = np.radians(t1)
            d = np.array([-np.sin(te), np.cos(te)]) * (1 if ccw else -1)
            p = np.array([x + 0.675 * r * np.cos(te), y + 0.675 * r * np.sin(te)])
            ax.add_patch(FancyArrowPatch(p - 0.02 * d, p + 0.03 * d, arrowstyle="-|>", mutation_scale=5,
                                         color=ps.INK2, lw=0.6, zorder=3))
    ax.add_patch(Circle((cx, cy), hub, color=ps.INK, alpha=alpha, zorder=3))
    if nose:
        ax.add_patch(FancyArrowPatch((cx, cy), (cx + nose_len * np.cos(psi), cy + nose_len * np.sin(psi)), arrowstyle="-|>",
                                     mutation_scale=7, color=ps.INK, lw=1.0, alpha=alpha, zorder=3))


TITLES = []


def set_title(ax, text, **kw):
    TITLES.append((ax, text))


def blank(ax, xl, yl):
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(*xl); ax.set_ylim(*yl)


fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9), gridspec_kw=dict(width_ratios=[1.35, 1.0, 1.0, 1.15]))
TS = dict(fontsize=7.2, color=ps.INK)
LS = dict(fontsize=6.3, color=ps.INK2)

# (a) pose, rotors, wind, and rotor drag in the navigation frame
ax = axes[0]; blank(ax, (-1.5, 1.5), (-1.3, 1.3))
set_title(ax, "(a) heading pose, rotors, and air", **TS)
psi = np.radians(35)
ax.plot([-1.45, 1.45], [0, 0], color=ps.INK3, lw=0.8, ls=(0, (4, 3)), zorder=1)
ax.text(1.45, -0.07, "course", ha="right", va="top", **LS)
quad(ax, psi, arm=0.55, r=0.2, nose=False)
ax.add_patch(FancyArrowPatch((0, 0), (1.05 * np.cos(psi), 1.05 * np.sin(psi)), arrowstyle="-|>", mutation_scale=8,
                             color=ps.INK, lw=1.1, shrinkA=0, shrinkB=0, zorder=4))
ax.text(1.07 * np.cos(psi), 1.07 * np.sin(psi) + 0.03, "nose", ha="left", va="bottom", **LS)
ax.add_patch(Arc((0, 0), 1.7, 1.7, theta1=0, theta2=35, color=ps.INK, lw=0.8))
ax.text(0.9 * np.cos(np.radians(17)), 0.9 * np.sin(np.radians(17)), r"$\psi$", fontsize=8.5, ha="left", va="center")
# wind (world-fixed) and rotor drag -k(v - w), here with v along the course
w = np.array([-0.02, -0.57]); v = np.array([0.80, 0.0])
for x0 in (-1.35, -1.05):
    arrow(ax, (x0, 1.15), (x0 + w[0], 1.15 + w[1]), color=C_W, lw=1.3, ms=8)
ax.text(-1.0, 0.95, r"wind $\mathbf{w}$", ha="left", va="center", color=C_W, fontsize=6.6)
fd = -0.95 * (v - w)
arrow(ax, (0, 0), tuple(fd), color=C_D, lw=1.7, z=4)
ax.text(fd[0] - 0.05, fd[1] - 0.06, "rotor drag\n" + r"$-k(\mathbf{v}-\mathbf{w})$", ha="right", va="top",
        color=C_D, fontsize=6.4)
bb = 0.85 * np.array([np.cos(np.radians(-45)), np.sin(np.radians(-45))])
arrow(ax, (0, 0), tuple(bb), color=C_B, lw=1.6, z=4)
ax.text(bb[0] + 0.04, bb[1] - 0.02, "bias $\\mathbf{b}$\n(body-fixed)", ha="left", va="top", color=C_B, fontsize=6.4)
ax.text(-1.48, -1.28, "rotor torque differences set the yaw rate", ha="left", va="bottom", **LS)

# (b) held heading: the accelerometer sees one constant sum
ax = axes[1]; blank(ax, (-1.05, 1.3), (-1.25, 1.3))
set_title(ax, "(b) held heading", **TS)
quad(ax, np.pi / 2, spin=False)
pw = np.array([0.62, 0.52]); pb = np.array([0.46, -0.52])
arrow(ax, (0, 0), tuple(pw), color=C_W, lw=1.5)
arrow(ax, (0, 0), tuple(pb), color=C_B, lw=1.5)
arrow(ax, (0, 0), tuple(pw + pb), color=ps.INK, lw=1.0, ls=(0, (3, 2)))
ax.plot([pw[0], pw[0] + pb[0]], [pw[1], pw[1] + pb[1]], color=ps.INK3, lw=0.6, ls=":")
ax.plot([pb[0], pw[0] + pb[0]], [pb[1], pw[1] + pb[1]], color=ps.INK3, lw=0.6, ls=":")
ax.text(pw[0] - 0.05, pw[1] + 0.08, r"$kR^{\top}\mathbf{w}$", ha="right", va="bottom", color=C_W, fontsize=6.5)
ax.text(pb[0] - 0.05, pb[1] - 0.08, r"$\mathbf{b}$", ha="right", va="top", color=C_B, fontsize=6.5)
ax.text(pw[0] + pb[0] + 0.04, 0.0, "sum", ha="left", va="center", **LS)
ax.text(0, -1.2, "both constant in the body frame:\nonly their sum is measured", ha="center", va="bottom", **LS)

# (c) turning: the wind term rotates in the body frame, the bias does not
ax = axes[2]; blank(ax, (-1.15, 1.15), (-1.25, 1.3))
set_title(ax, "(c) turning separates them", **TS)
quad(ax, np.pi / 2, spin=False)
for ang, al in [(-40, 0.45), (0, 0.7), (40, 1.0)]:
    a = np.radians(ang)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = R @ pw
    ax.add_patch(FancyArrowPatch((0, 0), tuple(p), arrowstyle="-|>", mutation_scale=8, color=C_W, lw=1.3,
                                 alpha=al, shrinkA=0, shrinkB=0, zorder=3))
ax.add_patch(Arc((0, 0), 2.0, 2.0, theta1=np.degrees(np.arctan2(pw[1], pw[0])) - 40,
                 theta2=np.degrees(np.arctan2(pw[1], pw[0])) + 40, color=C_W, lw=0.7, ls=(0, (2, 2))))
arrow(ax, (0, 0), tuple(pb), color=C_B, lw=1.5)
ax.text(-0.95, 0.95, r"$kR^{\top}\mathbf{w}$" + "\nrotates", ha="left", va="center", color=C_W, fontsize=6.5)
ax.text(pb[0] - 0.05, pb[1] - 0.08, r"$\mathbf{b}$ stays", ha="right", va="top", color=C_B, fontsize=6.5)
ax.text(0, -1.2, "body-frame view of a heading\nchange: wind and bias separate", ha="center", va="bottom", **LS)

# (d) during a dropout: a body-fixed error turns with the heading in the navigation frame
ax = axes[3]; blank(ax, (-1.3, 1.45), (-1.3, 1.3))
set_title(ax, "(d) turning averages body-fixed errors", **TS)
xs = [-0.88, -0.22, 0.44, 1.1]
rows = [(0.45, [0, 0, 0, 0], "held course: the error keeps\none direction and adds up"),
        (-0.72, [0, 90, 180, 270], "turning: the error rotates\nwith the heading and cancels")]
for y, heads, text in rows:
    ax.text(-1.18, y + 0.72, text, ha="left", va="top", **LS)
    for x, h in zip(xs, heads):
        a = np.radians(h)
        quad(ax, a, c=(x, y), arm=0.19, r=0.075, spin=False, lw=1.2, nose_len=0.3, hub=0.04)
        e = 0.34 * np.array([np.cos(a - np.pi / 2), np.sin(a - np.pi / 2)])
        arrow(ax, (x, y), (x + e[0], y + e[1]), color=C_B, lw=1.4, ms=7, z=4)
ax.add_patch(FancyArrowPatch((-1.1, -1.15), (-0.15, -1.15), arrowstyle="-|>", mutation_scale=6, color=ps.INK3,
                             lw=0.6, zorder=1))
ax.text(-0.08, -1.15, "time, no optic flow", ha="left", va="center", fontsize=5.8, color=ps.INK2)

fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.4)
fig.canvas.draw()
ytop = max(a.get_position().y1 for a in axes) + 0.015
for k, (ax_, text) in enumerate(TITLES):
    x0 = ax_.get_position().x0
    fig.text(x0, ytop, text, ha="left", va="bottom", fontsize=7.2, color=ps.INK)
ps.save(fig, "heading_physics", FIG)
print("saved heading_physics")
