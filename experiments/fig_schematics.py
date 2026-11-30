"""Schematic figures: system architecture, the estimation and decision flowcharts,
and the physics of the lock-in (wind rotates in the body frame, bias does not)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon
from probe import plotstyle as ps

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
ps.setup()
C_SENS, C_EST, C_DEC, C_CTL, C_WORLD = ps.PALETTE[0], ps.PALETTE[2], ps.PALETTE[6], ps.PALETTE[1], ps.INK3


def box(ax, xy, w, h, text, color, fs=7, lw=1.0, fill_alpha=0.10, ls="-", text_color=ps.INK, lsp=None):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", linewidth=lw, edgecolor=color,
                       facecolor=(*mcolors.to_rgb(color), fill_alpha), linestyle=ls)
    ax.add_patch(p)
    if lsp is None:
        lsp = 1.5 if text.count("$") >= 4 and "\n" in text else 1.25   # stacked maths needs room for sub/superscripts
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=text_color, linespacing=lsp)
    return (x, y, w, h)


def arrow(ax, p0, p1, color=ps.INK2, lw=1.0, style="-|>", rad=0.0, ms=8, text=None, tpos=0.5, toff=(0, 0.08), fs=6.2, shrinkA=2):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=shrinkA, shrinkB=2)
    ax.add_patch(a)
    if text:
        x = p0[0] + tpos * (p1[0] - p0[0]) + toff[0]
        y = p0[1] + tpos * (p1[1] - p0[1]) + toff[1]
        ax.text(x, y, text, fontsize=fs, color=ps.INK2, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))


def right(b): return (b[0] + b[2], b[1] + b[3] / 2)
def left(b): return (b[0], b[1] + b[3] / 2)
def top(b): return (b[0] + b[2] / 2, b[1] + b[3])
def bottom(b): return (b[0] + b[2] / 2, b[1])


# ------------------------------------------------------------------ system architecture and flowchart (shared drawing kit)
# Both schematics are drawn in inch units (axes = whole figure, 1 data unit = 1 inch), so that font sizes, gaps and
# box sizes are what they will be in print, and the layout is checked for text that leaves its box.
from matplotlib.patches import Patch

TFS, BFS, LFS = 7.0, 6.5, 6.2          # title, body and connector-label font sizes (pt)
LW = 0.8                               # connector line width (pt)


def tint(color, a):
    """Opaque tint of color on white (keeps boxes crisp over lane backgrounds)."""
    r, g, b = mcolors.to_rgb(color)
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    ax._fit = []                       # (text artist, containing shape) for the fit check
    return fig, ax


def node(ax, x, y, w, h, title, body=None, color=ps.INK3, ls="-", lw=0.9, fill=0.09, bfs=BFS, lsp=None, pill=False):
    """Rounded box with a bold title line and a centred body. Returns anchor points."""
    rs = h / 2 if pill else 0.05
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rs}", lw=lw, ec=color,
                                fc=tint(color, fill), ls=ls, zorder=2))
    if body is None:
        t = ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=TFS, fontweight="bold",
                    color=ps.INK, zorder=3)
        ax._fit.append((t, ("rect", x, y, w, h)))
    else:
        t = ax.text(x + w / 2, y + h - 0.055, title, ha="center", va="top", fontsize=TFS, fontweight="bold",
                    color=ps.INK, zorder=3)
        if lsp is None:
            lsp = 1.45 if body.count("$") >= 2 else 1.25
        b = ax.text(x + w / 2, y + (h - 0.055 - 0.13) / 2, body, ha="center", va="center", fontsize=bfs,
                    color=ps.INK, linespacing=lsp, zorder=3)
        ax._fit += [(t, ("rect", x, y, w, h)), (b, ("rect", x, y, w, h))]
    return dict(x=x, y=y, w=w, h=h, cx=x + w / 2, cy=y + h / 2, l=(x, y + h / 2), r=(x + w, y + h / 2),
                t=(x + w / 2, y + h), b=(x + w / 2, y))


def decision(ax, cx, cy, hw, hh, text, color):
    ax.add_patch(Polygon([[cx, cy + hh], [cx + hw, cy], [cx, cy - hh], [cx - hw, cy]], closed=True,
                         fc=tint(color, 0.09), ec=color, lw=0.9, zorder=2))
    t = ax.text(cx, cy, text, ha="center", va="center", fontsize=TFS, fontweight="bold", color=ps.INK, zorder=3)
    ax._fit.append((t, ("diamond", cx, cy, hw, hh)))
    return dict(l=(cx - hw, cy), r=(cx + hw, cy), t=(cx, cy + hh), b=(cx, cy - hh), cx=cx, cy=cy)


def conn(ax, pts, head=True, ls="-", color=ps.INK2):
    """Orthogonal connector through pts; arrow head on the last segment."""
    if len(pts) > 2:
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=color, lw=LW, ls=ls, solid_joinstyle="miter", solid_capstyle="butt", zorder=1)
    a, b = pts[-2], pts[-1]
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>" if head else "-", mutation_scale=7, lw=LW, color=color,
                                 ls=ls, shrinkA=0, shrinkB=0.5, zorder=1))


def tag(ax, x, y, s, ha="center", va="center", rot=0, color=ps.INK2):
    t = ax.text(x, y, s, fontsize=LFS, color=color, ha=ha, va=va, rotation=rot, zorder=3)
    ax._fit.append((t, None))
    return t


def check_fit(fig, ax, name, margin=0.03):
    """Every box text must sit inside its box (with margin, in inches); no two texts may overlap."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    issues, boxes = [], []
    for t, shape in ax._fit:
        if not t.get_text().strip():
            continue
        (x0, y0), (x1, y1) = inv.transform(t.get_window_extent(r).get_points())
        boxes.append((x0, y0, x1, y1, t.get_text()[:30]))
        if shape is None:
            continue
        if shape[0] == "rect":
            _, x, y, w, h = shape
            if x0 < x + margin or x1 > x + w - margin or y0 < y + margin * 0.5 or y1 > y + h - margin * 0.5:
                issues.append(f"text leaves its box: '{t.get_text()[:30]}' ({x0:.2f},{y0:.2f})-({x1:.2f},{y1:.2f})"
                              f" in ({x:.2f},{y:.2f},{w:.2f},{h:.2f})")
        else:
            _, cx, cy, hw, hh = shape
            for px, py in [(x0, y0), (x0, y1), (x1, y0), (x1, y1)]:
                if abs(px - cx) / hw + abs(py - cy) / hh > 1.0:
                    issues.append(f"text leaves its diamond: '{t.get_text()[:30]}'"); break
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if min(a[2], b[2]) - max(a[0], b[0]) > 0.005 and min(a[3], b[3]) - max(a[1], b[1]) > 0.005:
                issues.append(f"overlap: '{a[4]}' / '{b[4]}'")
    print(f"{name}: {'layout OK' if not issues else chr(10).join(issues)}")
    return issues


C_LAYER = [("vehicle and world", C_WORLD), ("sensing", C_SENS), ("estimation", C_EST), ("decision", C_DEC),
           ("actuation", C_CTL)]


# ------------------------------------------------------------------ Fig. arch: closed-loop system architecture
# Grid: the vehicle and world on the left; three rows (sensing and estimation, decision, actuation) of three
# columns, read clockwise: measurements flow right along the top, the decision is taken in the middle row, and the
# command flows left along the bottom back into the vehicle.
X0, WW = 0.0, 1.06                     # world column
CW, G = 1.56, 0.42                     # content column width and gap
cx_ = [WW + G + i * (CW + G) for i in range(3)]
RH, RG, YB = 0.80, 0.30, 0.36          # row height, gap between rows, bottom of the lowest row
ry = {"B": YB, "M": YB + RH + RG, "T": YB + 2 * (RH + RG)}
yc = {k: v + RH / 2 for k, v in ry.items()}
W, H = 7.0, ry["T"] + RH + 0.04
fig, ax = canvas(W, H)

WH = ry["T"] + RH - ry["B"]
world = node(ax, X0, ry["B"], WW, WH, "Vehicle and world", " ", C_WORLD, fill=0.06)
qx = X0 + WW / 2


def wcap(y, s):                        # caption under a pictogram in the world column
    t = ax.text(qx, y, s, ha="center", va="top", fontsize=BFS, color=ps.INK, linespacing=1.2, zorder=3)
    ax._fit.append((t, ("rect", X0, ry["B"], WW, WH)))


# three pictograms, each with its caption: wind, the vehicle (top view), the floor texture with a textureless gap
yw = ry["T"] + RH - 0.36
for dy in (0.05, -0.05):
    ax.add_patch(FancyArrowPatch((X0 + 0.16, yw + dy), (X0 + WW - 0.16, yw + dy), arrowstyle="-|>",
                                 mutation_scale=6, lw=0.9, color=ps.PALETTE[0], shrinkA=0, shrinkB=0, zorder=3))
wcap(yw - 0.11, "wind: mean\nand gusts")
qy, arm, rr = ry["M"] + RH / 2 + 0.17, 0.17, 0.075
for ang in (45, 135, 225, 315):
    a = np.radians(ang)
    ax.plot([qx, qx + arm * np.cos(a)], [qy, qy + arm * np.sin(a)], color=ps.INK2, lw=1.3, zorder=3)
    ax.add_patch(Circle((qx + arm * np.cos(a), qy + arm * np.sin(a)), rr, fc="white", ec=ps.INK2, lw=0.7, zorder=3))
ax.add_patch(Circle((qx, qy), 0.04, color=ps.INK2, zorder=4))
wcap(qy - 0.25, "rigid body,\nrotor drag")
fy0, fh, fx0, fx1, gap = ry["B"] + RH - 0.08, 0.15, X0 + 0.14, X0 + WW - 0.14, (X0 + 0.44, X0 + 0.66)
ax.add_patch(plt.Rectangle((fx0, fy0), fx1 - fx0, fh, fc=tint(ps.INK3, 0.18), ec="none", zorder=3))
ax.add_patch(plt.Rectangle((gap[0], fy0), gap[1] - gap[0], fh, fc="white", ec=ps.INK3, lw=0.5, ls=(0, (2, 1.5)), zorder=3))
rng = np.random.default_rng(3)
for fx in np.arange(fx0 + 0.015, fx1 - 0.03, 0.045):
    if gap[0] - 0.03 < fx < gap[1]:
        continue
    for fy in np.arange(fy0 + 0.015, fy0 + fh - 0.03, 0.045):
        if rng.random() < 0.5:
            ax.add_patch(plt.Rectangle((fx, fy), 0.028, 0.028, color=ps.INK2, lw=0, zorder=4))
wcap(fy0 - 0.06, "floor texture,\nflow dropouts")

sens = node(ax, cx_[0], ry["T"], CW, RH, "Sensors (100 Hz)",
            "IMU $\\mathbf{a}_b=-\\mathbf{k}\\odot\\mathbf{v}_{\\mathrm{air}}+\\mathbf{b}$\n"
            "optic flow and its quality $Q$\nheight; heading from the gyro", C_SENS)
est = node(ax, cx_[1], ry["T"], CW, RH, "Belief: 16-state UKF",
           "$\\mathbf{v},\\,\\mathbf{w}_m,\\,\\mathbf{g},\\,\\mathbf{k},\\,\\mathbf{b},\\,\\mathbf{r},\\,\\mathbf{e},\\,\\mathbf{p}$\n"
           "mean $\\hat{\\mathbf{x}}$, covariance $P$\nunrecoverable variance", C_EST)
law = node(ax, cx_[2], ry["T"], CW, RH, "Laws used prospectively",
           "$\\mathrm{Cov}(\\hat{\\mathbf{w}})=\\sigma^{2}/(Nk^{2}(1-\\rho^{2}))$\n"
           "$\\mathbb{E}|\\delta\\mathbf{p}|^{2}=a_0+a_1\\rho_d^{2}$,  $V_{\\mathrm{res}}$\n"
           "$\\langle|U|^{2}\\rangle\\langle\\dot\\psi^{2}\\rangle\\geq1$", C_DEC)
price = node(ax, cx_[0], ry["M"], CW, RH, "Price of looking",
             "$\\Pi=c_h\\langle\\delta\\psi^{2}\\rangle+c_f\\langle(\\dot\\psi/\\omega_c)^{2}\\rangle+c_e\\,dv^{2}$\n"
             "heading off course, flow\ndegradation, lateral excursion", C_DEC, lsp=1.35)
pol = node(ax, cx_[1], ry["M"], CW, RH, "Probing policies",
           "two-role rule: price + value\ngated carousel: hold, then turn\nspin or reciprocating turn", C_DEC, lw=1.5)
val = node(ax, cx_[2], ry["M"], CW, RH, "Value of the estimate",
           "before: $\\mu\\,h_{\\mathrm{eff}}\\,T_d^{2}\\,P_{\\mathrm{dr}}(P')$\n"
           "during: $\\mu\\,(T_c^{2}/2)^{2}\\sigma_\\beta^{2}J_0(A)^{2}$\n$h_{\\mathrm{eff}}$ from the flow quality $Q$", C_DEC)
ctl = node(ax, cx_[0], ry["B"], CW, RH, "Controller (100 Hz)",
           "position to geometric attitude\nwith drag feed-forward\nflies on the estimate $\\hat{\\mathbf{p}}$", C_CTL)
ref = node(ax, cx_[1], ry["B"], CW, RH, "Heading reference",
           "$\\psi_{\\mathrm{ref}}=$ course + chosen motion\nprojected to the feasible set\n"
           "$|\\ddot\\psi|\\leq20$ rad/s$^{2}$,  $|\\dot\\psi|\\leq4$ rad/s", C_CTL)
sac = node(ax, cx_[2], ry["B"], CW, RH, "Learned residual",
           "optional comparator (SAC)\nadds $(\\Delta A,\\,\\Delta\\log\\omega,\\,\\Delta dv)$\n"
           "reward $-$(price + $\\lambda\\,$drift)", C_DEC, ls=(0, (4, 2.5)))

gx = [WW + G / 2] + [cx_[i] + CW + G / 2 for i in range(2)]           # centres of the vertical gaps
conn(ax, [world["r"][0:1] + (yc["T"],), sens["l"]])
conn(ax, [sens["r"], est["l"]])
conn(ax, [est["r"], law["l"]]);  tag(ax, gx[2], yc["T"] + 0.03, "$\\hat{\\mathbf{x}},\\,P$", va="bottom")
conn(ax, [law["b"], val["t"]]);  tag(ax, law["cx"] + 0.05, ry["M"] + RH + RG / 2, "$P'$", ha="left")
conn(ax, [est["b"], pol["t"]]);  tag(ax, est["cx"] + 0.05, ry["M"] + RH + RG / 2, "$P$, flow flag", ha="left")
conn(ax, [price["r"], pol["l"]]); tag(ax, gx[1], yc["M"] + 0.03, "price", va="bottom")
conn(ax, [val["l"], pol["r"]]);   tag(ax, gx[2], yc["M"] + 0.03, "value", va="bottom")
conn(ax, [pol["b"], ref["t"]]);   tag(ax, pol["cx"] + 0.05, ry["B"] + RH + RG / 2, "chosen motion", ha="left")
conn(ax, [sac["l"], ref["r"]], ls=(0, (3, 2)));  tag(ax, gx[2], yc["B"] + 0.03, "residual", va="bottom")
conn(ax, [ref["l"], ctl["r"]]);   tag(ax, gx[1], yc["B"] + 0.03, "$\\psi_{\\mathrm{ref}}$", va="bottom")
conn(ax, [ctl["l"], (WW, yc["B"])]); tag(ax, gx[0], yc["B"] + 0.04, "thrust,\ntorque", va="bottom")
handles = [Patch(fc=tint(c, 0.09), ec=c, lw=0.9, label=n) for n, c in C_LAYER]
handles.append(Patch(fc="white", ec=ps.INK2, lw=0.9, ls=(0, (3, 2)), label="optional comparator"))
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(W / 2, -0.02), bbox_transform=ax.transData,
          ncol=len(handles), frameon=False, fontsize=BFS, handlelength=1.6, handleheight=0.9, columnspacing=1.4,
          handletextpad=0.5, borderaxespad=0)
check_fit(fig, ax, "architecture")
ps.save(fig, "architecture", FIG)


# ------------------------------------------------------------------ Fig. flow: estimation tick and two-role decision step
# Two swimlanes. Each lane runs top to bottom, branches on the optic-flow flag into two side-by-side boxes and
# merges again; the formulas in the right lane are those of Algorithm 1.
W, H = 7.0, 4.47
fig, ax = canvas(W, H)
LX0, LX1 = 0.33, 2.94                  # left-lane boxes
RX0, RX1 = 3.46, 6.89                  # right-lane boxes
XLOOP, XYES, YBUS = 0.10, 3.20, 0.07
for (a, b), c in [((0.22, 3.05), C_EST), ((3.35, W), C_DEC)]:
    ax.add_patch(FancyBboxPatch((a, 0.15), b - a, H - 0.15, boxstyle="round,pad=0,rounding_size=0.08", lw=0,
                                fc=tint(c, 0.045), zorder=0))
lc, rc = (LX0 + LX1) / 2, (RX0 + RX1) / 2
for x, s in [(lc, "Estimation tick (every 10 ms)"), (rc, "Two-role decision step (every 0.5 s, Algorithm 1)")]:
    t = ax.text(x, H - 0.135, s, ha="center", va="center", fontsize=7.6, fontweight="bold", color=ps.INK, zorder=3)
    ax._fit.append((t, None))

# left lane
LW_ = LX1 - LX0
L1 = node(ax, LX0, 3.80, LW_, 0.38, "Read the IMU",
          "$\\mathbf{a}_b$ and gyro; attitude $\\hat R$ with the bias-absorbing tilt", C_SENS)
L2 = node(ax, LX0, 3.25, LW_, 0.38, "UKF predict",
          "$\\dot{\\mathbf{v}}=f_T\\hat{\\mathbf{t}}_z+B\\,(\\mathbf{b}+\\mathbf{e}-\\mathbf{k}\\odot B^{\\top}"
          "(\\mathbf{v}-\\mathbf{w}_m-\\mathbf{g}))$", C_EST)
L3 = node(ax, LX0, 2.70, LW_, 0.38, "Accelerometer update",
          "$\\mathbf{a}_b=-\\mathbf{k}\\odot B^{\\top}(\\mathbf{v}-\\mathbf{w}_m-\\mathbf{g})+\\mathbf{b}+\\mathbf{n}$", C_EST)
bw = (LW_ - 0.13) / 2
L4a = node(ax, LX0, 1.44, bw, 0.56, "Flow update",
           "$\\mathbf{z}_f=B^{\\top}\\mathbf{v}+\\omega_z\\times\\mathbf{r}$\non reacquisition it\n"
           "corrects $\\hat{\\mathbf{p}}$ through $P_{pv}$", C_EST, lsp=1.3)
L4b = node(ax, LX1 - bw, 1.44, bw, 0.56, "Dead reckoning",
           "no flow update;\ndrag model and inertia\ncarry $\\hat{\\mathbf{v}}$ and $\\hat{\\mathbf{p}}$", C_EST, lsp=1.3)
D1 = decision(ax, lc, 2.36, L4b["cx"] - lc, 0.20, "Optic flow valid?", C_SENS)
L5 = node(ax, LX0, 0.77, LW_, 0.50, "Control (every tick)",
          "the controller flies on $\\hat{\\mathbf{p}}$; in a dropout the gated\n"
          "carousel (Algorithm 2) sets $\\psi_{\\mathrm{ref}}$", C_CTL, lsp=1.35)
D2 = decision(ax, lc, 0.42, L4b["cx"] - lc, 0.20, "0.5 s elapsed?", C_WORLD)
conn(ax, [L1["b"], L2["t"]]); conn(ax, [L2["b"], L3["t"]]); conn(ax, [L3["b"], D1["t"]])
conn(ax, [D1["l"], L4a["t"]]); tag(ax, D1["l"][0] - 0.05, D1["cy"] - 0.14, "yes", ha="right")
conn(ax, [D1["r"], L4b["t"]]); tag(ax, D1["r"][0] + 0.05, D1["cy"] - 0.14, "no", ha="left")
conn(ax, [L4a["b"], (L4a["cx"], L5["y"] + L5["h"])]); conn(ax, [L4b["b"], (L4b["cx"], L5["y"] + L5["h"])])
conn(ax, [L5["b"], D2["t"]])
conn(ax, [D2["l"], (XLOOP, D2["cy"]), (XLOOP, L1["cy"]), L1["l"]]); tag(ax, D2["l"][0] - 0.05, D2["cy"] + 0.04, "no", ha="right", va="bottom")
tag(ax, XLOOP - 0.035, (D2["cy"] + L1["cy"]) / 2, "next tick", rot=90, ha="right")

# right lane
RW_ = RX1 - RX0
R1 = node(ax, RX0, 3.80, RW_, 0.38, "Read the belief and the route",
          "$P_8$ on $(\\mathbf{w},\\mathbf{b},\\mathbf{k},\\mathbf{e})$, $\\hat k$, flow flag and quality $Q$, "
          "next turn $(\\theta,d)$", C_EST)
iw = 1.95
Ra = node(ax, RX0, 2.12, iw, 0.92, "Information role",
          "for each $(A,\\omega,dv)\\in\\mathcal{C}\\cap\\mathcal{U}$:\n$P'=(P_8^{-1}+I_{\\mathrm{probe}})^{-1}$\n"
          "$V=(1-p_t)P_{\\mathrm{dr}}(P',\\psi)+p_tP_{\\mathrm{dr}}(P',\\psi+\\theta)$\n"
          "$\\mathcal{J}=\\Pi+h_{\\mathrm{eff}}(\\mu T_d^{2}V+C)$; fly $\\mathrm{arg\\,min}\\,\\mathcal{J}$", C_DEC, lsp=1.5)
Rb = node(ax, RX0 + iw + 0.12, 2.12, RW_ - iw - 0.12, 0.92, "Carouselling role",
          "$\\sigma_\\beta^{2}=\\frac{1}{2}\\mathrm{tr}(P_{bb}+P_{ee}+2P_{be})$\n"
          "$A_d=\\mathrm{arg\\,min}_{A}\\ c_hA^{2}/2$\n"
          "$+\\ \\mu(T_c^{2}/2)^{2}\\sigma_\\beta^{2}J_0(A)^{2}$\nfly $(A_d,\\ \\omega_{\\max}(A_d),\\ 0)$", C_DEC, lsp=1.5)
dcx = (Ra["cx"] + Rb["cx"]) / 2
D3 = decision(ax, dcx, 3.43, Rb["cx"] - dcx, 0.20, "Optic flow valid?", C_SENS)
R3 = node(ax, RX0, 1.50, RW_, 0.38, "Learned residual (optional)",
          "soft actor-critic adds $(\\Delta A,\\,\\Delta\\log\\omega,\\,\\Delta dv)$; off for the two-role rule", C_DEC,
          ls=(0, (4, 2.5)))
R4 = node(ax, RX0, 0.77, RW_, 0.50, "Project and command",
          "$(A,\\omega,dv)\\in\\mathcal{U}$:  $A\\omega^{2}\\leq20$ rad/s$^{2}$,  $A\\omega\\leq4$ rad/s\n"
          "$\\psi_{\\mathrm{ref}}=$ course $+\\,A\\sin\\phi$ for the next 50 ticks", C_CTL, lsp=1.35)
R5 = node(ax, rc - 0.95, 0.25, 1.9, 0.34, "Next estimation tick", None, C_WORLD, pill=True)
conn(ax, [(dcx, R1["y"]), D3["t"]])
conn(ax, [D3["l"], Ra["t"]]); tag(ax, D3["l"][0] - 0.05, D3["cy"] - 0.14, "yes", ha="right")
conn(ax, [D3["r"], Rb["t"]]); tag(ax, D3["r"][0] + 0.05, D3["cy"] - 0.14, "no", ha="left")
conn(ax, [Ra["b"], (Ra["cx"], R3["y"] + R3["h"])]); conn(ax, [Rb["b"], (Rb["cx"], R3["y"] + R3["h"])])
conn(ax, [R3["b"], R4["t"]]); conn(ax, [R4["b"], R5["t"]])
# lane crossings: "0.5 s elapsed? yes" enters the decision step; the end of the step returns to the next tick
conn(ax, [D2["r"], (XYES, D2["cy"]), (XYES, R1["cy"]), R1["l"]]); tag(ax, D2["r"][0] + 0.05, D2["cy"] + 0.04, "yes", ha="left", va="bottom")
conn(ax, [R5["b"], (rc, YBUS), (XLOOP, YBUS), (XLOOP, D2["cy"])], head=False)
ax.add_patch(FancyArrowPatch((1.9, YBUS), (1.6, YBUS), arrowstyle="-|>", mutation_scale=7, lw=LW, color=ps.INK2,
                             shrinkA=0, shrinkB=0, zorder=1))
ax.plot([XLOOP], [D2["cy"]], "o", ms=2.6, color=ps.INK2, zorder=2)
check_fit(fig, ax, "flowcharts")
ps.save(fig, "flowcharts", FIG)


# ------------------------------------------------------------------ physics: why the heading must move
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
ax = axes[0]
ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.25, 1.35); ax.set_ylim(-1.0, 1.45)
ax.set_title("constant heading: wind and bias\nproduce the same constant signal", fontsize=7, color=ps.INK2)
ax.add_patch(Circle((0, 0), 0.08, color=ps.INK))
for ang in [45, 135, 225, 315]:
    a = np.radians(ang)
    ax.plot([0, 0.45 * np.cos(a)], [0, 0.45 * np.sin(a)], color=ps.INK, lw=2)
    ax.add_patch(Circle((0.45 * np.cos(a), 0.45 * np.sin(a)), 0.16, fill=False, color=ps.INK, lw=1))
arrow(ax, (0, 0), (0.0, 1.1), color=ps.PALETTE[0], lw=1.6, ms=10)
ax.text(0.1, 0.75, "$kR^{\\top}\\mathbf{w}$\n(world-fixed)", fontsize=6.3, color=ps.INK2, ha="left", va="center")
arrow(ax, (0, 0), (0.95, -0.5), color=ps.PALETTE[1], lw=1.6, ms=10)
ax.text(0.55, -0.85, "$\\mathbf{b}$ (body-fixed)", fontsize=6.3, color=ps.INK2, ha="left", va="top")
ax = axes[1]
ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.25, 1.35); ax.set_ylim(-1.0, 1.45)
ax.set_title("heading dither: the wind term rotates\nin the body frame, the bias does not", fontsize=7, color=ps.INK2)
for ang, alpha in [(-30, 0.35), (0, 0.6), (30, 1.0)]:
    a0 = np.radians(ang)
    for ang2 in [45, 135, 225, 315]:
        a = np.radians(ang2) + a0
        ax.plot([0, 0.45 * np.cos(a)], [0, 0.45 * np.sin(a)], color=ps.INK, lw=1.5, alpha=alpha)
        ax.add_patch(Circle((0.45 * np.cos(a), 0.45 * np.sin(a)), 0.16, fill=False, color=ps.INK, lw=0.8, alpha=alpha))
    arrow(ax, (0, 0), (1.1 * np.sin(a0), 1.1 * np.cos(a0)), color=ps.PALETTE[0], lw=1.4, ms=9)
arrow(ax, (0, 0), (0.95, -0.5), color=ps.PALETTE[1], lw=1.6, ms=10)
ax.text(0.0, -0.92, "body-frame picture, heading $\\pm A$", fontsize=6.3, color=ps.INK2, ha="center", va="top")
ax = axes[2]
t = np.linspace(0, 4, 400)
A = np.radians(30); om = 2 * np.pi * 0.5
wind = 0.3 * 1.5 * np.cos(np.radians(50) - A * np.sin(om * t))
bias = 0.1 * np.ones_like(t)
ax.plot(t, wind + bias, color=ps.INK, lw=1.2, label="accelerometer channel (noise-free)")
ax.plot(t, bias, color=ps.PALETTE[1], lw=1.2, ls="--", label="bias: constant (DC)")
ax.plot(t, wind, color=ps.PALETTE[0], lw=1.2, label="wind term: lines at $\\omega$ and $2\\omega$")
ax.set_xlabel("time (s)"); ax.set_ylabel("specific force (m/s²)")
ax.set_title("lock-in: demodulate at the dither frequency", fontsize=7, color=ps.INK2)
ps.bottom_legend(fig, ncol=3, fontsize=6.8)
fig.tight_layout(rect=(0, 0.12, 1, 1))
ps.save(fig, "physics", FIG)
print("saved architecture, flowcharts, physics")
