"""Figure 'overview' (system overview): the system as a closed loop of six panels built from the study's own renders and data.
  1 vehicle and world       MuJoCo chase render (shoreline): the vehicle, its path (blue: flow valid, orange: dropout), wind
  2 onboard sensing         what the downward camera sees: textured floor (flow valid) and water (flow lost)
  3 state estimation        one recorded corridor flight: position error through a dropout, original filter against
                            the position-state filter (exp13), which corrects at reacquisition
  4 turn decision           exact-model residual drift of each heading motion relative to holding the course (exp17)
  5 heading actuation       headings flown by the vehicle's own tracker: dither, reciprocating full turn, spin
  6 closed-loop outcome     MuJoCo top view (shoreline): flown path and dropout segments
No numbers inside the figure; one-line legend at the bottom. Writes figures/architecture.{pdf,png}
(the earlier box diagram is kept as figures/architecture_boxes.{pdf,png})."""
import os, sys, json, shutil
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
SN = os.path.join(ROOT, "figures", "snaps")
PR = os.path.join(ROOT, "figures", "photoreal")   # path-traced renders of the simulated scenes (experiments/blender_render.py)


def crop_pr(name, box):
    from PIL import Image
    im = Image.open(os.path.join(PR, name + ".png")).convert("RGB")
    return np.asarray(im.crop(box))


def crop(name, box):
    from PIL import Image
    im = Image.open(os.path.join(SN, name + ".png")).convert("RGB")
    return np.asarray(im.crop(box))


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from probe import plotstyle as ps
    from experiments.exp17_theory import tracker_heading
    ps.setup()
    for ext in ("pdf", "png"):
        src = os.path.join(ROOT, "figures", "architecture." + ext)
        dst = os.path.join(ROOT, "figures", "architecture_boxes." + ext)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)

    C = dict(dither=ps.PALETTE[2], spin=ps.PALETTE[6], recip=ps.PALETTE[3], valid="#2a78d6", drop="#eb6834",
             orig=ps.INK3, pos=ps.INK, edge="#c9c8c3", title=ps.INK)
    W, H = 7.0, 4.3
    fig = plt.figure(figsize=(W, H))

    # card geometry (figure fractions): 3 columns x 2 rows
    cw, ch = 0.285, 0.375
    xs = [0.035, 0.3575, 0.68]
    ys = [0.555, 0.105]
    cards = {}

    def card(col, row, title, sub):
        x, y = xs[col], ys[row]
        fig.patches.append(FancyBboxPatch((x, y), cw, ch, boxstyle="round,pad=0.004,rounding_size=0.012",
                                          transform=fig.transFigure, fc="white", ec=C["edge"], lw=0.9, zorder=-10))
        fig.text(x + 0.012, y + ch - 0.03, title, fontsize=7.6, fontweight="bold", color=C["title"], va="center")
        fig.text(x + 0.012, y + 0.022, sub, fontsize=6.2, color=ps.INK2, va="center")
        cards[(col, row)] = (x, y)
        return x, y

    def inner(col, row, l=0.012, r=0.012, b=0.05, t=0.06):
        x, y = cards[(col, row)]
        return [x + l, y + b, cw - l - r, ch - b - t]

    # ---- 1 vehicle and world
    card(0, 0, "Vehicle and world", "nano-quadrotor, wind, texture-less floor")
    ax = fig.add_axes(inner(0, 0))
    ax.imshow(crop_pr("shoreline_chase", (320, 40, 1560, 815)), aspect="auto")
    ax.set_axis_off()

    # ---- 2 onboard sensing
    card(1, 0, "Onboard sensing", "IMU, gyroscope, height, optic flow")
    x0, y0, w0, h0 = inner(1, 0)
    a1 = fig.add_axes([x0, y0, w0 * 0.49, h0])
    a1.imshow(crop_pr("shoreline_context", (120, 600, 470, 900)), aspect="auto"); a1.set_axis_off()
    a1.text(0.5, 0.06, "sand: flow valid", transform=a1.transAxes, ha="center", fontsize=6.0, color="white",
            bbox=dict(fc=C["valid"], ec="none", pad=1.5, alpha=0.9))
    a2 = fig.add_axes([x0 + w0 * 0.51, y0, w0 * 0.49, h0])
    a2.imshow(crop_pr("shoreline_top", (1250, 80, 1580, 480)), aspect="auto"); a2.set_axis_off()
    a2.text(0.5, 0.06, "water: flow lost", transform=a2.transAxes, ha="center", fontsize=6.0, color="white",
            bbox=dict(fc=C["drop"], ec="none", pad=1.5, alpha=0.9))

    # ---- 3 state estimation (recorded flight)
    card(2, 0, "State estimation", "UKF carries position, wind, bias, attitude error")
    ex = json.load(open(os.path.join(ROOT, "results", "exp13_recover_mechanism.json")))["cells"]
    tsp, tso = ex["3.0|ukf_pos|False|True"]["ts"], ex["3.0|ukf|False|True"]["ts"]
    t = np.array(tsp["t"]); v = np.array(tsp["valid"])[:, 0]
    ep = np.linalg.norm(np.array(tsp["e"])[:, 0, :], axis=1); eo = np.linalg.norm(np.array(tso["e"])[:, 0, :], axis=1)
    i0 = int(np.argmax(~v)); i1 = i0 + int(np.argmax(v[i0:]))
    sel = (t > t[i0] - 4) & (t < t[i1] + 6)
    ax = fig.add_axes(inner(2, 0, l=0.035, b=0.075, t=0.065))
    ax.axvspan(t[i0], t[i1], color=C["drop"], alpha=0.13, lw=0)
    ax.plot(t[sel], eo[sel], color=C["orig"], lw=1.3)
    ax.plot(t[sel], ep[sel], color=C["pos"], lw=1.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("time", fontsize=6.2, labelpad=1); ax.set_ylabel("position error", fontsize=6.2, labelpad=1)
    ax.text(0.5 * (t[i0] + t[i1]), ax.get_ylim()[1] * 0.92, "dropout", ha="center", va="top", fontsize=6.0, color=C["drop"])
    ax.text(t[sel][-1], 0.5 * (eo[sel][-1] + ep[sel][-1]), "corrected at\nreacquisition", fontsize=5.8, color=C["pos"],
            ha="right", va="center")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(False)

    # ---- 4 turn decision (exact model)
    card(2, 1, "Turn decision", "turn only if the dropout outlasts the crossover")
    th = json.load(open(os.path.join(ROOT, "results", "exp17_theory.json")))["corridor"]["curves"]
    T = np.array(th["T"]); hold = np.array(th["hold"])
    ax = fig.add_axes(inner(2, 1, l=0.035, b=0.075, t=0.065))
    ax.axhline(1.0, color=ps.INK3, lw=0.9, ls="--")
    for k, col in (("dither90", C["dither"]), ("recip", C["recip"]), ("spin", C["spin"])):
        ax.plot(T, np.array(th[k]) / hold, color=col, lw=1.3)
    ax.set_ylim(0.1, 1.5); ax.set_xlim(T[0], 10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("dropout length", fontsize=6.2, labelpad=1); ax.set_ylabel("drift vs holding course", fontsize=6.2, labelpad=1)
    ax.text(9.8, 1.06, "holding the course", ha="right", va="bottom", fontsize=5.8, color=ps.INK3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(False)

    # ---- 5 heading actuation (tracker headings)
    card(1, 1, "Heading actuation", "carousel within yaw-rate and acceleration limits")
    ax = fig.add_axes(inner(1, 1, l=0.035, b=0.075, t=0.065))
    off = {"dither": 0.0, "recip": 0.0, "spin": 0.0}
    for mode, key, lw in ((0, "dither", 1.3), (2, "recip", 1.3), (1, "spin", 1.3)):
        tt, h = tracker_heading(mode, 6.0)
        hd = np.degrees(np.mod(h + np.pi, 2 * np.pi) - np.pi) if key == "spin" else np.degrees(h)
        if key == "spin":                                   # break the wrap so the line does not jump across
            jumps = np.where(np.abs(np.diff(hd)) > 180)[0]
            hd = hd.astype(float); hd[jumps] = np.nan
        ax.plot(tt, hd, color=C[key], lw=lw)
    ax.axhline(0, color=ps.INK3, lw=0.7, ls=":")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("time in the dropout", fontsize=6.2, labelpad=1); ax.set_ylabel("heading from course", fontsize=6.2, labelpad=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(False)

    # ---- 6 closed-loop outcome
    card(0, 1, "Closed-loop outcome", "the controller flies on the estimate")
    ax = fig.add_axes(inner(0, 1))
    ax.imshow(crop_pr("shoreline_top", (60, 0, 1500, 900)), aspect="auto")
    ax.set_axis_off()

    # ---- arrows (figure fractions)
    def arrow(p, q, label=None, lx=0.0, ly=0.0, rad=0.0):
        fig.patches.append(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9,
                                           lw=1.1, color=ps.INK2, connectionstyle=f"arc3,rad={rad}"))
        if label:
            fig.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=6.0, color=ps.INK2, ha="center", va="bottom")

    ymid0 = ys[0] + ch / 2; ymid1 = ys[1] + ch / 2
    arrow((xs[0] + cw + 0.003, ymid0), (xs[1] - 0.003, ymid0))
    arrow((xs[1] + cw + 0.003, ymid0), (xs[2] - 0.003, ymid0))
    arrow((xs[2] + cw / 2, ys[0] - 0.003), (xs[2] + cw / 2, ys[1] + ch + 0.003), "estimate, covariance", lx=0.075, ly=-0.012)
    arrow((xs[2] - 0.003, ymid1), (xs[1] + cw + 0.003, ymid1))
    arrow((xs[1] - 0.003, ymid1), (xs[0] + cw + 0.003, ymid1))
    arrow((xs[0] + cw / 2, ys[1] + ch + 0.003), (xs[0] + cw / 2, ys[0] - 0.003), "thrust, torque", lx=0.055, ly=-0.012)

    handles = [Line2D([], [], color=C["valid"], lw=2.0, label="path, flow valid"),
               Line2D([], [], color=C["drop"], lw=2.0, label="path, dropout"),
               Line2D([], [], color=C["orig"], lw=1.3, label="original filter"),
               Line2D([], [], color=C["pos"], lw=1.5, label="position-state filter"),
               Line2D([], [], color=C["dither"], lw=1.3, label="90° dither"),
               Line2D([], [], color=C["recip"], lw=1.3, label="reciprocating turn"),
               Line2D([], [], color=C["spin"], lw=1.3, label="uniform spin")]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=5.9, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.6, columnspacing=1.0)
    out = os.path.join(ROOT, "figures")
    fig.savefig(os.path.join(out, "overview.pdf"), dpi=300)
    fig.savefig(os.path.join(out, "overview.png"), dpi=300)
    print("saved figures/overview.{pdf,png}")
