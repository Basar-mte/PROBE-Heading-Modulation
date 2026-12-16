"""Shared matplotlib style for publication figures (light surface, print).

Colour rules: categorical hues in fixed slot order (never cycled), one hue
light-to-dark for magnitude, two hues with a neutral midpoint for polarity,
text in ink colours never in series colours, thin marks, recessive grid.
Palette slots follow the validated reference palette (adjacent-pair CVD
Delta E >= 8 on the light surface).
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
INK3 = "#8a8984"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"

# fixed slot per method: colour follows the entity, never its rank
METHOD = {
    "passive": PALETTE[0], "never": PALETTE[0],
    "dither": PALETTE[1], "always": PALETTE[1], "fixed": PALETTE[1],
    "threshold": PALETTE[2],
    "rule": PALETTE[3], "analytic": PALETTE[3],
    "rl": PALETTE[6], "residual": PALETTE[6],
    "scratch": PALETTE[4],
    "inertial": PALETTE[7],
    "theory": INK,
    "lateral": PALETTE[5], "analytic_full": INK2,
}
# policy figures: threshold gating, inertial-only and from-scratch learning are reported in tables only,
# which frees their slots for the dropout-only control, the two-role rule and the first learned residual
METHOD.update({"dropdither": PALETTE[2], "tworole": PALETTE[7], "rl_first": PALETTE[4]})
# amplitude series (sequential job: one hue light -> dark) built from slot 2
AMP_RAMP = LinearSegmentedColormap.from_list("amp", ["#f6c9b4", "#eb6834", "#7a2a0e"])
SEQ = LinearSegmentedColormap.from_list("seqblue", ["#e8f0fb", "#9cc0ee", "#2a78d6", "#123b6e"])
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#e6e5e1", "#eb6834"])


def setup():
    mpl.rcParams.update({
        # all figure text in Times New Roman, matching the manuscript; maths letters in Times New Roman,
        # symbols missing from it fall back to STIX (a Times-compatible maths font)
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.sf": "Times New Roman",
        "mathtext.fallback": "stix",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.facecolor": "white",
    })


def new(w=3.4, h=2.4, **kw):
    """Single-column figure (3.4 in) by default; double column is 7.0 in."""
    return plt.subplots(figsize=(w, h), **kw)


def panel_label(ax, s, x=-0.18, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def end_label(ax, x, y, text, color, dx=0.01, **kw):
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset fontsize", va="center", ha="left",
                fontsize=7, color=INK2, **kw)
    ax.plot([x], [y], "o", color=color, ms=3.5, mec="white", mew=0.6)


def bottom_legend(fig, handles=None, labels=None, ncol=None, y=0.0, fontsize=7, handlelength=1.6, pad=0.0):
    """One-row legend centred below all panels. Collects handles from every axis
    when none are given (duplicates by label removed, first occurrence kept)."""
    if handles is None:
        hs, ls = [], []
        for ax in fig.axes:
            h, l = ax.get_legend_handles_labels()
            for hi, li in zip(h, l):
                if li not in ls and not li.startswith("_"):
                    hs.append(hi); ls.append(li)
        handles, labels = hs, ls
    if not handles:
        return None
    ncol = len(labels) if ncol is None else ncol
    leg = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
                     fontsize=fontsize, handlelength=handlelength, columnspacing=1.2, handletextpad=0.5,
                     borderaxespad=pad)
    return leg


def finish(fig, name, outdir, legend=True, bottom=0.2, ncol=None, **kw):
    """Tight layout leaving room for the one-row bottom legend, then save."""
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is not None:
            lg.remove()
    if legend:
        bottom_legend(fig, ncol=ncol, **kw)
        fig.tight_layout(rect=(0, bottom, 1, 1))
    else:
        fig.tight_layout()
    save(fig, name, outdir)


def audit_text(fig, name, outdir):
    """Report overlapping or clipped text: text against text, text against another panel's plot area,
    and text outside the figure. Appends to <outdir>/../results/figure_audit.txt and returns the issues."""
    import os
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    items = []

    def add(t, owner, kind):
        if t is None or not t.get_visible() or not t.get_text().strip():
            return
        bb = t.get_window_extent(r)
        if bb.width < 1 or bb.height < 1:
            return
        items.append((bb, t.get_text().replace("\n", " ")[:28], owner, kind))

    for ax in fig.axes:
        abb = ax.get_window_extent(r)
        for t in [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]:
            add(t, ax, "label")
        for t in ax.get_xticklabels():
            c = t.get_window_extent(r)
            if t.get_visible() and abb.x0 - 3 <= 0.5 * (c.x0 + c.x1) <= abb.x1 + 3:
                add(t, ax, "xtick")
        for t in ax.get_yticklabels():
            c = t.get_window_extent(r)
            if t.get_visible() and abb.y0 - 3 <= 0.5 * (c.y0 + c.y1) <= abb.y1 + 3:
                add(t, ax, "ytick")
        for t in ax.texts:
            add(t, ax, "text")
        lg = ax.get_legend()
        if lg is not None:
            for t in lg.get_texts():
                add(t, ax, "legend")
    for t in fig.texts:
        add(t, None, "figtext")
    for lg in fig.legends:
        for t in lg.get_texts():
            add(t, None, "legend")
    issues = []
    shrink = 1.0
    for i in range(len(items)):
        bi = items[i][0]
        if bi.x0 < -1 or bi.y0 < -1 or bi.x1 > W + 1 or bi.y1 > H + 1:
            issues.append(f"clipped: '{items[i][1]}'")
        for j in range(i + 1, len(items)):
            bj = items[j][0]
            if (min(bi.x1, bj.x1) - max(bi.x0, bj.x0) > shrink) and (min(bi.y1, bj.y1) - max(bi.y0, bj.y0) > shrink):
                issues.append(f"overlap: '{items[i][1]}' / '{items[j][1]}'")
        for ax in fig.axes:
            if items[i][2] is ax or not ax.get_visible() or not ax.axison:
                continue
            ab = ax.get_window_extent(r)
            if (min(bi.x1, ab.x1) - max(bi.x0, ab.x0) > 2) and (min(bi.y1, ab.y1) - max(bi.y0, ab.y0) > 2):
                issues.append(f"text in another panel: '{items[i][1]}'")
    try:
        path = os.path.join(outdir, "..", "results", "figure_audit.txt")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{name}: {'OK' if not issues else str(len(issues)) + ' issue(s)'}\n")
            for s in issues:
                f.write(f"    {s}\n")
    except OSError:
        pass
    return issues


def save(fig, name, outdir):
    import os
    os.makedirs(outdir, exist_ok=True)
    audit_text(fig, name, outdir)
    fig.savefig(os.path.join(outdir, name + ".pdf"))
    fig.savefig(os.path.join(outdir, name + ".png"))
    plt.close(fig)
