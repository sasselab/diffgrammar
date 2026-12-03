"""Drawing primitives shared by the README figures (make_flowchart.py, make_methods_figure.py)."""
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

COL_A, COL_B = '#4477aa', '#ee7733'          # the two conditions
GREY, DARK, LIGHT = '#888888', '#333333', '#d5d5d5'
EDGE = '#9a9a9a'
BASE = {'A': '#109648', 'C': '#255c99', 'G': '#f7b32b', 'T': '#d62839'}


def rbox(ax, x, y, w, h, r=0.07, **kw):
    style = dict(fc='white', ec=EDGE, lw=0.8)
    style.update(kw)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', **style))


def arrow(ax, p0, p1, ls='-', color=DARK, lw=0.8, scale=7):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=scale, lw=lw, color=color, ls=ls,
                                 shrinkA=0, shrinkB=0))


def net(ax, x, y, w, h, color=GREY):
    """A small network glyph: three layers of nodes, every pair of neighbouring layers connected."""
    layers = [3, 4, 2]
    xs = np.linspace(x, x + w, len(layers))
    pts = [[(xx, y + h * (i + 1) / (n + 1)) for i in range(n)] for xx, n in zip(xs, layers)]
    for a, b in zip(pts[:-1], pts[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=0.35, zorder=2)
    for layer in pts:
        for p in layer:
            ax.add_patch(Circle(p, 0.018, fc='white', ec=color, lw=0.6, zorder=3))


def bars(ax, x, y, w, h, values, color, signed=None, baseline_color=LIGHT):
    """A bar track in the box (x, y, w, h); values in [-1, 1], the baseline at mid-height for signed tracks.
    color: one colour or one per bar."""
    values = np.asarray(values, float)
    n = len(values)
    bw = w / n
    if signed is None:
        signed = bool((values < 0).any())
    y0 = y + h / 2 if signed else y
    scale = h / 2 if signed else h
    ax.plot([x, x + w], [y0, y0], color=baseline_color, lw=0.5, zorder=1)
    colors = [color] * n if isinstance(color, str) else list(color)
    for i, (v, c) in enumerate(zip(values, colors)):
        ax.add_patch(Rectangle((x + i * bw + bw * 0.15, y0), bw * 0.7, v * scale, fc=c, ec='none', zorder=2))
    return y0, scale, bw


def logo(ax, x, y, w, h, columns):
    """A sequence logo: per position a list of (base, height), heights summing to at most 1; letters are glyph
    paths scaled to the column width and their height, as in any logo plot."""
    bw = w / len(columns)
    for i, col in enumerate(columns):
        base = y
        for b, hh in col:
            path = TextPath((0, 0), b, size=1, prop=FontProperties(family='sans-serif', weight='bold'))
            bb = path.get_extents()
            tr = (Affine2D().translate(-bb.x0, -bb.y0).scale(bw * 0.9 / bb.width, hh * h / bb.height)
                  .translate(x + i * bw + bw * 0.05, base))
            ax.add_patch(PathPatch(tr.transform_path(path), fc=BASE[b], ec='none', zorder=3))
            base += hh * h
    ax.plot([x, x + w], [y - 0.005, y - 0.005], color=LIGHT, lw=0.5)
