"""Draw the diffgrammar logo: docs/logo.svg (for light backgrounds), docs/logo-dark.svg (for dark backgrounds) and
docs/logo-mark.svg (the mark alone).

The mark is a delta drawn as an attribution track: bars cut to the shape of the letter, the A half rising in A's
colour, the B half falling in B's, a wider gap at the apex between them, as between two motifs.

    python docs/make_logo.py [preview.png]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_primitives import COL_A, COL_B, DARK

plt.rcParams['svg.hashsalt'] = 'diffgrammar'

INK = {'light': DARK, 'dark': '#e6edf3'}
FONT = 'DejaVu Sans'
N_BARS, RING, FILL, APEX_GAP = 12, 0.16, 0.68, 2.6   # bars, ring thickness and bar fill as fractions, apex gap in gaps
HEIGHT = 0.88                                        # delta height over width


def _clip(poly, convex):
    """Sutherland-Hodgman: poly clipped to the convex polygon `convex` (counter-clockwise)."""
    out = list(poly)
    for a, b in zip(convex, np.roll(convex, -1, axis=0)):
        inp, out = out, []
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        for p, q in zip(inp, inp[1:] + inp[:1]):
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if sp * sq < 0:
                out.append(p + (q - p) * sp / (sp - sq))
        if not out:
            return []
    return out


def _inset(tri, t):
    """The triangle `tri` moved inwards by t on every side."""
    a, b, c = (np.linalg.norm(tri[i] - tri[j]) for i, j in [(1, 2), (0, 2), (0, 1)])
    centre = (a * tri[0] + b * tri[1] + c * tri[2]) / (a + b + c)
    v1, v2 = tri[1] - tri[0], tri[2] - tri[0]
    r = abs(v1[0] * v2[1] - v1[1] * v2[0]) / (a + b + c)
    return centre + (tri - centre) * (r - t) / r


def mark(ax, x0, y0, width):
    outer = np.array([[x0, y0], [x0 + width, y0], [x0 + width / 2, y0 + HEIGHT * width]])
    inner = _inset(outer, RING * width)
    pitch = width / (N_BARS + (APEX_GAP - 1) * (1 - FILL))
    extra = (APEX_GAP - 1) * (1 - FILL) * pitch
    for i in range(N_BARS):
        left = x0 + i * pitch + (extra if i >= N_BARS // 2 else 0) + (1 - FILL) / 2 * pitch
        bar = [np.array(p, float) for p in [(left, y0), (left + FILL * pitch, y0),
                                            (left + FILL * pitch, y0 + width), (left, y0 + width)]]
        pieces = [p for p in (_clip(bar, outer), _clip(bar, inner)[::-1]) if p]
        verts = np.concatenate([np.vstack([p, p[:1]]) for p in pieces])
        codes = np.concatenate([[MPath.MOVETO] + [MPath.LINETO] * (len(p) - 1) + [MPath.CLOSEPOLY] for p in pieces])
        ax.add_patch(PathPatch(MPath(verts, codes), fc=COL_A if i < N_BARS // 2 else COL_B, ec='none', lw=0))


def _text(ax, s, x, y, prop, color):
    path = TextPath((0, 0), s, size=1, prop=prop)
    ax.add_patch(PathPatch(path.transformed(Affine2D().translate(x, y)), fc=color, ec='none', lw=0))
    return path.get_extents().x1


def lockup(mode):
    """The mark, then 'diff' in bold and 'grammar' in book weight; the mark sits between the descenders and a little
    above the ascenders."""
    book, bold = FontProperties(family=FONT), FontProperties(family=FONT, weight='bold')
    ascender = TextPath((0, 0), 'd', size=1, prop=book).get_extents().y1
    base, top = -0.12, 1.15 * ascender
    width = (top - base) / HEIGHT
    fig = plt.figure()
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    mark(ax, 0, base, width)
    x = width + 0.2
    x += _text(ax, 'diff', x, 0, bold, INK[mode]) + 0.04
    x += _text(ax, 'grammar', x, 0, book, INK[mode])
    return _frame(fig, ax, (-0.04, x + 0.04), (-0.26, top + 0.04), 0.5)


def mark_only():
    fig = plt.figure()
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    mark(ax, 0, 0, 1)
    return _frame(fig, ax, (-0.04, 1.04), (-0.04 - (1 - HEIGHT) / 2, HEIGHT + 0.04 + (1 - HEIGHT) / 2), 2.0)


def _frame(fig, ax, xlim, ylim, inch):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis('off')
    fig.set_size_inches(inch * (xlim[1] - xlim[0]), inch * (ylim[1] - ylim[0]))
    return fig


here = Path(__file__).resolve().parent
for name, fig in [('logo.svg', lockup('light')), ('logo-dark.svg', lockup('dark')), ('logo-mark.svg', mark_only())]:
    fig.savefig(here / name, transparent=True, metadata={'Date': None})
    print(here / name)

if len(sys.argv) > 1:
    preview = plt.figure(figsize=(7.2, 4.4))
    for k, (mode, bg) in enumerate([('light', 'white'), ('dark', '#0d1117')]):
        f = lockup(mode)
        f.set_dpi(600)
        f.canvas.draw()
        ax = preview.add_axes([0.02, 0.62 - k * 0.3, 0.96, 0.26])
        ax.set_facecolor(bg)
        ax.imshow(np.asarray(f.canvas.buffer_rgba()), interpolation='antialiased')
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for k, px in enumerate([16, 32, 64, 128]):
        f = mark_only()
        f.set_size_inches(px / 100, px / 100)
        f.set_dpi(100)
        f.canvas.draw()
        ax = preview.add_axes([0.02 + k * 0.12, 0.03, 0.1, 0.2])
        ax.imshow(np.asarray(f.canvas.buffer_rgba()), interpolation='nearest')
        ax.axis('off')
    preview.savefig(sys.argv[1], dpi=200)
