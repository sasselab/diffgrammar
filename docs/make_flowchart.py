"""Draw the pipeline figure of the README (docs/pipeline.svg).

    python docs/make_flowchart.py [preview.png]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'svg.fonttype': 'none'})

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_primitives import COL_A, COL_B, DARK, EDGE, GREY, LIGHT, bars as _bars, logo as _logo, net as _net

W, H = 7.2, 4.35
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')


def net(*a, **k):
    return _net(ax, *a, **k)


def bars(*a, **k):
    return _bars(ax, *a, **k)


def logo(*a, **k):
    return _logo(ax, *a, **k)


# -- primitives ----------------------------------------------------------------------------------
def tile(x, y, w, h, title, caption, model=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.07', fc='white', ec=EDGE,
                                lw=0.8))
    ax.text(x + 0.09, y + h - 0.09, title, size=8, weight='bold', va='top', ha='left')
    ax.text(x + w / 2, y + 0.09, caption, size=6.2, va='bottom', ha='center', color=DARK, linespacing=1.25)
    if model:
        net(x + w - 0.3, y + h - 0.3, 0.22, 0.2)


def arrow(p0, p1, ls='-', color=DARK, label=None, lpos=None, size=6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=7, lw=0.8, color=color, ls=ls,
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text(*lpos, label, size=size, color=color, ha='center', va='bottom')


# -- the tracks of the pictograms (one planted motif per condition) ------------------------------
pos = np.arange(22)
rng = np.random.default_rng(3)
noise = rng.uniform(0.05, 0.18, len(pos))
attr_a = noise.copy(); attr_a[4:8] += [0.5, 0.8, 0.65, 0.4]; attr_a[14:18] += [0.08, 0.12, 0.1, 0.05]
attr_b = noise.copy(); attr_b[4:8] += [0.1, 0.15, 0.12, 0.06]; attr_b[14:18] += [0.45, 0.75, 0.7, 0.4]
contrast = attr_b - attr_a

# -- layout --------------------------------------------------------------------------------------
TW, TH, GAP = 1.02, 1.95, 0.17
X0, YT = 1.35, 2.25
xs = [X0 + i * (TW + GAP) for i in range(5)]
LEG_FS = 5.8

# inputs column
ix, iw = 0.12, 0.9
ax.text(ix + iw / 2, 4.22, 'Inputs', size=8, weight='bold', ha='center', va='top')
# model
net(ix + 0.22, 3.55, 0.45, 0.4)
ax.text(ix + iw / 2, 3.47, 'model', size=6.2, ha='center', va='top', color=DARK)
# regions and genome: a coverage track with a region window
gx = np.linspace(0, 1, 120)
cov = 0.25 * np.exp(-((gx - 0.28) / 0.07) ** 2) + 0.38 * np.exp(-((gx - 0.68) / 0.06) ** 2) + 0.03
ax.fill_between(ix + 0.1 + gx * 0.7, 2.72, 2.72 + cov, color=LIGHT, lw=0)
ax.plot(ix + 0.1 + gx * 0.7, 2.72 + cov, color=GREY, lw=0.6)
ax.plot([ix + 0.1, ix + 0.8], [2.72, 2.72], color=DARK, lw=0.6)
for a, b in [(0.19, 0.37), (0.59, 0.77)]:
    ax.plot([ix + 0.1 + a * 0.7, ix + 0.1 + b * 0.7], [2.66, 2.66], color=DARK, lw=1.4)
ax.text(ix + iw / 2, 2.58, 'regions, genome', size=6.2, ha='center', va='top', color=DARK)
# config: a page with A and B
ax.add_patch(Rectangle((ix + 0.27, 1.75), 0.36, 0.44, fc='white', ec=GREY, lw=0.7))
ax.text(ix + 0.33, 2.1, 'A', size=6, color=COL_A, weight='bold', va='center')
ax.text(ix + 0.47, 2.1, 'B', size=6, color=COL_B, weight='bold', va='center')
for yy in (1.98, 1.9, 1.82):
    ax.plot([ix + 0.33, ix + 0.57], [yy, yy], color=LIGHT, lw=1)
ax.text(ix + iw / 2, 1.68, 'config: conditions,\nmotif pairs', size=6.2, ha='center', va='top', color=DARK,
        linespacing=1.2)

# collector from the inputs into attribute and marginalize
cx = ix + iw + 0.05
ax.plot([cx, cx], [1.05, 3.75], color=DARK, lw=0.8)
for yy in (3.75, 2.9, 1.97):
    ax.plot([ix + iw - 0.02, cx], [yy, yy], color=DARK, lw=0.8)
arrow((cx, 3.4), (xs[0], 3.4))
arrow((cx, 1.05), (xs[3], 1.05))

# -- tiles ---------------------------------------------------------------------------------------
# attribute: both conditions' tracks on the same regions
tile(xs[0], YT, TW, TH, 'attribute', 'integrated gradients\nof A and B on regions\nthe model separates', model=True)
px, pw = xs[0] + 0.2, TW - 0.3
bars(px, 3.45, pw, 0.3, attr_a, COL_A)
bars(px, 3.05, pw, 0.3, attr_b, COL_B)
ax.text(px - 0.05, 3.5, 'A', size=6.5, color=COL_A, weight='bold', ha='right', va='bottom')
ax.text(px - 0.05, 3.1, 'B', size=6.5, color=COL_B, weight='bold', ha='right', va='bottom')

# seqlets: contrast and the called segments
tile(xs[1], YT, TW, TH, 'seqlets', 'stretches carrying\nB − A; A and B widen\nthem into sites')
px, pw = xs[1] + 0.2, TW - 0.3
bars(px, 3.05, pw, 0.72, contrast, DARK)
ax.text(px - 0.05, 3.41, 'B−A', size=5.5, color=DARK, ha='right', va='center')
bw = pw / len(pos)
for lo, hi, c in [(4, 8, COL_A), (14, 18, COL_B)]:
    ax.add_patch(FancyBboxPatch((px + lo * bw, 3.03), (hi - lo) * bw, 0.76, boxstyle='round,pad=0,rounding_size=0.03',
                                fc='none', ec=c, lw=0.9, zorder=4))

# cluster: seqlets grouped, one consensus per group
tile(xs[2], YT, TW, TH, 'cluster', 'sites merged across\ntracks, grouped, one\nconsensus each')
cxc = xs[2] + 0.3
for cy, c, off in [(3.6, COL_A, (0.03, 0.02)), (3.15, COL_B, (-0.02, 0.01))]:
    pts = rng.normal(0, 0.055, (9, 2)) + [cxc + off[0], cy + off[1]]
    ax.scatter(pts[:, 0], pts[:, 1], s=4, color=c, zorder=3, lw=0)
    ax.add_patch(Ellipse((cxc + off[0], cy + off[1]), 0.34, 0.26, fc='none', ec=GREY, ls=(0, (2, 2)), lw=0.6))
    ax.add_patch(FancyArrowPatch((cxc + 0.2, cy), (cxc + 0.3, cy), arrowstyle='-|>', mutation_scale=5, lw=0.6,
                                 color=GREY))
logo(xs[2] + 0.6, 3.5, 0.38, 0.22, [[('T', .9)], [('G', .95)], [('A', .5), ('G', .4)], [('C', .9)], [('A', .8)]])
logo(xs[2] + 0.6, 3.05, 0.38, 0.22, [[('G', .9)], [('A', .95)], [('T', .95)], [('A', .9)], [('A', .5), ('G', .3)]])

# families: the consensus matched into JASPAR's tree
tile(xs[3], YT, TW, TH, 'families', 'JASPAR family\nand subfamily\nof each cluster')
fx = xs[3] + TW / 2
logo(fx - 0.19, 3.74, 0.38, 0.22, [[('T', .9)], [('G', .95)], [('A', .5), ('G', .4)], [('C', .9)], [('A', .8)]])
arrow((fx, 3.7), (fx, 3.57), color=GREY)
ax.text(fx, 3.5, 'JASPAR', size=5.5, ha='center', va='center', color=DARK)
# a small tree: root, three families, one split into subfamilies
ax.plot([fx, fx], [3.44, 3.36], color=GREY, lw=0.6)
ax.plot([fx - 0.3, fx + 0.3], [3.36, 3.36], color=GREY, lw=0.6)
for dx, c, lw in [(-0.3, GREY, 0.6), (0, DARK, 1.0), (0.3, GREY, 0.6)]:
    ax.plot([fx + dx, fx + dx], [3.36, 3.24], color=c, lw=lw)
ax.plot([fx - 0.12, fx + 0.12], [3.24, 3.24], color=DARK, lw=1.0)
for dx, c, lw in [(-0.12, GREY, 0.6), (0.12, DARK, 1.0)]:
    ax.plot([fx + dx, fx + dx], [3.24, 3.14], color=c, lw=lw)
ax.add_patch(Circle((fx + 0.12, 3.1), 0.035, fc=COL_A, ec='none'))
ax.add_patch(Circle((fx - 0.12, 3.1), 0.035, fc=LIGHT, ec='none'))
for dx in (-0.3, 0.3):
    ax.add_patch(Circle((fx + dx, 3.2), 0.035, fc=LIGHT, ec='none'))
ax.text(fx, 2.98, 'family › subfamily', size=5.5, ha='center', va='center', color=DARK)

# report: a bubble plot of prevalence per region class
tile(xs[4], YT, TW, TH, 'report', 'motif prevalence\nper region class;\nlogos and tables')
bx, by = xs[4] + 0.35, 3.02
ax.plot([bx, bx, bx + 0.55], [by + 0.78, by, by], color=GREY, lw=0.6)
sizes = [[0.085, 0.03], [0.045, 0.05], [0.025, 0.08]]
for r, row in enumerate(sizes):
    for c, s in enumerate(row):
        ax.add_patch(Circle((bx + 0.17 + c * 0.25, by + 0.65 - r * 0.25), s, fc='#aaaaaa', ec='none'))
for c, col in enumerate((COL_A, COL_B)):
    ax.add_patch(Rectangle((bx + 0.12 + c * 0.25, by - 0.09), 0.1, 0.05, fc=col, ec='none'))
for r in range(3):
    ax.plot([bx - 0.2, bx - 0.05], [by + 0.65 - r * 0.25] * 2, color=LIGHT, lw=2.5)
ax.text(bx - 0.12, by + 0.85, 'motif', size=5.5, ha='center', va='bottom', color=DARK)
ax.text(bx + 0.3, by - 0.2, 'region class', size=5.5, ha='center', va='center', color=DARK)

for a, b in zip(xs[:-1], xs[1:]):
    arrow((a + TW, YT + TH / 2), (b, YT + TH / 2))

# attributions can also come from elsewhere
arrow((xs[1] + TW / 2, 1.7), (xs[1] + TW / 2, YT), ls=(0, (3, 2)), color=GREY)
ax.text(xs[1] + TW / 2 + 0.06, 1.85, 'or attributions\nmade elsewhere', size=5.8, color=GREY, va='center',
        ha='left', linespacing=1.2)

# marginalize: motif pairs in backgrounds, cooperativity against spacing
MX, MW, MY, MH = xs[3], 2 * TW + GAP, 0.15, 1.8
tile(MX, MY, MW, MH, 'marginalize', 'pairs in shuffled backgrounds:\nboth, each alone, none;\n'
     'cooperativity against spacing, in A and B', model=True)
# the background sequence with the two motifs
sx, sy = MX + 0.12, 1.3
for i in range(34):
    ax.plot([sx + i * 0.026] * 2, [sy - 0.03, sy + 0.03], color=LIGHT, lw=1.2)
ax.add_patch(FancyBboxPatch((sx + 0.2, sy - 0.05), 0.2, 0.1, boxstyle='round,pad=0,rounding_size=0.02', fc=DARK,
                            ec='none'))
ax.add_patch(FancyBboxPatch((sx + 0.56, sy - 0.05), 0.2, 0.1, boxstyle='round,pad=0,rounding_size=0.02', fc=GREY,
                            ec='none'))
ax.annotate('', (sx + 0.4, sy + 0.12), (sx + 0.56, sy + 0.12),
            arrowprops=dict(arrowstyle='<->', lw=0.6, color=DARK, mutation_scale=5))
ax.text(sx + 0.48, sy + 0.16, 'spacing', size=5.5, ha='center', va='bottom', color=DARK)
ax.text(sx + 0.3, sy - 0.09, 'anchor', size=5.2, ha='center', va='top', color=DARK)
ax.text(sx + 0.66, sy - 0.09, 'partner', size=5.2, ha='center', va='top', color=DARK)
ax.text(sx + 0.44, sy - 0.26, 'shuffled background', size=5.2, ha='center', va='top', color=GREY)
# the cooperativity curve
cx0, cy0, cw, ch = MX + 1.25, 0.82, 0.8, 0.7
ax.plot([cx0, cx0, cx0 + cw], [cy0 + ch, cy0, cy0], color=GREY, lw=0.6)
ax.plot([cx0, cx0 + cw], [cy0 + ch * 0.3] * 2, color=LIGHT, lw=0.6, ls=(0, (2, 2)))
t = np.linspace(0, 1, 80)
ax.plot(cx0 + t * cw, cy0 + ch * (0.3 + 0.03 * np.sin(9 * t)), color=COL_A, lw=1)
ax.plot(cx0 + t * cw, cy0 + ch * (0.3 + 0.55 * np.exp(-((t - 0.35) / 0.13) ** 2)), color=COL_B, lw=1)
ax.text(cx0 - 0.04, cy0 + ch * 0.3, '0', size=5, ha='right', va='center', color=GREY)
ax.text(cx0 - 0.1, cy0 + ch / 2, 'cooperativity', size=5.5, ha='center', va='center', rotation=90, color=DARK)
ax.text(cx0 + cw / 2, cy0 - 0.04, 'spacing', size=5.5, ha='center', va='top', color=DARK)
ax.text(cx0 + cw + 0.03, cy0 + ch * 0.3, 'A', size=6, color=COL_A, weight='bold', va='center')
ax.text(cx0 + cw + 0.03, cy0 + ch * 0.62, 'B', size=6, color=COL_B, weight='bold', va='center')

# legend
net(1.4, 0.42, 0.22, 0.2)
ax.text(1.68, 0.52, 'runs the model, in its environment; the other steps need only diffgrammar',
        size=LEG_FS, va='center', ha='left', color=DARK)
ax.text(1.4, 0.22, 'diffgrammar pipeline config.toml runs every step; each step also runs alone.',
        size=LEG_FS, va='center', ha='left', color=DARK)

out = Path(__file__).resolve().parent / 'pipeline.svg'
fig.savefig(out)
print(out)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], dpi=220)
