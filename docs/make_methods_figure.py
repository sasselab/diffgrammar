"""Draw the methods figure of the README (docs/methods_vs_tfmodisco.svg): how diffgrammar calls, orients,
clusters and names seqlets, next to what TF-MoDISco (modisco-lite) does at the same stage.

    python docs/make_methods_figure.py [preview.png]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_primitives import COL_A, COL_B, DARK, EDGE, GREY, LIGHT, arrow, rbox
from figure_primitives import bars as _bars, logo as _logo

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'svg.fonttype': 'none'})

MOD, SCAN = '#777777', '#2a5d8f'               # the two tools' accent colours
TINT = '#f3f6fa'                               # diffgrammar column background
CLUST = ['#4477aa', '#ee7733', '#228833']      # cluster colours in the graph pictograms

# -- layout, in inches ----------------------------------------------------------------------------
W = 7.2
XL, XC0, XC1, CW = 0.1, 0.95, 4.1, 3.0        # stage label column, the two tool columns
PW = 1.25                                      # pictogram width inside a cell
ROWS = ['Input', 'Threshold', 'Seqlet extent', 'Sign and\norientation', 'Similarity and\nclustering',
        'Scale', 'Naming']
RH = 1.08
TOP = 0.5
H = TOP + len(ROWS) * RH + 0.15

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')

rng = np.random.default_rng(7)


def bars(*a, **k):
    return _bars(ax, *a, **k)


def logo(*a, **k):
    return _logo(ax, *a, **k)


def row_top(i):
    return H - TOP - i * RH


def cell_text(col, i, text, color=DARK):
    x = (XC0 if col == 0 else XC1) + PW + 0.15
    ax.text(x, row_top(i) - RH / 2, text, size=6, va='center', ha='left', color=color, linespacing=1.3)


def pict(col, i):
    """(x, y_bottom, w, h) of the pictogram area of a cell."""
    x = XC0 if col == 0 else XC1
    return x + 0.05, row_top(i) - RH + 0.14, PW, RH - 0.28


# -- frame ------------------------------------------------------------------------------------------
ax.add_patch(Rectangle((XC1 - 0.08, 0.1), CW + 0.16, H - 0.15, fc=TINT, ec='none', zorder=0))
ax.text(XC0 + CW / 2, H - 0.12, 'TF-MoDISco (modisco-lite)', size=8.5, weight='bold', ha='center', va='top',
        color=MOD)
ax.text(XC1 + CW / 2, H - 0.12, 'diffgrammar', size=8.5, weight='bold', ha='center', va='top', color=SCAN)
for i, name in enumerate(ROWS):
    ax.plot([XL, W - 0.1], [row_top(i)] * 2, color=LIGHT, lw=0.6, zorder=1)
    ax.text(XL, row_top(i) - RH / 2, name, size=7, weight='bold', va='center', ha='left', color=DARK,
            linespacing=1.2)
ax.plot([XL, W - 0.1], [row_top(len(ROWS))] * 2, color=LIGHT, lw=0.6)

# -- shared tracks ----------------------------------------------------------------------------------
L = 24
noise = rng.uniform(0.04, 0.16, L)
attr_a = noise.copy(); attr_a[4:8] += [0.5, 0.8, 0.65, 0.4]; attr_a[15:19] += [0.08, 0.12, 0.1, 0.05]
attr_b = noise.copy(); attr_b[4:8] += [0.1, 0.15, 0.12, 0.06]; attr_b[15:19] += [0.45, 0.75, 0.7, 0.4]
contrast = attr_b - attr_a

# ================================================================================================
# Input
x, y, w, h = pict(0, 0)
bars(x + 0.15, y + 0.3, w - 0.2, 0.42, attr_a, DARK)
ax.text(x + 0.1, y + 0.5, 'task', size=5.5, ha='right', va='center', color=DARK)
ax.text(x + w / 2, y + 0.1, 'hyp \u00d7 one-hot', size=5.5, ha='center', va='center', color=GREY)
cell_text(0, 0, "One task's attributions, sequence\nby sequence: hypothetical scores\nand contribution = hyp \u00d7 one-hot.")

x, y, w, h = pict(1, 0)
bars(x + 0.15, y + 0.58, w - 0.2, 0.22, attr_a, COL_A)
bars(x + 0.15, y + 0.32, w - 0.2, 0.22, attr_b, COL_B)
bars(x + 0.15, y - 0.02, w - 0.2, 0.3, contrast, DARK)
ax.text(x + 0.1, y + 0.69, 'A', size=5.5, ha='right', va='center', color=COL_A, weight='bold')
ax.text(x + 0.1, y + 0.43, 'B', size=5.5, ha='right', va='center', color=COL_B, weight='bold')
ax.text(x + 0.1, y + 0.13, 'B\u2212A', size=5, ha='right', va='center', color=DARK)
cell_text(1, 0, 'Two conditions, each a group of\ntracks. Contrast = mean B \u2212 mean A;\nits contributions sum to the predicted\n'
                '\u0394F(x) \u2212 \u0394F(ref): IG completeness.', SCAN)

# ================================================================================================
# Threshold
x, y, w, h = pict(0, 1)
t = np.linspace(-1, 1, 200)
lap = np.exp(-np.abs(t) / 0.18)
bx, by, bw_, bh = x + 0.1, y + 0.12, w - 0.2, 0.55
ax.fill_between(bx + (t + 1) / 2 * bw_, by, by + lap * bh, color=LIGHT, lw=0)
ax.plot(bx + (t + 1) / 2 * bw_, by + lap * bh, color=GREY, lw=0.6)
ax.plot([bx, bx + bw_], [by, by], color=DARK, lw=0.6)
for s in (-0.55, 0.55):
    xx = bx + (s + 1) / 2 * bw_
    ax.plot([xx, xx], [by, by + bh * 0.9], color=DARK, lw=0.7, ls=(0, (2, 1.5)))
ax.text(bx + bw_ / 2, by + bh + 0.04, 'null (Laplace)', size=5, ha='center', va='bottom', color=GREY)
ax.text(bx + bw_ / 2, by - 0.05, 'window sums, all regions', size=5, ha='center', va='top', color=GREY)
cell_text(0, 1, 'One global threshold per sign:\nsliding-window sums against a\nLaplace null at a target FDR,\n'
                '3 to 20% of windows pass.')

x, y, w, h = pict(1, 1)
for k, (yy, scale, lbl) in enumerate([(y + 0.46, 1.0, 'large \u0394F'), (y + 0.06, 0.45, 'small \u0394F')]):
    vals = np.abs(contrast) * scale
    bars(x + 0.15, yy, w - 0.2, 0.3, vals, DARK)
    cut = 0.45 * scale
    ax.plot([x + 0.15, x + w - 0.05], [yy + cut * 0.3] * 2, color=SCAN, lw=0.7, ls=(0, (2, 1.5)))
    ax.text(x + 0.1, yy + 0.12, lbl, size=5, ha='right', va='center', color=GREY)
ax.text(x + 0.15 + (w - 0.2) / 2, y + 0.73, 'cut = pct \u00b7 |\u0394F|', size=5, ha='center', va='bottom', color=SCAN)
cell_text(1, 1, 'One threshold per region: cut =\npct \u00d7 |\u0394F|, pct calibrated on the run:\nthe share at which 95% of regions\n'
                'keep a position above the cut.', SCAN)

# ================================================================================================
# Seqlet extent
x, y, w, h = pict(0, 2)
tr = noise.copy(); tr[4:8] += [0.5, 0.8, 0.65, 0.4]; tr[14:21] += [0.3, 0.5, 0.7, 0.3, 0.55, 0.6, 0.25]
y0, scale, bw_ = bars(x + 0.1, y + 0.25, w - 0.15, 0.4, tr, DARK)
for lo in (3, 14):
    ax.add_patch(Rectangle((x + 0.1 + (lo - 1.5) * bw_, y + 0.22), 9 * bw_, 0.46, fc='#aaaaaa', alpha=0.25, ec='none'))
    rbox(ax, x + 0.1 + lo * bw_, y + 0.22, 6 * bw_, 0.46, r=0.02, fc='none', ec=DARK, lw=0.8)
ax.annotate('', (x + 0.1 + 3 * bw_, y + 0.16), (x + 0.1 + 9 * bw_, y + 0.16),
            arrowprops=dict(arrowstyle='<->', lw=0.5, color=DARK, mutation_scale=4))
ax.text(x + 0.1 + 6 * bw_, y + 0.13, 'fixed width', size=5, ha='center', va='top', color=DARK)
ax.text(x + 0.1 + 20 * bw_, y + 0.13, 'suppressed', size=5, ha='center', va='top', color=GREY)
cell_text(0, 2, 'Fixed-length seqlets: a 20 bp window\nplus 5 bp flanks at each local\nmaximum, the neighbourhood\nsuppressed before the next one.')

x, y, w, h = pict(1, 2)
tr2 = noise.copy() * 0.5; tr2[3:9] += [0.5, 0.8, 0.0, 0.65, 0.4, 0.3]
tr2[12:23] += [0.35, 0.6, 0.75, 0.5, 0.1, 0.45, 0.7, 0.6, 0.35, 0.3, 0.0]
y0, scale, bw_ = bars(x + 0.1, y + 0.25, w - 0.15, 0.4, tr2, DARK)
cut = 0.25
ax.plot([x + 0.1, x + w - 0.05], [y0 + cut * scale] * 2, color=SCAN, lw=0.7, ls=(0, (2, 1.5)))
rbox(ax, x + 0.1 + 3 * bw_, y + 0.22, 6 * bw_, 0.46, r=0.02, fc='none', ec=SCAN, lw=0.8)
rbox(ax, x + 0.1 + 12 * bw_, y + 0.22, 4 * bw_, 0.46, r=0.02, fc='none', ec=SCAN, lw=0.8)
rbox(ax, x + 0.1 + 17 * bw_, y + 0.22, 5 * bw_, 0.46, r=0.02, fc='none', ec=SCAN, lw=0.8)
ax.text(x + 0.1 + 6 * bw_, y + 0.16, 'gap bridged', size=5, ha='center', va='top', color=SCAN)
ax.text(x + 0.1 + 16.5 * bw_, y + 0.16, 'split at valley', size=5, ha='center', va='top', color=SCAN)
cell_text(1, 2, 'Variable-length runs above the cut:\na 1 bp gap is bridged when the local\nmean stays above the cut, at least 4 bp,\n'
                'runs over 30 bp split at the deepest\nvalley. Up to 20 per region.', SCAN)

# ================================================================================================
# Sign and orientation
x, y, w, h = pict(0, 3)
for k, (yy, sgn, lbl) in enumerate([(y + 0.5, 1, '+ patterns'), (y + 0.12, -1, '\u2212 patterns')]):
    pts = rng.normal(0, 0.05, (10, 2)) + [x + 0.28, yy + 0.12]
    ax.scatter(pts[:, 0], pts[:, 1], s=3, color=DARK, lw=0, zorder=3)
    ax.add_patch(Ellipse((x + 0.28, yy + 0.12), 0.3, 0.26, fc='none', ec=GREY, ls=(0, (2, 2)), lw=0.6))
    ax.text(x + 0.5, yy + 0.12, lbl, size=5.5, ha='left', va='center', color=DARK)
cell_text(0, 3, 'Positive and negative seqlets\nform two metaclusters, clustered\nseparately into pos and neg\npatterns.')

x, y, w, h = pict(1, 3)
pts = rng.normal(0, 0.06, (14, 2)) + [x + 0.3, y + 0.5]
cols = [COL_B] * 9 + [COL_A] * 5
ax.scatter(pts[:, 0], pts[:, 1], s=3, c=cols, lw=0, zorder=3)
ax.add_patch(Ellipse((x + 0.3, y + 0.5), 0.36, 0.3, fc='none', ec=GREY, ls=(0, (2, 2)), lw=0.6))
ax.text(x + 0.55, y + 0.56, 'one cluster,', size=5.5, ha='left', va='center', color=DARK)
ax.text(x + 0.55, y + 0.44, 'sign per seqlet', size=5.5, ha='left', va='center', color=DARK)
# a repressor: negative in both conditions, its difference sign flipped
bx = x + 0.12
for k, (c, v) in enumerate([(COL_A, -0.5), (COL_B, -0.9)]):
    ax.add_patch(Rectangle((bx + k * 0.1, y + 0.2), 0.07, v * 0.16, fc=c, ec='none'))
ax.plot([bx - 0.02, bx + 0.2], [y + 0.2, y + 0.2], color=LIGHT, lw=0.6)
ax.text(bx + 0.3, y + 0.14, 'repressor in A and B:\nsign flipped, +1 = stronger in B', size=5, ha='left',
        va='center', color=DARK, linespacing=1.2)
cell_text(1, 3, 'CWM / signed peak, so activating and\nrepressive copies of a motif share\none cluster. Sign from the mean of\n'
                'A and B: +1 = stronger in B,\n\u22121 = stronger in A, kept as a label.', SCAN)

# ================================================================================================
# Similarity and clustering
x, y, w, h = pict(0, 4)
centres = [(x + 0.25, y + 0.55), (x + 0.7, y + 0.6), (x + 0.5, y + 0.18)]
allp = []
for c, col in zip(centres, CLUST):
    p = rng.normal(0, 0.055, (8, 2)) + c
    allp.append((p, col))
P = np.vstack([p for p, _ in allp])
for i in range(len(P)):
    d = np.linalg.norm(P - P[i], axis=1)
    for j in np.argsort(d)[1:4]:
        ax.plot([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]], color=LIGHT, lw=0.4, zorder=1)
for p, col in allp:
    ax.scatter(p[:, 0], p[:, 1], s=4, color=col, lw=0, zorder=3)
ax.text(x + w / 2, y - 0.02, 'kNN graph \u2192 communities', size=5, ha='center', va='top', color=GREY)
cell_text(0, 4, 'Gapped k-mer cosine \u2192 500 nearest\nneighbours \u2192 continuous Jaccard on\naligned scores \u2192 t-SNE-style\n'
                'affinities \u2192 Leiden communities;\ntwo rounds, patterns merged or split.')

x, y, w, h = pict(1, 4)
# a small distance matrix
n = 6
mx, my, ms = x + 0.05, y + 0.14, 0.07
D = np.array([[0, .01, .02, .6, .7, .8], [.01, 0, .02, .5, .6, .7], [.02, .02, 0, .6, .7, .9],
              [.6, .5, .6, 0, .02, .03], [.7, .6, .7, .02, 0, .01], [.8, .7, .9, .03, .01, 0]])
for i in range(n):
    for j in range(n):
        g = 0.25 + 0.7 * D[i, j]
        ax.add_patch(Rectangle((mx + j * ms, my + (n - 1 - i) * ms), ms, ms, fc=(g, g, g), ec='white', lw=0.3))
ax.text(mx + n * ms / 2, my - 0.03, 'p-value at best\nalignment', size=5, ha='center', va='top', color=GREY,
        linespacing=1.1)
# a dendrogram with the cut
dx0, dy0, step = x + 0.56, y + 0.14, 0.06
leaves = [dx0 + k * step for k in range(6)]


def vline(xx, y1, y2):
    ax.plot([xx, xx], [y1, y2], color=DARK, lw=0.6)


def hline(x1, x2, yy):
    ax.plot([x1, x2], [yy, yy], color=DARK, lw=0.6)


for k in range(6):
    vline(leaves[k], dy0, dy0 + 0.05)
# left subtree: (0, 1) then 2; right subtree: (4, 5) then 3
vline(leaves[0], dy0 + 0.05, dy0 + 0.08); vline(leaves[1], dy0 + 0.05, dy0 + 0.08)
hline(leaves[0], leaves[1], dy0 + 0.08)
m1 = (leaves[0] + leaves[1]) / 2
vline(m1, dy0 + 0.08, dy0 + 0.13); vline(leaves[2], dy0 + 0.05, dy0 + 0.13)
hline(m1, leaves[2], dy0 + 0.13)
m12 = (m1 + leaves[2]) / 2
vline(leaves[4], dy0 + 0.05, dy0 + 0.07); vline(leaves[5], dy0 + 0.05, dy0 + 0.07)
hline(leaves[4], leaves[5], dy0 + 0.07)
m2 = (leaves[4] + leaves[5]) / 2
vline(m2, dy0 + 0.07, dy0 + 0.12); vline(leaves[3], dy0 + 0.05, dy0 + 0.12)
hline(leaves[3], m2, dy0 + 0.12)
m345 = (leaves[3] + m2) / 2
vline(m12, dy0 + 0.13, dy0 + 0.5); vline(m345, dy0 + 0.12, dy0 + 0.5)
hline(m12, m345, dy0 + 0.5)
ax.plot([dx0 - 0.04, leaves[-1] + 0.04], [dy0 + 0.2] * 2, color=SCAN, lw=0.7, ls=(0, (2, 1.5)))
ax.text(leaves[-1] + 0.06, dy0 + 0.2, 'p < 0.05', size=5, ha='left', va='center', color=SCAN)
ax.text((dx0 + leaves[-1]) / 2, dy0 - 0.03, 'complete\nlinkage', size=5, ha='center', va='top', color=GREY,
        linespacing=1.1)
cell_text(1, 4, 'Every pair aligned, reverse complement\nallowed, at least 4 bp overlap: distance\n= correlation p-value. Complete-linkage\n'
                'clusters cut at p < 0.05, so every pair\nin a cluster is similar.', SCAN)

# ================================================================================================
# Scale
x, y, w, h = pict(0, 5)
fx, fy, fw, fh = x + 0.08, y + 0.05, 0.48, 0.72
rbox(ax, fx, fy, fw, fh, r=0.03, ec=GREY)
nl = 9
for k in range(nl):
    yy = fy + fh - 0.08 - k * 0.07
    col = DARK if k < 3 else LIGHT
    ax.plot([fx + 0.07, fx + fw - 0.07], [yy, yy], color=col, lw=1.6)
ax.add_patch(Rectangle((fx + 0.03, fy + fh - 0.27), fw - 0.06, 0.24, fc='none', ec=DARK, lw=0.7))
ax.text(fx + fw + 0.05, fy + fh - 0.15, 'first n seqlets:\nfirst K regions', size=5, ha='left', va='center',
        color=DARK, linespacing=1.1)
ax.text(fx + fw + 0.05, fy + 0.2, 'rest unseen', size=5, ha='left', va='center', color=GREY)
ax.text(fx + fw / 2, fy - 0.04, 'input file', size=5, ha='center', va='top', color=GREY)
cell_text(0, 5, 'Cap -n: the first n seqlets per\nmetacluster in file order. Seqlets\ncome region by region, so a capped\n'
                'run keeps the first K regions whole\nand none of the rest.')

x, y, w, h = pict(1, 5)
cons = [(x + 0.3, y + 0.55), (x + 0.85, y + 0.6), (x + 0.6, y + 0.18)]
for c, col in zip(cons, CLUST):
    p = rng.normal(0, 0.07, (18, 2)) + c
    sub = rng.random(18) < 0.35
    ax.scatter(p[~sub, 0], p[~sub, 1], s=3, color=LIGHT, lw=0, zorder=2)
    ax.scatter(p[sub, 0], p[sub, 1], s=4, color=col, lw=0, zorder=3)
    for q in p[~sub][:3]:
        arrow(ax, tuple(q), c, color=GREY, lw=0.4, scale=3)
    ax.scatter([c[0]], [c[1]], s=22, marker='*', color=col, ec='white', lw=0.3, zorder=5)
ax.text(x + w / 2, y - 0.02, 'subsample \u2605 consensus \u2190 the rest', size=5, ha='center', va='top', color=GREY)
cell_text(1, 5, 'No cap: a random 20,000 seqlets\nbuild the distance matrix and the\nconsensus CWMs; every other seqlet\n'
                'joins its nearest consensus.\nClusters of 3 or more kept.', SCAN)

# ================================================================================================
# Naming
x, y, w, h = pict(0, 6)
logo(x + 0.08, y + 0.35, 0.4, 0.26, [[('T', .9)], [('G', .95)], [('A', .5), ('G', .4)], [('C', .9)], [('A', .8)]])
arrow(ax, (x + 0.52, y + 0.47), (x + 0.66, y + 0.47), color=GREY)
ax.text(x + 0.7, y + 0.6, 'Tomtom', size=5.5, ha='left', va='center', color=DARK)
for k, nm in enumerate(['TF 1', 'TF 2', 'TF 3']):
    ax.text(x + 0.7, y + 0.45 - k * 0.12, nm, size=5, ha='left', va='center', color=GREY)
cell_text(0, 6, 'Each pattern matched by Tomtom\nagainst a motif database and\nnamed by its top TF hits.')

x, y, w, h = pict(1, 6)
logo(x + 0.02, y + 0.5, 0.34, 0.24, [[('T', .9)], [('G', .95)], [('A', .5), ('G', .4)], [('C', .9)], [('A', .8)]])
arrow(ax, (x + 0.4, y + 0.62), (x + 0.5, y + 0.62), color=GREY)
tx = x + 0.78
ax.text(tx, y + 0.78, 'JASPAR family', size=5.5, ha='center', va='center', color=DARK)
ax.plot([tx, tx], [y + 0.72, y + 0.64], color=GREY, lw=0.6)
ax.plot([tx - 0.22, tx + 0.22], [y + 0.64] * 2, color=GREY, lw=0.6)
for dx, col, lw in [(-0.22, GREY, 0.6), (0, GREY, 0.6), (0.22, DARK, 1.0)]:
    ax.plot([tx + dx] * 2, [y + 0.64, y + 0.52], color=col, lw=lw)
    ax.add_patch(Circle((tx + dx, y + 0.49), 0.03, fc=SCAN if dx > 0 else LIGHT, ec='none'))
ax.plot([tx - 0.28, tx + 0.28], [y + 0.56] * 2, color=SCAN, lw=0.6, ls=(0, (2, 1.5)))
ax.text(tx, y + 0.4, 'subfamilies, split at the\nsame cut as the clusters', size=5, ha='center', va='top',
        color=GREY, linespacing=1.1)
ax.text(x + w / 2, y + 0.1, 'cluster first, name after', size=5.5, ha='center', va='center', color=DARK)
cell_text(1, 6, 'Clusters first, names after: JASPAR\nfamilies split into subfamilies at the\nsame cut, each cluster takes the family\n'
                'and subfamily of its best matrix.', SCAN)

out = Path(__file__).resolve().parent / 'methods_vs_tfmodisco.svg'
fig.savefig(out)
print(out)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], dpi=220)
