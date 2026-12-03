"""
Figures: cluster logos, the motif bubble summary, the cluster report and the walkthrough figures of
`Analysis`. The marginalization figures are in `diffgrammar.marginalize.plots`.

`style()` sets the manuscript defaults (Nature sizing, 9 pt text, thin axes, no top/right spines).
Colours for the two conditions of a contrast are passed in, so a figure reads the same in every
project: condition A on the left / negative end, condition B on the right / positive end.
"""
from __future__ import annotations

import functools
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

BASE_COLORS = {'A': '#109648', 'C': '#255C99', 'G': '#F7B32B', 'T': '#D62839'}
DEFAULT_A, DEFAULT_B = '#3D8B37', '#E8862E'
EQUAL_COLOR = '#b0b0b0'       # seqlets equal in both conditions (sign 0)

RC = {
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'xtick.major.size': 3, 'ytick.major.size': 3,
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 200, 'savefig.dpi': 300,
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'pdf.fonttype': 42, 'ps.fonttype': 42,
}


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC)


def diverging_cmap(color_a: str = DEFAULT_A, color_b: str = DEFAULT_B):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('a_white_b', [color_a, '#FFFFFF', color_b], N=256)


# -- logos ------------------------------------------------------------------------------------
def plot_cwm(cwm: np.ndarray, ax, colors: Optional[dict] = None) -> None:
    """One (L, 4) matrix as a sequence logo, no axes; letters below the line are negative."""
    import logomaker
    logomaker.Logo(pd.DataFrame(cwm, columns=list('ACGT')), ax=ax,
                   color_scheme=colors or BASE_COLORS, show_spines=False)
    ax.axhline(0, color='k', linewidth=0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_cluster_logos(cluster_ids: Sequence[int], consensus: Sequence[np.ndarray], summary: pd.DataFrame,
                       hits: Optional[dict] = None, ncols: int = 6, n_show: int = 24):
    """Grid of consensus logos for the largest clusters, titled with size, sign split and best TFs."""
    import matplotlib.pyplot as plt
    shown = summary.head(n_show)
    nrows = int(np.ceil(len(shown) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.2, nrows * 0.95))
    axes = np.atleast_1d(axes).ravel()
    by_id = dict(zip(cluster_ids, consensus))
    for ax, (_, row) in zip(axes, shown.iterrows()):
        cid = int(row['cluster'])
        plot_cwm(by_id[cid], ax)
        tfs = ' / '.join(h['tf'] for h in (hits or {}).get(cid, [])[:2])
        ax.set_title(f'cl{cid}  n={row["n_seqlets"]}  +{row["n_pos"]}/-{row["n_neg"]}'
                     + (f'/={int(row["n_equal"])}' if row.get('n_equal', 0) else '')
                     + (f'\n{tfs}' if tfs else ''), fontsize=5, pad=1)
    for ax in axes[len(shown):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


# -- motif bubble summary ---------------------------------------------------------------------
def plot_motif_bubbles(table: pd.DataFrame, motifs: Sequence[str], columns: Sequence[tuple],
                       level: str = 'subfamily', logos: Optional[Dict[str, np.ndarray]] = None,
                       column_labels: Optional[Sequence[str]] = None, color_a: str = DEFAULT_A,
                       color_b: str = DEFAULT_B, label_a: str = 'A', label_b: str = 'B',
                       max_size: float = 220.0, effect_lim: Optional[float] = None, color_by: str = 'none',
                       ratio: Optional[pd.Series] = None, ratio_label: str = 'log2 prevalence ratio',
                       ratio_lim: Optional[float] = None, row_labels: Optional[Dict[str, str]] = None,
                       de: Optional[Dict[str, pd.DataFrame]] = None, de_label: str = 'log2FC'):
    """
    Rows are motifs, columns (set_name, contrast) pairs; bubble area is prevalence (% of regions).

    color_by 'none' draws grey bubbles; 'effect' colours them by the median signed effect (A colour
    negative, B colour positive). When the region classes were selected on the predicted contrast,
    the effect sign follows the class by construction, so 'none' is the default. `ratio` (motif ->
    value, e.g. the log2 prevalence ratio between two classes) adds a column of coloured squares
    with its own scale, which compares classes without using the sign. An optional logo column
    shows one representative matrix per motif. row_labels (motif -> text) replaces a motif's name. `de` (motif -> gene,
    log2fc, padj of its candidate TFs, see expression.tf_members) adds a column of their fold changes (B over A), those
    with padj < 0.05 named and coloured by direction: B's colour up in B, A's colour up in A.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    t = table.set_index([level, 'set_name', 'contrast'])
    pct = np.full((len(motifs), len(columns)), np.nan)
    eff = np.full_like(pct, np.nan)
    for i, m in enumerate(motifs):
        for j, (s, c) in enumerate(columns):
            if (m, s, c) in t.index:
                pct[i, j] = t.loc[(m, s, c), 'prevalence_pct']
                eff[i, j] = t.loc[(m, s, c), 'median_effect']
    cmap = diverging_cmap(color_a, color_b)
    vmax = np.nanmax(pct)
    n_col = len(columns) + (1 if ratio is not None else 0)

    # the figure is as wide as its parts: motif labels (measured), logos, bubble columns, legend and colour bar
    names = [(row_labels or {}).get(m, m) for m in motifs]
    label_w = _text_width(names, 7) + 0.1
    logo_w, bubble_w = (0.9 if logos else 0.0), 0.55 * n_col
    de_w = 1.0 if de else 0.0
    right_w = 1.0 + (0.8 if ratio is not None or color_by == 'effect' else 0.0)
    fig = plt.figure(figsize=(label_w + logo_w + de_w + bubble_w + right_w, max(0.26 + 0.1 * bool(de), 0.26) * len(motifs) + 1.0), constrained_layout=True)
    widths = [w for w in (logo_w, de_w, bubble_w) if w]
    gs = fig.add_gridspec(1, len(widths), width_ratios=widths) if len(widths) > 1 else None
    ax = fig.add_subplot(gs[0, -1]) if gs is not None else fig.add_subplot()
    y = np.arange(len(motifs))[::-1]
    if color_by == 'effect':
        lim = effect_lim or float(np.nanpercentile(np.abs(eff), 90)) or 1.0
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    for j in range(len(columns)):
        ok = ~np.isnan(pct[:, j])
        c = cmap(norm(np.clip(eff[ok, j], -lim, lim))) if color_by == 'effect' else '#BBBBBB'
        ax.scatter(np.full(ok.sum(), j), y[ok], s=pct[ok, j] / vmax * max_size, c=c,
                   edgecolors='#555555', linewidths=0.3)
    labels = list(column_labels or [f'{s}\n{c}' for s, c in columns])
    if ratio is not None:
        r = np.array([ratio.get(m, np.nan) for m in motifs], float)
        rl = ratio_lim or float(np.nanpercentile(np.abs(r), 95)) or 1.0
        rnorm = TwoSlopeNorm(vmin=-rl, vcenter=0, vmax=rl)
        ok = ~np.isnan(r)
        ax.scatter(np.full(ok.sum(), len(columns)), y[ok], s=55, marker='s', c=cmap(rnorm(np.clip(r[ok], -rl, rl))),
                   edgecolors='#555555', linewidths=0.3)
        labels.append('Ratio')
        sm = plt.cm.ScalarMappable(norm=rnorm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, shrink=0.35, pad=0.02, extend='both')
        cb.set_label(ratio_label, fontsize=7)
        cb.ax.tick_params(labelsize=6)
    elif color_by == 'effect':
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, shrink=0.35, pad=0.02, extend='both')
        cb.set_label(f'Median effect ({label_b} − {label_a})', fontsize=7)
        cb.ax.tick_params(labelsize=6)
    ax.set_xticks(range(n_col))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlim(-0.6, n_col - 0.4)
    ax.set_ylim(-0.7, len(motifs) - 0.3)
    ax.spines[['left', 'bottom']].set_visible(False)
    ax.tick_params(length=0)
    for frac in (0.25, 1.0):
        ax.scatter([], [], s=frac * max_size, c='#DDDDDD', edgecolors='#555555', linewidths=0.3,
                   label=f'{frac * vmax:.0f}%')
    ax.legend(title='Regions with motif', loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False,
              fontsize=6, title_fontsize=6, labelspacing=1.2)
    if de:
        dax = fig.add_subplot(gs[0, 1 if logos else 0], sharey=ax)
        lim = float(np.ceil(max((np.abs(d['log2fc']).max() for d in de.values() if len(d)), default=1.0) * 1.1))
        for ri, (yi, m) in enumerate(zip(y, motifs)):
            d = de.get(m)
            if d is None or not len(d):
                continue
            v = d['log2fc'].to_numpy(float)
            sig = (d['padj'] < 0.05).to_numpy()
            yj = yi + np.random.default_rng(ri).uniform(-0.28, 0.28, len(d))
            k = int(sig.sum())                   # the named ones one above the other, by fold change, so names do not overlap
            yj[np.flatnonzero(sig)[np.argsort(v[sig])]] = yi + (np.linspace(-0.28, 0.28, k) if k > 1 else 0.0)
            col = np.where(v[sig] > 0, color_b, color_a)          # up in B in B's colour, up in A in A's
            dax.scatter(v[~sig], yj[~sig], s=5, color='#bdbdbd', linewidths=0, zorder=2)
            dax.scatter(v[sig], yj[sig], s=11, c=col, linewidths=0, zorder=3)
            for g, x_, yy, c_ in zip(d['gene'][sig], v[sig], yj[sig], col):
                dax.text(x_ + (0.06 if x_ >= 0 else -0.06) * lim, yy, g, fontsize=5, color=c_, ha='left' if x_ >= 0 else 'right',
                         va='center', fontstyle='italic', clip_on=False)
        dax.axvline(0, color='black', lw=0.3)
        dax.set_xlim(-lim, lim)
        dax.set_xlabel(de_label, fontsize=7)
        dax.tick_params(labelsize=6, labelleft=False, left=False, length=1.5)
        dax.spines[['left']].set_visible(False)
        if not logos:
            dax.tick_params(labelleft=True)
            ax.tick_params(labelleft=False)
    if logos:
        # logos live on an axis that shares y with the bubbles, so row i of both is the same height; the
        # motif labels move to its left so each logo sits between its label and its bubbles
        lax = fig.add_subplot(gs[0, 0], sharey=ax)
        lax.set_xticks([])
        lax.spines[:].set_visible(False)
        lax.tick_params(length=0)
        ax.tick_params(labelleft=False)
        for yi, m in zip(y, motifs):
            if m in logos:
                inset = lax.inset_axes([0.0, yi - 0.4, 1.0, 0.8], transform=lax.get_yaxis_transform())
                plot_cwm(logos[m], inset)
                inset.set_frame_on(False)
    return fig


BOX_MARGIN = 0.05       # room beyond the farthest whisker or flier, as a share of its distance from zero


def _box_limit(boxplots: Sequence[dict]) -> float:
    """
    The half-width of a symmetric axis that shows every horizontal box whole: the farthest whisker end, or flier when
    shown, from zero, read from the drawn artists (so matplotlib's own whisker rule), plus BOX_MARGIN. 1 when nothing drew.
    """
    reach = [np.nanmax(np.abs(np.asarray(line.get_xdata(), float))) for bp in boxplots
             for line in bp['whiskers'] + bp['fliers'] if len(line.get_xdata())]
    return float(max(reach)) * (1 + BOX_MARGIN) if reach and max(reach) > 0 else 1.0


def _text_width(labels: Sequence[str], size: float) -> float:
    """Width in inches of the longest label at a font size, from its glyph outlines (no renderer needed)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath
    prop, ttp = FontProperties(size=size), TextToPath()
    return max((ttp.get_text_width_height_descent(str(s), prop, ismath=False)[0] for s in labels), default=0.0) / 72


#: the first ten family colours, picked by hand; family_colors extends them when a figure has more families
FAMILY_COLORS = ['#2E7D74', '#C2561F', '#7B5EA7', '#8C6D31', '#CC79A7', '#4F8F3C', '#B5892B', '#3D6E8C', '#9B3B5A', '#5C7A29']
SINGLE_FAMILY_C = '#cfcfcf'


def _lab(rgb) -> np.ndarray:
    """sRGB in [0, 1], shape (..., 3), to CIELAB (D65 white)."""
    rgb = np.asarray(rgb, float)
    lin = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = lin @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


@functools.lru_cache(maxsize=None)
def _family_colors(n: int) -> tuple:
    from matplotlib.colors import to_hex, to_rgb
    if n <= len(FAMILY_COLORS):
        return tuple(FAMILY_COLORS[:n])
    g = np.linspace(0, 1, 33)
    cand = np.stack(np.meshgrid(g, g, g, indexing='ij'), axis=-1).reshape(-1, 3)
    lab = _lab(cand)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    keep = (lab[:, 0] >= 36) & (lab[:, 0] <= 70) & (chroma >= 22) & (chroma <= 65)     # the hand-picked ten's range
    cand, lab = cand[keep], lab[keep]
    taken = _lab([to_rgb(c) for c in FAMILY_COLORS + [SINGLE_FAMILY_C]])
    dist = np.linalg.norm(lab[:, None] - taken[None], axis=-1).min(axis=1)
    out = list(FAMILY_COLORS)
    while len(out) < n:
        k = int(np.argmax(dist))
        out.append(to_hex(cand[k]))
        dist = np.minimum(dist, np.linalg.norm(lab - lab[k], axis=1))
    return tuple(out)


def family_colors(n: int) -> list:
    """
    n distinct colours for n families: FAMILY_COLORS first, then each next colour the candidate farthest (CIELAB
    distance) from every colour already in use and from the single-family grey. Candidates are an sRGB grid kept to the
    lightness (36 to 70) and saturation (22 to 65) of the hand-picked ten, so the extra colours are as muted as the
    first and none is grey, pale or neon. The same n always gives the same colours, so a family list is coloured alike
    in the report and the viewer. Up to 60 families no two colours are closer than the closest two of the first ten.
    """
    return list(_family_colors(int(n)))


def plot_cooc_counts(labels: Sequence[str], families: Sequence[str], panels: Sequence[dict], title: str = '',
                     legend_title: str = 'Grouped and coloured by family', single: str = 'family with one motif here',
                     dot_label: str = 'more often together than independence (FDR < 0.05)', ncols: Optional[int] = None,
                     color_singles: bool = False, pairs: Optional[Sequence[Sequence[dict]]] = None, max_pairs: int = 4):
    """
    Motif co-occurrence as absolute region counts, one panel per class. panels: dicts with title, color, with (regions
    carrying each motif), both (n x n regions carrying both) and sig (n x n, +1 where the pair occurs together more
    often than independence). Bars on top: each motif's regions; heatmap: regions carrying both, on one power scale
    (gamma 0.45) for every panel, the diagonal grey; dots: sig > 0; colour strips left of the rows and under the
    columns, against the names: the motifs' families, grey for a family with one motif here, or its own colour with
    color_singles. The figure grows with the number of motifs.
    ncols: panels per row (default all in one row), so that two runs' classes can sit one run above the other, every
    panel on the same motifs; the colour bar is then shorter and centred. pairs: per panel, the pairs to show as
    cards in a column right of it, at most max_pairs, each a dict with i, j (the two motifs' indices), logos (their
    two (L, 4) matrices), names (their two labels), optionally tfs (their best-match TFs, under the logos) and text
    (a line at the bottom); an arrow leads from the pair's cell, which gets a ring, to its card.
    """
    import matplotlib.pyplot as plt
    from collections import Counter
    from matplotlib.colors import PowerNorm
    n, k_p = len(labels), len(panels)
    ncols = k_p if not ncols else min(ncols, k_p)
    n_rows = -(-k_p // ncols)
    multi = list(dict.fromkeys(families)) if color_singles else [g for g, c in Counter(families).items() if c > 1]
    fam_col = dict(zip(multi, family_colors(len(multi))))
    lab_w = _text_width(labels, 7)
    left, panel_w, gap, cbar = lab_w + 0.25, 0.21 * n + 0.45, 0.8, 0.14       # the gap holds the next bars' axis
    heat_h, bar_h, top, bottom = 0.165 * n + 0.38, 0.85, 0.95, 0.72 * lab_w + 0.3
    top += 0.22 * title.count('\n')                                             # a second title line needs its own room
    cards_of = [list(p)[:max_pairs] for p in pairs] if pairs is not None else [[] for _ in panels]
    cw, ch, cgap = 1.5, 1.05, 0.1                                               # a card: two logos side by side
    extra = [max([cw + 0.22 for k in range(k_p) if k % ncols == c and cards_of[k]] or [0.0]) for c in range(ncols)]
    row_h = bottom + heat_h + 0.06 + bar_h + top
    slot_x = [left + sum(panel_w + extra[c_] + gap for c_ in range(c)) for c in range(ncols)]
    W = slot_x[-1] + panel_w + extra[-1] + 0.25 + cbar + 0.75
    H = n_rows * row_h
    vmax = max(1, max(int(np.max(p['both'])) for p in panels))
    norm, cmap = PowerNorm(0.45, vmin=0, vmax=vmax), plt.get_cmap('YlGnBu')
    bounds = [i for i in range(1, n) if families[i] != families[i - 1]]
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(W, H))
        for k, pnl in enumerate(panels):
            row, col = divmod(k, ncols)
            x0 = slot_x[col]
            base = (n_rows - 1 - row) * row_h
            y0 = base + bottom
            ax = fig.add_axes((x0 / W, y0 / H, panel_w / W, heat_h / H))
            axb = fig.add_axes((x0 / W, (y0 + heat_h + 0.06) / H, panel_w / W, bar_h / H), sharex=ax)
            marg, col = list(pnl['with']), pnl['color']
            axb.bar(range(n), marg, color=col, width=0.72, linewidth=0)
            top_v = max(max(marg), 1)
            for i, v in enumerate(marg):
                axb.text(i, v + top_v * 0.05, f'{v}', ha='center', va='bottom', fontsize=5.6, color=col, fontweight='bold',
                         rotation=90)
            axb.set_ylim(0, top_v * 1.32)
            axb.tick_params(axis='x', bottom=False, labelbottom=False)
            axb.tick_params(axis='y', labelsize=6)
            axb.spines[['top', 'right', 'bottom']].set_visible(False)
            axb.set_ylabel('regions\nwith motif', fontsize=7.5, color=col, linespacing=1.2)
            axb.set_title(pnl['title'], fontsize=12, pad=8, color='#222222',          # the class as a light tint behind
                          bbox=dict(boxstyle='round,pad=0.3,rounding_size=0.4', fc=col, alpha=0.14, ec='none'))
            im = ax.imshow(np.asarray(pnl['both']), cmap=cmap, norm=norm, aspect='auto')
            for i in range(n):
                ax.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, color='#d8d8d8'))
            yy, xx = np.nonzero(np.asarray(pnl['sig']) > 0)
            ax.scatter(xx, yy, s=8, c='#16222B', linewidths=0, zorder=4)
            sw, sg = 0.55, 0.22                                  # family strip width and gap, in cells
            for i, g in enumerate(families):                     # strips left of the rows, under the columns
                c = fam_col.get(g, SINGLE_FAMILY_C)
                ax.add_patch(plt.Rectangle((i - .5, n - .5 + sg), 1, sw, color=c, clip_on=False, zorder=5))
                ax.add_patch(plt.Rectangle((-.5 - sg - sw, i - .5), sw, 1, color=c, clip_on=False, zorder=5))
            for b in bounds:
                ax.axhline(b - .5, color='white', lw=1.1, zorder=6)
                ax.axvline(b - .5, color='white', lw=1.1, zorder=6)
            ax.set_xlim(-.5 - sg - sw - 0.1, n - 0.5)
            ax.set_ylim(n - .5 + sg + sw + 0.1, -0.5)             # the names hang right under the column strip
            cards = cards_of[k]
            if cards:                                            # the pairs as logo cards right of the panel, tied to their cells
                import textwrap
                from matplotlib.patches import ConnectionPatch, FancyBboxPatch
                cards = sorted(cards, key=lambda pr: (min(pr['i'], pr['j']), max(pr['i'], pr['j'])))   # by row: no crossings
                cx = x0 + panel_w + 0.22
                top_y = y0 + heat_h + 0.06 + bar_h                 # the column hangs from the top of the bars
                for m, pr in enumerate(cards):
                    cy = top_y - (m + 1) * ch - m * cgap
                    card = fig.add_axes((cx / W, cy / H, cw / W, ch / H))
                    card.set_axis_off()
                    card.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle='round,pad=0,rounding_size=0.05',
                                                  fc='#f6f6f6', ec='none', transform=card.transAxes, clip_on=False))
                    for x_, lg, nm, tf in ((0.04, pr['logos'][0], pr['names'][0], (pr.get('tfs') or (None, None))[0]),
                                           (0.54, pr['logos'][1], pr['names'][1], (pr.get('tfs') or (None, None))[1])):
                        ins = card.inset_axes([x_, 0.27, 0.42, 0.42])
                        plot_cwm(lg, ins)
                        ins.set_axis_off()
                        card.text(x_ + 0.21, 0.72, textwrap.fill(str(nm), 19), ha='center', va='bottom', fontsize=5.4,
                                  color='#222222', linespacing=1.15, transform=card.transAxes)
                        if tf:
                            card.text(x_ + 0.21, 0.2, str(tf), ha='center', va='top', fontsize=6, style='italic',
                                      color='#333333', transform=card.transAxes)
                    card.text(0.5, 0.47, '+', ha='center', va='center', fontsize=10, color='#8a8a8a', transform=card.transAxes)
                    if pr.get('text'):
                        card.text(0.5, 0.03, pr['text'], ha='center', va='bottom', fontsize=5.6, color='#444444',
                                  transform=card.transAxes)
                    i, j = sorted((int(pr['i']), int(pr['j'])))
                    ax.scatter([j], [i], s=36, facecolors='none', edgecolors='#16222B', linewidths=0.9, zorder=7)
                    fig.add_artist(ConnectionPatch(xyA=(j, i), coordsA='data', axesA=ax, xyB=(0.0, 0.5),
                                                   coordsB='axes fraction', axesB=card, arrowstyle='-|>',
                                                   mutation_scale=6, lw=0.6, color='#16222B', alpha=0.9,
                                                   connectionstyle='arc3,rad=-0.08', zorder=20, clip_on=False))
            ax.set_xticks(range(n), labels, rotation=45, ha='right', fontsize=7)
            ax.set_yticks(range(n), labels if col == 0 else [''] * n, fontsize=7)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
        cb_h = heat_h if n_rows == 1 else 0.6 * heat_h
        cb_y = bottom if n_rows == 1 else (H - cb_h) / 2
        cax = fig.add_axes(((slot_x[-1] + panel_w + extra[-1] + 0.25) / W, cb_y / H, cbar / W, cb_h / H))
        cb = fig.colorbar(im, cax=cax)
        cb.set_label('regions carrying both motifs', fontsize=8.5)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7.5)
        h = [plt.Line2D([], [], marker='o', ls='', ms=4.5, mfc='#16222B', mec='none')]
        h += [plt.Rectangle((0, 0), 1, 1, color=fam_col[g]) for g in multi]
        names = [dot_label] + multi
        if not color_singles:
            h.append(plt.Rectangle((0, 0), 1, 1, color=SINGLE_FAMILY_C))
            names.append(single)
        fig.legend(h, names, loc='upper center', ncol=4, frameon=False, fontsize=7.6,
                   bbox_to_anchor=(0.5, 0.0), title=legend_title, title_fontsize=8.5)
        if title:
            fig.suptitle(title, fontsize=13, y=1 - 0.12 / H, va='top', linespacing=1.4)
    return fig


def plot_cluster_report(meta: pd.DataFrame, clusters: Sequence[int], logos: Dict[int, np.ndarray],
                        names: Dict[int, str], sets: Sequence[str], contrasts: Sequence[str],
                        attributed: Dict[tuple, int], set_labels: Optional[Dict[str, str]] = None,
                        color_a: str = DEFAULT_A, color_b: str = DEFAULT_B, label_a: str = 'A', label_b: str = 'B',
                        split: Optional[int] = None, row_height: float = 0.42, title: str = '',
                        targets: Optional[Dict[tuple, np.ndarray]] = None, target_ref: Optional[Dict[str, float]] = None,
                        target_label: str = 'Gene log2FC'):
    """
    One row per cluster: its logo, then for each region set two panels with one slot per contrast: the
    cluster's seqlets stronger in A, equal in both (grey, when any) and stronger in B (stacked bars, counts
    beside them), and each condition's contribution at those seqlets (mot_max_a, mot_max_b; boxes without
    outliers). attributed: (set, contrast)
    -> regions attributed, for the headers. split: a dotted line after this many rows (stronger in B first).
    targets: (cluster, set) -> the fold changes of the genes of the regions where the cluster has a seqlet, which adds
    a third panel per set, one box per cluster; target_ref: set -> the median over the set's regions, dashed.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    n, nc = len(clusters), len(contrasts)
    slot = 0.8 / nc
    pos = [-0.4 + (k + 0.5) * slot for k in range(nc)]          # centre of contrast k inside a row
    m = meta[meta['cluster'].isin(clusters) & meta['set_name'].isin(sets) & meta['contrast'].isin(contrasts)]
    groups = dict(list(m.groupby(['cluster', 'set_name', 'contrast'])))
    sizes = m.groupby(['cluster', 'set_name', 'contrast']).size()
    cmax = float(sizes.max()) if len(sizes) else 1.0
    box = dict(showfliers=False, patch_artist=True, manage_ticks=False, orientation='horizontal', widths=slot * 0.34,
               medianprops=dict(color='black', linewidth=0.6), whiskerprops=dict(linewidth=0.5),
               capprops=dict(linewidth=0.5), boxprops=dict(linewidth=0.5))

    per = 3 if targets is not None else 2                      # panels per set
    widths = [1.2] + ([1.0, 1.3, 1.2] if targets is not None else [1.1, 1.4]) * len(sets)
    fig, axes = plt.subplots(1, len(widths), sharey=True, figsize=(sum(widths) + 0.9, row_height * n + 1.5),
                             gridspec_kw={'width_ratios': widths}, constrained_layout=True)
    y = np.arange(n)
    drawn, drawn_t = [], []
    lax = axes[0]
    lax.set_yticks(y, [names.get(c, f'cl{c}') for c in clusters], fontsize=7)
    lax.set_ylim(n - 0.5, -0.5)
    lax.set_xticks([])
    lax.spines[:].set_visible(False)
    lax.tick_params(length=0)
    for yi, c in zip(y, clusters):
        inset = lax.inset_axes([0.0, yi - 0.4, 1.0, 0.8], transform=lax.get_yaxis_transform())
        plot_cwm(logos[c], inset)
        inset.set_frame_on(False)
    for j, s in enumerate(sets):
        cax, eax = axes[1 + per * j], axes[2 + per * j]
        tax = axes[3 + per * j] if targets is not None else None
        for ax in (cax, eax) + ((tax,) if tax is not None else ()):
            ax.tick_params(left=False, labelleft=False)
            ax.spines['left'].set_visible(False)
            for yi in y[1::2]:
                ax.axhspan(yi - 0.5, yi + 0.5, color='#F4F4F4', lw=0, zorder=0)
            if split:
                ax.axhline(split - 0.5, color='#999999', lw=0.5, ls=':')
        for i, c in enumerate(clusters):
            for k, ct in enumerate(contrasts):
                g = groups.get((c, s, ct))
                na, neq, nb = ((int((g['sign'] < 0).sum()), int((g['sign'] == 0).sum()), int((g['sign'] > 0).sum()))
                               if g is not None else (0, 0, 0))
                cax.barh(i + pos[k], na, height=slot * 0.75, color=color_a, lw=0)
                if neq:
                    cax.barh(i + pos[k], neq, left=na, height=slot * 0.75, color=EQUAL_COLOR, lw=0)
                cax.barh(i + pos[k], nb, left=na + neq, height=slot * 0.75, color=color_b, lw=0)
                if na + neq + nb:        # each count starts where the one before ends, measured in points
                    xy, dx = (na + neq + nb, i + pos[k]), 2.0
                    for text, color in ((f'{na}', color_a), (f'{neq}', EQUAL_COLOR), (f'{nb}', color_b)):
                        if color == EQUAL_COLOR and not neq:
                            continue
                        cax.annotate(text, xy, xytext=(dx, 0), textcoords='offset points', color=color, fontsize=5.5,
                                     va='center')
                        dx += 3 + 72 * _text_width([text], 5.5)
        for k, ct in enumerate(contrasts):
            for col, color, side in (('mot_max_a', color_a, -1), ('mot_max_b', color_b, 1)):
                data, ys = [], []
                for i, c in enumerate(clusters):
                    g = groups.get((c, s, ct))
                    v = g[col].dropna().to_numpy(float) if g is not None else np.array([])
                    if len(v):
                        data.append(v)
                        ys.append(i + pos[k] + side * slot * 0.2)
                if data:
                    bp = eax.boxplot(data, positions=ys, **box)
                    drawn.append(bp)
                    for patch in bp['boxes']:
                        patch.set_facecolor(color)
                        patch.set_alpha(0.8)
        eax.axvline(0, color='#999999', lw=0.4, zorder=0)
        if tax is not None:
            data, ys = [], []
            for i, c in enumerate(clusters):
                v = np.asarray(targets.get((c, s), []), float)
                v = v[np.isfinite(v)]
                if len(v):
                    data.append(v)
                    ys.append(i)
            if data:
                bp = tax.boxplot(data, positions=ys, **{**box, 'widths': 0.5})
                drawn_t.append(bp)
                for patch in bp['boxes']:
                    patch.set_facecolor(TARGET_COLOR)
                    patch.set_alpha(0.85)
            tax.axvline(0, color='#999999', lw=0.4, zorder=0)
            if target_ref and np.isfinite(target_ref.get(s, np.nan)):
                tax.axvline(target_ref[s], color='#555555', lw=0.6, ls='--', zorder=1)
            tax.set_xlabel(target_label)
        cax.set_xlim(0, 1.45 * cmax)
        cax.set_xlabel('Seqlets')
        eax.set_xlabel('Contribution\nat the seqlet' if tax is not None else 'Contribution at the seqlet')
        with_seqlet = [meta.loc[(meta['set_name'] == s) & (meta['contrast'] == ct), 'coord'].nunique() for ct in contrasts]
        info = (f'{with_seqlet[0]:,} of {attributed.get((s, contrasts[0]), 0):,} regions with a seqlet' if nc == 1 else
                '; '.join(f'{ct} {w:,}/{attributed.get((s, ct), 0):,}' for ct, w in zip(contrasts, with_seqlet)))
        cax.set_title(f'{(set_labels or {}).get(s, s)}\n{info}', loc='left', fontsize=8)
    elim = _box_limit(drawn)               # every box whole, on one scale across the sets
    for j in range(len(sets)):
        axes[2 + per * j].set_xlim(-elim, elim)
    if targets is not None:                # the genes on one scale too, every box whole
        tlim = _box_limit(drawn_t)
        for j in range(len(sets)):
            axes[3 + per * j].set_xlim(-tlim, tlim)
    if nc > 1:
        last = axes[-1]
        for i in y:
            for k, ct in enumerate(contrasts):
                last.text(1.02, i + pos[k], ct, transform=last.get_yaxis_transform(), fontsize=6, va='center')
    handles = [Patch(color=color_a, label=label_a), Patch(color=color_b, label=label_b)]
    if (m['sign'] == 0).any():
        handles.insert(1, Patch(color=EQUAL_COLOR, label='equal in both'))
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False, fontsize=7)
    if title:
        fig.suptitle(title, fontsize=9)
    return fig


def plot_contributions(contrib: np.ndarray, seqlets: Sequence[dict], ax, window: Optional[tuple] = None,
                       color_a: str = DEFAULT_A, color_b: str = DEFAULT_B, label: str = 'Contribution (B − A)'):
    """
    Contrast contribution per position as bars (B colour above zero, A colour below), with each
    seqlet's span shaded and its cut drawn as dotted lines.
    """
    lo, hi = window or (0, len(contrib))
    x = np.arange(lo, hi)
    c = np.asarray(contrib)[lo:hi]
    ax.bar(x, c, width=1.0, color=np.where(c >= 0, color_b, color_a), linewidth=0)
    for s in seqlets:
        if lo <= s['start'] < hi:
            ax.axvspan(s['start'] - 0.5, s['end'] - 0.5, color='#999999', alpha=0.18, lw=0)
    if seqlets:
        cut = seqlets[0]['cut']
        for y in (cut, -cut):
            ax.axhline(y, color='#555555', lw=0.5, ls=':')
    ax.axhline(0, color='black', lw=0.5)
    ax.set_xlim(lo - 0.5, hi - 0.5)
    ax.set_xlabel('Input position (bp)')
    ax.set_ylabel(label)


# -- walkthrough figures (diffgrammar.analysis) -----------------------------------------------
def plot_tracks(tracks: Dict[str, np.ndarray], colors: Optional[Dict[str, tuple]] = None, title: str = '',
                width: float = 7.0, row_height: float = 1.3):
    """
    One contribution track per row over the whole input, sharing the x axis. tracks: label -> (L,);
    colors: label -> (colour below zero, colour above zero), grey by default.
    """
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(tracks), 1, figsize=(width, row_height * len(tracks) + 0.3), sharex=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (label, c) in zip(axes, tracks.items()):
        neg, pos = (colors or {}).get(label, ('#999999', '#444444'))
        plot_contributions(c, [], ax, color_a=neg, color_b=pos, label=label)
    for ax in axes[:-1]:
        ax.set_xlabel('')
    if title:
        axes[0].set_title(title, fontsize=9)
    return fig


def plot_seqlet_window(contrib: np.ndarray, seqlets: Sequence[dict], window: Optional[tuple] = None,
                       color_a: str = DEFAULT_A, color_b: str = DEFAULT_B, label: str = 'Contribution (B − A)',
                       title: str = '', width: float = 7.0, height: float = 2.0):
    """plot_contributions as a figure: one region's contributions with its seqlets shaded and the cut dotted."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    plot_contributions(contrib, seqlets, ax, window=window, color_a=color_a, color_b=color_b, label=label)
    if title:
        ax.set_title(title, fontsize=9)
    return fig


def plot_logo_grid(rows: Sequence[Sequence[tuple]], row_labels: Optional[Sequence[str]] = None,
                   width: Optional[float] = None, row_height: float = 0.95, title_size: float = 7):
    """
    Logos in a grid. rows: a list of rows, each a list of (cwm, title); row_labels name the rows. Letters
    above the line are positive, below negative.
    """
    import matplotlib.pyplot as plt
    ncol = max(len(r) for r in rows)
    width = width or min(7.0, 1.25 * ncol + 0.2)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(width, row_height * len(rows)), squeeze=False,
                             constrained_layout=True)
    for i, row in enumerate(rows):
        for j in range(ncol):
            ax = axes[i, j]
            if j >= len(row):
                ax.set_visible(False)
                continue
            cwm, title = row[j]
            plot_cwm(cwm, ax)
            ax.set_title(title, fontsize=title_size)
        if row_labels:
            axes[i, 0].set_ylabel(row_labels[i], fontsize=7)
    return fig


_GLYPHS: Dict[str, object] = {}


def _glyph(base: str):
    """The outline of one letter, scaled to the unit square; built once per letter."""
    if base not in _GLYPHS:
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
        from matplotlib.transforms import Affine2D
        path = TextPath((0, 0), base, size=1, prop=FontProperties(family='DejaVu Sans', weight='bold'))
        bb = path.get_extents()
        _GLYPHS[base] = Affine2D().translate(-bb.x0, -bb.y0).scale(1 / bb.width, 1 / bb.height).transform_path(path)
    return _GLYPHS[base]


def draw_logo(ax, matrix: np.ndarray, x0: int = 0, colors: Optional[dict] = None, width: float = 0.9):
    """
    An (L, 4) matrix as a sequence logo on `ax`, position i centred at x0 + i: letters stretched to their value,
    positives stacked up from zero (largest on top), negatives stacked down and drawn upside down, as logomaker
    draws them. One collection for the whole logo, so a 1,000 bp track draws in well under a second.
    """
    from matplotlib.collections import PathCollection
    from matplotlib.transforms import Affine2D
    colors = colors or BASE_COLORS
    paths, faces = [], []
    for i, col in enumerate(np.asarray(matrix, float)):
        x = x0 + i - width / 2
        up = 0.0
        for v, b in sorted((v, b) for v, b in zip(col, 'ACGT') if v > 0):
            paths.append(Affine2D().scale(width, v).translate(x, up).transform_path(_glyph(b)))
            faces.append(colors[b])
            up += v
        down = 0.0
        for v, b in sorted(((v, b) for v, b in zip(col, 'ACGT') if v < 0), reverse=True):
            paths.append(Affine2D().scale(width, v).translate(x, down).transform_path(_glyph(b)))
            faces.append(colors[b])
            down += v
    coll = PathCollection(paths, facecolors=faces, edgecolors='none', transform=ax.transData, zorder=2)
    ax.add_collection(coll)
    return coll


def plot_tracks_logos(onehot: np.ndarray, tracks: Dict[str, np.ndarray], seqlets: Sequence[dict] = (),
                      window: Optional[tuple] = None, cut: Optional[float] = None, cut_row: Optional[str] = None,
                      names: Optional[Sequence[str]] = None, highlight=None,
                      row_colors: Optional[Dict[str, str]] = None, share_y: bool = True,
                      genomic: Optional[tuple] = None, title: str = '', bp_inch: float = 0.1,
                      row_height: float = 1.0, min_width: float = 7.0, ymax: Optional[float] = None):
    """
    One region as attribution logos: one row per track (the mean A and B contributions and B − A, say), each
    position drawn as the input base stretched to its contribution, on a shared x axis over `window` (lo, hi) in
    input coordinates (default the whole input). Rows share one y scale unless share_y is False.

    seqlets: dicts with start, end (input coordinates) and, when `highlight` is given, cluster; their spans are
    shaded on every row, the seqlets of cluster `highlight` in colour (an int, or a dict cluster -> colour for
    several), and `names` (one per seqlet) are written above the top row. cut: the seqlet threshold, drawn as dotted lines on `cut_row` (default the last row).
    genomic: (chrom, position of input 0) labels the x axis in genome coordinates. The figure is bp_inch wide per
    base (0.1 inch, 10 px at 100 dpi), so it is meant to be scrolled or saved, not fitted to a page. ymax fixes the
    y scale of every row, for figures of several regions on one scale. A window may
    reach beyond the input: the axis keeps it and the margin stays empty, so logos of several regions drawn with
    windows of one width, centred on a site each, line up on that site.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    L = len(onehot)
    wlo, whi = (int(window[0]), int(window[1])) if window else (0, L)
    lo, hi = max(0, wlo), min(L, whi)                    # the data drawn; the axis keeps the window asked for
    labels = list(tracks)
    cut_row = cut_row or labels[-1]
    width = max(min_width, (whi - wlo) * bp_inch)
    fig, axes = plt.subplots(len(labels), 1, figsize=(width, row_height * len(labels) + 0.7), sharex=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    mats = {k: onehot[lo:hi] * np.asarray(v, float)[lo:hi, None] for k, v in tracks.items()}
    vmax_all = max(float(np.abs(m.sum(1)).max()) for m in mats.values()) or 1.0
    shown = [(s, names[k] if names is not None else None) for k, s in enumerate(seqlets)
             if s['end'] > lo and s['start'] < hi]
    hl = {} if highlight is None else highlight if isinstance(highlight, dict) else {int(highlight): '#F2C14E'}

    def lit(s):
        return hl.get(int(s['cluster'])) if 'cluster' in s and int(s['cluster']) in hl else None
    for ax, label in zip(axes, labels):
        draw_logo(ax, mats[label], x0=lo)
        v = (ymax if ymax else vmax_all if share_y else (float(np.abs(mats[label].sum(1)).max()) or 1.0)) * 1.08
        ax.set_ylim(-v, v)
        ax.set_xlim(wlo - 0.5, whi - 0.5)
        ax.axhline(0, color='black', lw=0.5)
        ax.set_ylabel(label, rotation=0, ha='right', va='center', fontsize=8, fontweight='bold',
                      color=(row_colors or {}).get(label, 'black'))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        for s, _ in shown:
            c = lit(s)
            ax.axvspan(s['start'] - 0.5, s['end'] - 0.5, color=c or '#999999', alpha=0.45 if c else 0.18, lw=0, zorder=1)
        if cut is not None and label == cut_row:
            for y in (cut, -cut):
                ax.axhline(y, color='#555555', lw=0.6, ls=':')
    for k, (s, name) in enumerate(shown):
        if name:
            c = lit(s)
            axes[0].text((s['start'] + s['end'] - 1) / 2, 1.02 + 0.12 * (k % 2), name, transform=axes[0].get_xaxis_transform(),
                         ha='center', va='bottom', fontsize=6.5, color='black' if c else '#555555',
                         fontweight='bold' if c else 'normal', clip_on=False)
    ax = axes[-1]
    n_ticks = max(4, int(width / 1.2))
    if genomic:
        chrom, g0 = genomic
        ticks = MaxNLocator(nbins=n_ticks, steps=[1, 2, 5, 10], integer=True).tick_values(g0 + lo, g0 + hi - 1)
        ticks = ticks[(ticks >= g0 + lo) & (ticks <= g0 + hi - 1)]
        ax.set_xticks(ticks - g0)
        ax.set_xticklabels([f'{int(t):,}' for t in ticks])
        ax.set_xlabel(f'{chrom} (bp)')
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=n_ticks, integer=True))
        ax.set_xlabel('Input position (bp)')
    if title:
        axes[0].set_title(title, fontsize=9, pad=22 if any(n for _, n in shown) else 4, loc='left')
    return fig


def plot_threshold_sweep(sweep: pd.DataFrame, x: str = 'pct', current: Optional[float] = None,
                         xlabel: str = 'pct (fraction of the budget)'):
    """One panel per column of sweep other than x, each against x; a dotted line marks the current value."""
    import matplotlib.pyplot as plt
    cols = [c for c in sweep.columns if c != x]
    fig, axes = plt.subplots(1, len(cols), figsize=(7.0, 2.0), constrained_layout=True)
    for ax, col in zip(np.atleast_1d(axes), cols):
        ax.plot(sweep[x], sweep[col], marker='o', ms=3, lw=1, color='#333333')
        if current is not None:
            ax.axvline(current, color='#999999', lw=0.6, ls=':')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(col)
    return fig


def plot_seqlet_overview(meta: pd.DataFrame, sets: Sequence[str], set_labels: Optional[Dict[str, str]] = None,
                         set_colors: Optional[Dict[str, str]] = None, color_a: str = DEFAULT_A,
                         color_b: str = DEFAULT_B, label_a: str = 'A', label_b: str = 'B', set_col: str = 'set_name',
                         directions: Optional[Tuple[str, str]] = None):
    """
    Seqlets per region set split by direction (stronger in A, equal in both when any, stronger in B; `directions`
    names the two, as lowers / raises in a single-track run), then the length and strength (|mot_max|, of the seqlets
    with a differential) of the seqlets per set.
    """
    neg, pos = directions or (f'stronger in {label_a}', f'stronger in {label_b}')
    import matplotlib.pyplot as plt
    set_labels = set_labels or {}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), constrained_layout=True)
    split = meta.groupby([set_col, 'sign']).size().unstack(fill_value=0).reindex(index=list(sets), columns=[-1, 0, 1],
                                                                              fill_value=0)
    x = np.arange(len(sets))
    axes[0].bar(x, split[-1], color=color_a, label=neg)
    if split[0].any():
        axes[0].bar(x, split[0], bottom=split[-1], color=EQUAL_COLOR, label='equal in both')
    axes[0].bar(x, split[1], bottom=split[-1] + split[0], color=color_b, label=pos)
    axes[0].set_xticks(x, [set_labels.get(s, s) for s in sets])
    axes[0].set_ylabel('Seqlets')
    axes[0].legend(frameon=False)
    for s in sets:
        g = meta[meta[set_col] == s]
        kw = dict(histtype='step', color=(set_colors or {}).get(s), label=set_labels.get(s, s))
        axes[1].hist(g['end'] - g['start'], bins=np.arange(3.5, 31.5), **kw)
        axes[2].hist(np.log10(g['mot_max'].abs().dropna()), bins=30, **kw)
    axes[1].set_xlabel('Seqlet length (bp)')
    axes[1].set_ylabel('Seqlets')
    axes[1].legend(frameon=False)
    axes[2].set_xlabel('log10 |mot_max|')
    axes[2].set_ylabel('Seqlets')
    return fig


def plot_cluster_sizes(summary: pd.DataFrame, n: int = 30, color_a: str = DEFAULT_A, color_b: str = DEFAULT_B,
                       label_a: str = 'A', label_b: str = 'B', title: str = '', directions: Optional[Tuple[str, str]] = None):
    """The n largest clusters of cluster_summary as bars, split into seqlets stronger in A, equal in both (when any) and in B
    (`directions` names the two, as lowers / raises in a single-track run)."""
    neg, pos = directions or (f'stronger in {label_a}', f'stronger in {label_b}')
    import matplotlib.pyplot as plt
    top = summary.head(n)
    fig, ax = plt.subplots(figsize=(7.0, 2.0), constrained_layout=True)
    x = np.arange(len(top))
    neq = top['n_equal'] if 'n_equal' in top else pd.Series(0, index=top.index)
    ax.bar(x, top['n_neg'], color=color_a, label=neg)
    if neq.any():
        ax.bar(x, neq, bottom=top['n_neg'], color=EQUAL_COLOR, label='equal in both')
    ax.bar(x, top['n_pos'], bottom=top['n_neg'] + neq, color=color_b, label=pos)
    ax.set_xticks(x, [f'cl{c}' for c in top['cluster']], rotation=90, fontsize=6)
    ax.set_ylabel('Seqlets')
    if title:
        ax.set_title(title, fontsize=9)
    ax.legend(frameon=False)
    return fig


def plot_region_selection(cand: pd.DataFrame, label_a: str = 'A', label_b: str = 'B', color_a: str = DEFAULT_A,
                          color_b: str = DEFAULT_B, title: str = ''):
    """
    The attribute step's candidates: measured against predicted B - A difference (or, without measured values, the
    predicted log2 fold change), the kept regions coloured by the condition they favour, the rest grey.
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)
    kept = cand['selected'].astype(bool)
    if 'pred_b' in cand and 'pred_diff' not in cand:      # one condition: measured against predicted signal
        for m, c, lab in ((~kept, '#BBBBBB', f'not kept ({(~kept).sum():,})'), (kept, color_b, f'kept ({kept.sum():,})')):
            if 'meas_b' in cand:
                ax.scatter(cand.loc[m, 'meas_b'], cand.loc[m, 'pred_b'], s=4, color=c, linewidths=0, label=lab,
                           rasterized=True)
            else:
                ax.hist(cand.loc[m, 'pred_b'], bins=60, color=c, label=lab)
        ax.set_xlabel(f'Measured {label_b}' if 'meas_b' in cand else f'Predicted {label_b}')
        ax.set_ylabel(f'Predicted {label_b}' if 'meas_b' in cand else 'Regions')
        ax.legend(frameon=False, markerscale=2.5, handletextpad=0.2)
        if title:
            ax.set_title(title)
        return fig
    groups = [(~kept, '#BBBBBB', f'not kept ({(~kept).sum():,})'),
              (kept & (cand['class'] == f'{label_a}_high'), color_a, f'{label_a}-high ({(kept & (cand["class"] == f"{label_a}_high")).sum():,})'),
              (kept & (cand['class'] == f'{label_b}_high'), color_b, f'{label_b}-high ({(kept & (cand["class"] == f"{label_b}_high")).sum():,})')]
    if 'meas_diff' in cand:
        for m, c, lab in groups:
            ax.scatter(cand.loc[m, 'meas_diff'], cand.loc[m, 'pred_diff'], s=4, color=c, linewidths=0, label=lab,
                       rasterized=True)
        lim = np.nanmax(np.abs(cand[['meas_diff', 'pred_diff']].to_numpy()))
        ax.plot([-lim, lim], [-lim, lim], color='#555555', lw=0.5, ls=':')
        ax.set_xlabel(f'Measured {label_b} − {label_a}')
        ax.set_ylabel(f'Predicted {label_b} − {label_a}')
    else:
        bins = np.linspace(cand['log2fc'].min(), cand['log2fc'].max(), 60)
        for m, c, lab in groups:
            ax.hist(cand.loc[m, 'log2fc'], bins=bins, color=c, label=lab)
        ax.set_xlabel(f'Predicted log2 fold change, {label_b} / {label_a}')
        ax.set_ylabel('Regions')
    ax.legend(frameon=False, markerscale=2.5, handletextpad=0.2)
    if title:
        ax.set_title(title)
    return fig


# -- how the regions and the seqlets were chosen, and motif against motif --------------------------------------------
TARGET_COLOR = '#54708C'
STAGE_GREYS = ['#e5e5e5', '#c4c4c4', '#9e9e9e', '#808080', '#6e6e6e', '#585858']
INCLUDED_C = '#2166ac'
OUTCOME_COLORS = {'Seqlet called': '#2166ac', 'Above the cut, run too short': '#E07B39', 'No position above the cut': '#FBB98D'}
CATEGORY_COLORS = ['#D4601A', '#1B7837', '#2166ac', '#7570B3', '#E7298A', '#B8860B', '#17BECF', '#8C564B', '#F5C07A', '#7FC97F']


def plot_selection_funnel(counts: pd.DataFrame, stages: Sequence[str], sets: Sequence[str], contrasts: Sequence[str],
                          set_labels: Optional[Dict[str, str]] = None, width: float = 7.0):
    """
    Per contrast (columns) and region set (rows), the share of regions each filter removed and the share kept, with the
    number kept beside each bar. counts: contrast, set_name, stage, regions (selection.stage_counts). Sets and contrasts
    without regions are left out.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    set_labels = set_labels or {}
    contrasts = [c for c in contrasts if (counts['contrast'] == c).any()]
    sets = [s for s in sets if (counts['set_name'] == s).any()]
    filters = [s for s in stages if s != 'Included']
    colors = {s: STAGE_GREYS[min(k, len(STAGE_GREYS) - 1)] for k, s in enumerate(filters)}
    colors['Included'] = INCLUDED_C
    fig, axes = plt.subplots(1, len(contrasts), figsize=(width, 0.42 * len(sets) + 1.35), sharey=True, squeeze=False, constrained_layout=True)
    y = np.arange(len(sets))
    wide = counts.pivot_table(index=['contrast', 'set_name'], columns='stage', values='regions', aggfunc='sum', fill_value=0)
    total = wide.sum(axis=1)
    for ax, c in zip(axes[0], contrasts):
        left = np.zeros(len(sets))
        rows = [wide.loc[(c, s)] if (c, s) in wide.index else pd.Series(dtype=float) for s in sets]
        n = np.array([float(total.get((c, s), 0)) for s in sets])
        for st in stages:
            frac = np.array([float(r.get(st, 0)) for r in rows]) / np.maximum(n, 1)
            ax.barh(y, frac, left=left, height=0.7, color=colors[st], edgecolor='white', linewidth=0.5)
            left += frac
        for yi, r in zip(y, rows):
            ax.text(1.02, yi, f"{int(r.get('Included', 0)):,}", va='center', ha='left', fontsize=7)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(['0', '50%', '100%'])
        if len(contrasts) > 1:
            ax.set_title(c, pad=10)
        ax.spines['left'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='y', length=0)
    n_set = counts[counts['contrast'] == contrasts[0]].groupby('set_name')['regions'].sum()
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels([f'{set_labels.get(s, s)} (n={int(n_set.get(s, 0)):,})' for s in sets])
    axes[0, 0].invert_yaxis()
    axes[0, len(contrasts) // 2].set_xlabel('Fraction of regions (number kept beside each bar)', fontsize=9)
    fig.legend(handles=[Patch(color=colors[s], label=s) for s in stages], loc='outside lower center',
               ncol=min(len(stages), 5), frameon=False, fontsize=7)
    return fig


def _log_bins(values: np.ndarray, n: int = 70):
    v = values[np.isfinite(values) & (values > 0)]
    lo = max(np.percentile(v, 0.5), 1e-3 * v.max())
    return lo, np.logspace(np.log10(lo), np.log10(v.max()), n)


def plot_predicted_signal(table: pd.DataFrame, null: Optional[pd.DataFrame], sets: Sequence[str], contrasts: Sequence[str],
                          label_a: str = 'A', label_b: str = 'B', set_labels: Optional[Dict[str, str]] = None,
                          set_colors: Optional[Dict[str, str]] = None, width: float = 7.0):
    """
    Predicted signal per condition (rows) and contrast (columns): the kept regions of each set against shuffled sequences
    (with the shuffled cutoff, its median dashed and its range across models shaded) when the run has them
    (selection.null_table), else against every candidate.
    """
    import matplotlib.pyplot as plt
    set_labels, set_colors = set_labels or {}, set_colors or {}
    contrasts = [c for c in contrasts if (table['contrast'] == c).any()]
    conds = [('pred_a', label_a), ('pred_b', label_b)]
    colors = {s: set_colors.get(s, CATEGORY_COLORS[k % len(CATEGORY_COLORS)]) for k, s in enumerate(sets)}
    fig, axes = plt.subplots(2, len(contrasts), figsize=(width, 3.9), sharex='col', squeeze=False, constrained_layout=True)
    handles = {}
    for ci, c in enumerate(contrasts):
        t = table[table['contrast'] == c]
        kept = t[t['stage'] == 'Included'] if 'stage' in t else t
        for ri, (col, cond) in enumerate(conds):
            ax = axes[ri, ci]
            nv = None
            if null is not None:
                g = null[(null['contrast'] == c) & (null['condition'] == cond)]
                nv = g['value'].to_numpy(float) if len(g) else None
            ref = nv if nv is not None else t[col].to_numpy(float)
            parts = [kept.loc[kept['set_name'] == s, col].to_numpy(float) for s in sets]
            lo, bins = _log_bins(np.concatenate([ref, *parts]))
            ref = ref[np.isfinite(ref)]
            h = ax.hist(np.clip(ref, lo, None), bins=bins, weights=np.full(len(ref), 1 / max(len(ref), 1)), color='#bdbdbd')
            handles['Shuffled sequences' if nv is not None else 'All candidates'] = h[2][0]
            for k, (s, v) in enumerate(zip(sets, parts)):
                v = v[np.isfinite(v)]
                if not len(v):
                    continue
                h = ax.hist(np.clip(v, lo, None), bins=bins, weights=np.full(len(v), 1 / len(v)), histtype='step', color=colors[s], linewidth=1.0)
                handles[f'{set_labels.get(s, s)}, kept'] = h[2][0]
                ax.text(0.98, 0.95 - 0.1 * k, f'n = {len(v):,}', transform=ax.transAxes, ha='right', va='top', fontsize=7, color=colors[s])
            if nv is not None and 'cut' in g:
                cuts = g['cut'].dropna().unique()
                if len(cuts):
                    ax.axvspan(cuts.min(), cuts.max(), color='black', alpha=0.12, linewidth=0)
                    handles['Shuffled cutoff'] = ax.axvline(np.median(cuts), color='black', linewidth=0.8, linestyle='--')
            ax.set_xscale('log')
            if ri == 0 and len(contrasts) > 1:
                ax.set_title(c)
            if ri == 1:
                ax.set_xlabel('Predicted signal')
            if ci == 0:
                ax.set_ylabel(f'{cond}\nFraction')
    fig.legend(list(handles.values()), list(handles), loc='outside lower center', ncol=min(len(handles), 5), frameon=False, fontsize=7)
    return fig


def plot_measured_predicted(table: pd.DataFrame, sets: Sequence[str], stages: Sequence[str], label_a: str = 'A', label_b: str = 'B',
                            set_labels: Optional[Dict[str, str]] = None, width: float = 7.0):
    """One panel per set: measured against predicted B - A of one contrast's regions, coloured by the filter that removed them."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    set_labels = set_labels or {}
    sets = [s for s in sets if (table['set_name'] == s).any()]
    filters = [s for s in stages if s != 'Included']
    colors = {s: STAGE_GREYS[min(k + 1, len(STAGE_GREYS) - 1)] for k, s in enumerate(filters)}
    colors.update({'Opposite direction': '#d6604d', 'Included': INCLUDED_C})
    ncol = min(len(sets), 4)
    nrow = int(np.ceil(len(sets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(width, 1.85 * nrow + 0.75), sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    v = table[['meas_diff', 'pred_diff']].to_numpy(float)
    lim = float(np.nanpercentile(np.abs(v), 99.5))
    for ax, s in zip(axes.ravel(), sets):
        g = table[table['set_name'] == s]
        for st in [*filters, 'Included']:
            k = g['stage'] == st
            ax.scatter(g.loc[k, 'meas_diff'], g.loc[k, 'pred_diff'], s=2, color=colors[st], linewidths=0, alpha=0.5, rasterized=True)
        ax.axhline(0, color='black', linewidth=0.4)
        ax.axvline(0, color='black', linewidth=0.4)
        ax.plot([-lim, lim], [-lim, lim], color='#555555', linewidth=0.5, linestyle=':')
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.set_title(f'{set_labels.get(s, s)} (n={len(g):,})', fontsize=8)
    for ax in axes.ravel()[len(sets):]:
        ax.set_visible(False)
    fig.supxlabel(f'Measured {label_b} − {label_a}', fontsize=9)
    fig.supylabel(f'Predicted {label_b} − {label_a}', fontsize=9)
    fig.legend(handles=[Line2D([], [], marker='o', linestyle='', markersize=4, color=colors[s], label=s) for s in [*filters, 'Included']],
               loc='outside upper center', ncol=min(len(filters) + 1, 5), frameon=False, fontsize=7)
    return fig


def plot_seqlet_threshold(thresholds: pd.DataFrame, sets: Sequence[str], pct: float, min_size: int,
                          set_labels: Optional[Dict[str, str]] = None, width: float = 7.0):
    """
    One panel per set: each region's seqlet cut against its strongest contribution (thresholds.csv, column `outcome`). Above
    the diagonal a position passes the cut; a seqlet also needs a run of min_size positions.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    set_labels = set_labels or {}
    sets = [s for s in sets if (thresholds['set_name'] == s).any()]
    ncol = min(len(sets), 4)
    nrow = int(np.ceil(len(sets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(width, min(width / ncol, 2.4) * nrow + 0.8), sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    pos = thresholds[(thresholds['cut'] > 0) & (thresholds['max_abs_contribution'] > 0)]
    lo = min(pos['cut'].quantile(0.001), pos['max_abs_contribution'].quantile(0.001)) * 0.8
    hi = max(pos['cut'].max(), pos['max_abs_contribution'].max()) * 1.2
    names = {'Above the cut, run too short': f'Above the cut, run under {min_size} bp'}
    for ax, s in zip(axes.ravel(), sets):
        g = pos[pos['set_name'] == s]
        for o in reversed(list(OUTCOME_COLORS)):
            k = g['outcome'] == o
            ax.scatter(g.loc[k, 'cut'], g.loc[k, 'max_abs_contribution'], s=3, color=OUTCOME_COLORS[o], linewidths=0, alpha=0.7, rasterized=True)
        ax.plot([lo, hi], [lo, hi], color='black', linewidth=0.5, linestyle='--')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        n = (g['outcome'] == 'Seqlet called').sum()
        ax.set_title(f'{set_labels.get(s, s)}\n{n:,} of {len(g):,} with a seqlet', fontsize=7)
    for ax in axes.ravel()[len(sets):]:
        ax.set_visible(False)
    fig.supxlabel(f'Seqlet cut ({pct:g} × |budget|)', fontsize=9)
    fig.supylabel('Strongest |contribution| in the region', fontsize=9)
    fig.legend(handles=[Line2D([], [], marker='o', linestyle='', markersize=4, color=c, label=names.get(o, o)) for o, c in OUTCOME_COLORS.items()],
               loc='outside upper center', ncol=3, frameon=False, fontsize=7)
    return fig


def effect_scale(values) -> dict:
    """Colour scale of a numeric column: centred on zero when it takes both signs, sequential otherwise; 2nd to 98th percentile."""
    v = pd.to_numeric(pd.Series(values), errors='coerce').dropna().to_numpy(float)
    if len(v) and v.min() < 0 < v.max():
        lim = float(np.quantile(np.abs(v), 0.98)) or 1.0
        return {'vmin': -lim, 'vmax': lim, 'cmap': 'RdBu_r', 'diverging': True}
    lo, hi = (np.quantile(v, [0.02, 0.98]) if len(v) else (0.0, 1.0))
    return {'vmin': float(lo), 'vmax': float(hi if hi > lo else lo + 1), 'cmap': 'viridis', 'diverging': False}


def category_colors(values, fixed: Optional[Dict[str, str]] = None, max_levels: int = 9) -> Dict[str, str]:
    """value -> colour, most frequent first; beyond max_levels, and without a colour given, values turn grey."""
    fixed = fixed or {}
    levels = list(pd.Series(values).value_counts().index)
    free = iter(c for c in CATEGORY_COLORS if c not in fixed.values())
    out = {}
    for k, v in enumerate(levels):
        out[v] = fixed.get(v) or (next(free, '#AAAAAA') if k < max_levels else '#BBBBBB')
    return out


def plot_effect_scatter(table: pd.DataFrame, panels: Sequence[str], rows: Sequence[tuple], x_label: str, y_label: str,
                        set_labels: Optional[Dict[str, str]] = None, line: str = 'sum', width: float = 7.0):
    """
    One motif's effect against another's per region (effects.pair_effects): one panel per region set (columns), one row
    per way of colouring the same points. rows: (column, label, colours of its categories). Numeric columns get a shared
    colour bar (effect_scale), the most extreme points drawn last. Axes are symmetric and shared; the red line marks where
    the two effects cancel (line='sum': x + y = 0), or where they are equal ('equal', for one condition's effects).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    set_labels = set_labels or {}
    panel_w = min(width / max(len(panels), 1), 3.5)
    legends = any(not pd.api.types.is_numeric_dtype(table[c]) for c, _, _ in rows)
    fig, axes = plt.subplots(len(rows), len(panels), figsize=(panel_w * len(panels) + (2.0 if legends else 0), (panel_w + 0.6) * len(rows)), sharex=True,
                             sharey=True, squeeze=False, constrained_layout=True)
    xy = table[['x', 'y']].to_numpy(float)
    lim = float(np.abs(np.nanpercentile(xy, [1, 99], axis=0)).max()) * 1.1 or 1.0
    ends = ([-lim, lim], [lim, -lim]) if line == 'sum' else ([-lim, lim], [-lim, lim])
    for ri, (col, label, fixed) in enumerate(rows):
        numeric = pd.api.types.is_numeric_dtype(table[col])
        scale = effect_scale(table[col]) if numeric else None
        colors = category_colors(table[col].dropna(), fixed) if not numeric else None
        sc = None
        for ci, s in enumerate(panels):
            ax = axes[ri, ci]
            g = table[table['set_name'] == s]
            ax.axhline(0, color='#999999', linewidth=0.4, linestyle='--')
            ax.axvline(0, color='#999999', linewidth=0.4, linestyle='--')
            ax.plot(*ends, color='#B2182B', linewidth=0.8)
            if numeric:
                g = g.dropna(subset=[col]).sort_values(col, key=np.abs if scale['diverging'] else None)
                sc = ax.scatter(g['x'], g['y'], c=g[col], cmap=scale['cmap'], vmin=scale['vmin'], vmax=scale['vmax'], s=10, alpha=0.8,
                                edgecolors='none', rasterized=True)
            else:
                for v in reversed(list(colors)):
                    k = g[col] == v
                    ax.scatter(g.loc[k, 'x'], g.loc[k, 'y'], color=colors[v], s=10, alpha=0.6, edgecolors='none', rasterized=True)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_box_aspect(1)
            if ri == 0:
                ax.set_title(f'{set_labels.get(s, s)} (n = {len(table[table["set_name"] == s]):,})', fontsize=8)
            if ri == len(rows) - 1:
                ax.set_xlabel(x_label, fontsize=8)
            if ci == 0:
                ax.set_ylabel(y_label, fontsize=8)
            ax.tick_params(labelsize=7)
        if numeric:
            cb = fig.colorbar(sc, ax=axes[ri, :], location='bottom', shrink=0.45, aspect=28)
            cb.set_label(label, fontsize=7)
            cb.ax.tick_params(labelsize=6.5)
        else:
            names = list(colors)[:10]
            handles = [Line2D([], [], marker='s', linestyle='', markersize=5, color=colors[v], label=v) for v in names]
            axes[ri, -1].legend(handles=handles, loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=7, title=label,
                                title_fontsize=7)
    return fig


def plot_motif_targets(table: pd.DataFrame, values: Dict[tuple, np.ndarray], motifs: Sequence[str], sets: Sequence[str], all_label: str,
                       logos: Optional[Dict[str, np.ndarray]] = None, set_labels: Optional[Dict[str, str]] = None,
                       label: str = 'log2FC of the assigned genes', width: float = 7.0):
    """
    One row per motif, one panel per set: the fold change of the genes assigned to the regions carrying the motif (boxes
    without outliers, n genes beside them). Beside the number, * when BH q < 0.05 against zero and † when BH q < 0.05 against the
    set's other genes, the row then in bold. The first row is every region of the set, and its median runs down the panel.
    """
    import matplotlib.pyplot as plt
    set_labels = set_labels or {}
    rows = [all_label, *motifs]
    t = table.set_index(['motif', 'set_name'])
    label_w = _text_width(rows, 7) + 0.1
    fig = plt.figure(figsize=(max(width, label_w + 0.8 + 2.2 * len(sets)), 0.27 * len(rows) + 0.95), constrained_layout=True)
    gs = fig.add_gridspec(1, len(sets) + 1, width_ratios=[0.8] + [2.2] * len(sets))
    lax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(rows))[::-1]
    panels, drawn = [], []
    for si, s in enumerate(sets):
        ax = fig.add_subplot(gs[0, si + 1], sharey=lax)
        panels.append(ax)
        data = [values.get((m, s), np.array([])) for m in rows]
        keep = [k for k, v in enumerate(data) if len(v)]
        if keep:
            bp = ax.boxplot([data[k] for k in keep], positions=y[keep], orientation='horizontal', widths=0.55, showfliers=False, patch_artist=True, manage_ticks=False,
                            medianprops=dict(color='black', linewidth=0.6), whiskerprops=dict(linewidth=0.5), capprops=dict(linewidth=0.5), boxprops=dict(linewidth=0.5))
            drawn.append(bp)
            for k, box in zip(keep, bp['boxes']):
                box.set_facecolor('#BBBBBB' if rows[k] == all_label else TARGET_COLOR)
                box.set_alpha(0.85)
        ref = t['median'].get((all_label, s), np.nan)
        ax.axvline(0, color='black', lw=0.4)
        if np.isfinite(ref):
            ax.axvline(ref, color='#999999', lw=0.6, ls='--')
        for yi, m in zip(y, rows):
            if (m, s) not in t.index:
                continue
            r = t.loc[(m, s)]
            star = '*' if np.isfinite(r['q']) and r['q'] < 0.05 else ''
            dagger = '†' if np.isfinite(r['q_rest']) and r['q_rest'] < 0.05 else ''
            ax.text(1.0, yi, f"{int(r['genes']):,}{star}{dagger}", transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=6,
                    color=TARGET_COLOR if dagger else '#555555', fontweight='bold' if dagger else 'normal')
        ax.set_title(set_labels.get(s, s), fontsize=8)
        ax.tick_params(labelleft=False, left=False, labelsize=7)
        ax.spines[['left']].set_visible(False)
        ax.set_xlabel(label, fontsize=7)
    lim = _box_limit(drawn)                # every box whole, on one scale across the sets
    for ax in panels:
        ax.set_xlim(-lim, lim)
    lax.set_yticks(y)
    lax.set_yticklabels(rows, fontsize=7)
    lax.set_ylim(-0.7, len(rows) - 0.3)
    lax.set_xticks([])
    lax.spines[:].set_visible(False)
    lax.tick_params(length=0)
    for yi, m in zip(y, rows):
        if logos and m in logos:
            inset = lax.inset_axes([0.0, yi - 0.4, 1.0, 0.8], transform=lax.get_yaxis_transform())
            plot_cwm(logos[m], inset)
            inset.set_frame_on(False)
    return fig
