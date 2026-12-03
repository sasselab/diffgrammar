"""
Figures of the marginalization store: lines, heatmaps and offset matrices of the five quantities every
reader returns, for a set of rows (partners, constructs, pairs) against one anchor.

    pair          both motifs inserted
    first         the anchor alone, at the position it has in the pair
    second        the partner alone, at the position it has in the pair
    additive      first + second - baseline, the expectation if the motifs act independently
    cooperativity pair - additive; 0 is additive, above 0 super-additive

Arrays are (grid..., n_background, column): the store readers' track axis reduced to condition columns
(`readout.by_condition`: A and B of each contrast, or B - A), so a figure reads the same in every project.
`columns` is the list of (contrast, label) by_condition returns; panels of one contrast share a y scale.
"""
from __future__ import annotations

import re
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PAIR_C, FIRST_C, SECOND_C, COOP_C = '#222222', '#8c564b', '#6a3d9a', '#2166ac'
PART_COLORS = ['#555555', '#1F6FB2', '#6A3D9A', '#9E1B32', '#2D6A4F', '#D35400']
QUANT = [('pair', 'Both motifs'), ('first', 'Anchor alone'), ('second', 'Partner alone'),
         ('additive', 'Additive expectation'), ('cooperativity', 'Cooperativity')]
ABS_LINES = [('pair', 'Both motifs', PAIR_C, '-', 0.6), ('additive', 'Additive expectation', PAIR_C, '--', 0.55),
             ('first', 'Anchor alone', FIRST_C, '-', 0.5), ('second', 'Partner alone', None, '-', 0.5),
             ('baseline', 'Baseline', '#9a9a9a', ':', 0.5)]


def _mean_sem(v):
    """Mean and SEM over backgrounds (the last axis) of a (..., n_bg) array; NaN where a grid point never fits."""
    n = np.isfinite(v).sum(-1).clip(1)
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(v, axis=-1), np.nanstd(v, axis=-1) / np.sqrt(n)


def _blocks(columns) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for i, (block, _) in enumerate(columns):
        out.setdefault(block, []).append(i)
    return out


def _is_diff(label: str) -> bool:
    return ' − ' in label


def shared_ylims(terms: Sequence[dict], keys: Sequence[str], columns, sem: bool = False, pad: float = 0.04):
    """
    y limits per contrast over every terms dict: the mean over backgrounds of each quantity in `keys` in
    every column of that contrast, widened by the SEM when sem=True. Pass them to the row figures so
    several figures share one scale.
    """
    out = {}
    for block, idx in _blocks(columns).items():
        ext = []
        for tm in terms:
            for k in keys:
                for i in idx:
                    m, s = _mean_sem(np.asarray(tm[k])[..., i])
                    s = s if sem else 0
                    ext += [np.nanmin(m - s), np.nanmax(m + s)]
        lo, hi = min(ext), max(ext)
        out[block] = (lo - pad * (hi - lo), hi + pad * (hi - lo))
    return out


# -- drawings of what was inserted ---------------------------------------------------------------
def plot_sequence_logo(ax, seq: str, max_len: Optional[int] = None) -> None:
    """An inserted sequence as a logo, degenerate positions marked, padded to max_len so rows share a scale."""
    from ..plotting import plot_cwm
    from ..sequence import one_hot
    plot_cwm(one_hot(seq), ax)
    for j, b in enumerate(seq):
        if b not in 'ACGT':
            ax.text(j, 0.02, b, ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#9a9a9a')
    pad = ((max_len or len(seq)) - len(seq)) / 2
    ax.set_xlim(-0.5 - pad, len(seq) - 0.5 + pad)


def plot_construct(ax, parts: Sequence[Tuple[str, str]], gap_w: float = 14.0, span: Optional[tuple] = None,
                   colors: Optional[Dict[str, str]] = None, fixed: Sequence[str] = (), box_h: float = 0.42,
                   fs: float = 4.5, gap_labels: Optional[Sequence[str]] = None) -> float:
    """
    The inserted motifs on a DNA line, left to right: each a box per run of defined bases with its name
    above, N runs as labelled spacers, and a double arrow for each gap that the experiment varies, labelled
    d by default or by `gap_labels` (X and Y when the two gaps of a 2D scan move independently). A part named
    in `fixed` (a triplet's center) gets a dotted line through it. Returns the drawn length, so several rows
    can share one `span`.
    """
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Rectangle
    ax.set_axis_off()
    x = 0.0
    for k, (name, seq) in enumerate(parts):
        col = (colors or {}).get(name, PART_COLORS[k % len(PART_COLORS)])
        for m in re.finditer('[^N]+', seq):
            ax.add_patch(Rectangle((x + m.start(), -box_h / 2), m.end() - m.start(), box_h,
                                   facecolor=to_rgba(col, 0.25), edgecolor=col, linewidth=0.5, zorder=2))
        for m in re.finditer('N+', seq):
            ax.text(x + (m.start() + m.end()) / 2, -box_h / 2 - 0.16, f'{m.end() - m.start()} bp', ha='center',
                    va='top', fontsize=fs * 0.9, color='#8a8a8a')
        ax.text(x + len(seq) / 2, box_h / 2 + 0.2, name, ha='center', va='bottom', fontsize=fs, color=col)
        if name in fixed:
            ax.plot([x + len(seq) / 2] * 2, [-box_h * 1.6, box_h * 1.6], color='#aaaaaa', linewidth=0.5,
                    linestyle=(0, (1.5, 1.5)), zorder=1)
        x += len(seq)
        if k < len(parts) - 1:
            ax.annotate('', (x, -1.0), (x + gap_w, -1.0), annotation_clip=False,
                        arrowprops=dict(arrowstyle='<->', color='#333333', linewidth=0.6, shrinkA=0, shrinkB=0,
                                        mutation_scale=4))
            ax.text(x + gap_w / 2, -1.18, (gap_labels or ['d'] * len(parts))[k], ha='center', va='top', fontsize=fs,
                    color='#333333')
            x += gap_w
    pad = max(1.0, 0.06 * x)
    x0, x1 = span if span is not None else (-pad, x + pad)
    ax.plot([x0, x1], [0, 0], color='#444444', linewidth=0.7, zorder=1)
    ax.set_xlim(x0, x1)
    ax.set_ylim(-2.0, 1.5)
    return x


def _draw(ax, drawing, max_len, span, colors, fixed, independent=False):
    if drawing is None:
        return
    if isinstance(drawing, str):
        plot_sequence_logo(ax.inset_axes([0, 0.15, 1, 0.70]), drawing, max_len)
    else:
        labels = (['X + Y'] if len(drawing) == 2 else ['X', 'Y']) if independent else None
        plot_construct(ax.inset_axes([0, 0.14, 1, 0.70]), drawing, span=span, colors=colors, fixed=fixed,
                       gap_labels=labels)


def _construct_len(drawing, gap_w=14.0):
    return sum(len(s) for _, s in drawing) + gap_w * (len(drawing) - 1)


def _part_colors(builds, given=None):
    """One colour per motif name across every drawn construct, so a motif keeps its colour from row to row."""
    names = dict.fromkeys(n for b in builds for n, _ in b)
    return {**{n: PART_COLORS[k % len(PART_COLORS)] for k, n in enumerate(names)}, **(given or {})}


# -- one figure per anchor: rows of partners or constructs ---------------------------------------
def plot_terms_lines(rows, x, columns, title: str = '', first_label: str = 'Anchor alone',
                     second_label: str = 'Partner alone', pair_label: str = 'Both motifs',
                     xlabel: str = 'Spacing (bp)', ylims=None, colors: Optional[Dict[str, str]] = None,
                     row_height: float = 0.85, width: float = 7.2):
    """
    One row per (label, terms). For each column in `columns` ([(label, column index)]): the predicted signal
    (both motifs, each alone, additive expectation), then the cooperativity with its SEM over backgrounds,
    so panels on one scale sit side by side. `ylims` is ((low, high) predicted, (low, high) cooperativity),
    shared by every panel of its kind; by default the limits of this figure. `colors` maps a row label to the
    colour of its cooperativity line.
    """
    import matplotlib.pyplot as plt
    n, nt = len(rows), len(columns)
    height = row_height * n + 0.9
    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(n, 2 * nt + 1, width_ratios=[1] * nt + [0.28] + [1] * nt, top=1 - 0.45 / height,
                          bottom=0.6 / height, left=0.12, right=0.99, hspace=0.25, wspace=0.12)
    cols = list(range(nt)) + list(range(nt + 1, 2 * nt + 1))
    axes = np.empty((n, 2 * nt), dtype=object)
    for ri in range(n):
        for ci, gc in enumerate(cols):
            axes[ri, ci] = fig.add_subplot(gs[ri, gc], sharex=axes[0, 0] if (ri, ci) != (0, 0) else None)
    if ylims is None:
        pred, coop = [], []
        for _, tm in rows:
            for _, ti in columns:
                pred += [_mean_sem(tm[k][..., ti])[0] for k in ('pair', 'first', 'second', 'additive')]
                m, s = _mean_sem(tm['cooperativity'][..., ti])
                coop += [m - s, m + s]
        ylims = []
        for vals in (pred, coop):
            lo, hi = np.nanmin([np.nanmin(v) for v in vals]), np.nanmax([np.nanmax(v) for v in vals])
            ylims.append((lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo)))
    for ri, (label, tm) in enumerate(rows):
        for ci, (tlab, ti) in enumerate(columns):
            ax = axes[ri, ci]
            ax.plot(x, _mean_sem(tm['pair'][..., ti])[0], color=PAIR_C, linewidth=0.6, label=pair_label)
            ax.plot(x, _mean_sem(tm['additive'][..., ti])[0], color=PAIR_C, linewidth=0.55, linestyle='--',
                    label='Additive expectation')
            ax.plot(x, _mean_sem(tm['first'][..., ti])[0], color=FIRST_C, linewidth=0.5, label=first_label)
            ax.plot(x, _mean_sem(tm['second'][..., ti])[0], color=SECOND_C, linewidth=0.5, label=second_label)
            ax.set_ylim(*ylims[0])
            ax = axes[ri, nt + ci]
            col = (colors or {}).get(label, COOP_C)
            m, s = _mean_sem(tm['cooperativity'][..., ti])
            ax.fill_between(x, m - s, m + s, color=col, alpha=0.25, linewidth=0)
            ax.plot(x, m, color=col, linewidth=0.6)
            ax.axhline(0, color='black', linewidth=0.4, linestyle=':')
            ax.set_ylim(*ylims[1])
            if ri == 0:
                axes[0, ci].set_title(f'{tlab}: predicted', fontsize=6.5)
                axes[0, nt + ci].set_title(f'{tlab}: cooperativity', fontsize=6.5)
        axes[ri, 0].set_ylabel(label, fontsize=5.5, rotation=0, ha='right', va='center')
    for ri in range(n):
        for ci in range(2 * nt):
            if ci % nt:
                axes[ri, ci].tick_params(labelleft=False)
    for ax in axes.ravel():
        ax.tick_params(labelsize=5, length=1.5, pad=1)
    for ri in range(n - 1):
        for ax in axes[ri]:
            ax.tick_params(labelbottom=False)
    for ci in range(axes.shape[1]):
        axes[-1, ci].set_xlabel(xlabel, fontsize=6)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=5.5, bbox_to_anchor=(0.5, 0.0))
    if title:
        fig.suptitle(title, fontsize=7.5, y=1 - 0.12 / height)
    return fig


def plot_terms_heatmap(rows, x, column: int, title: str = '', labels_q: Optional[dict] = None,
                       xlabel: str = 'Spacing (bp)', row_height: float = 0.17, width: float = 7.2):
    """
    The five quantities as heatmaps, rows down and spacing across, for one column. The four absolute
    quantities share one colour scale and the cooperativity has its own, centred on 0.
    """
    import matplotlib.pyplot as plt
    labels = [r[0] for r in rows]
    qnames = dict(QUANT, **(labels_q or {}))
    grids = {k: np.array([_mean_sem(tm[k][..., column])[0] for _, tm in rows]) for k, _ in QUANT}
    absolute = np.concatenate([grids[k][np.isfinite(grids[k])] for k in ('pair', 'first', 'second', 'additive')])
    lo, hi = np.percentile(absolute, [1, 99])
    cmax = np.nanpercentile(np.abs(grids['cooperativity']), 99)
    fig, axes = plt.subplots(1, len(QUANT), figsize=(width, row_height * len(rows) + 1.3), sharey=True,
                             constrained_layout=True)
    ext = [x[0], x[-1], len(rows), 0]
    ims = {}
    for ax, (k, lab) in zip(axes, QUANT):
        coop = k == 'cooperativity'
        ims[k] = ax.imshow(grids[k], aspect='auto', extent=ext, interpolation='nearest',
                           cmap='RdBu_r' if coop else 'viridis', vmin=-cmax if coop else lo, vmax=cmax if coop else hi)
        ax.set_title(qnames[k], fontsize=6)
        ax.set_xlabel(xlabel, fontsize=5.5)
        ax.tick_params(labelsize=5, length=1.5, pad=1)
    axes[0].set_yticks(np.arange(len(rows)) + 0.5)
    axes[0].set_yticklabels(labels, fontsize=5)
    cb = fig.colorbar(ims['pair'], ax=list(axes[:4]), location='bottom', shrink=0.5, pad=0.03, aspect=30)
    cb.ax.tick_params(labelsize=4.5)
    cb.set_label('Predicted signal', fontsize=5)
    cb2 = fig.colorbar(ims['cooperativity'], ax=axes[4], location='bottom', pad=0.03, aspect=12)
    cb2.ax.tick_params(labelsize=4.5)
    cb2.set_label('Cooperativity', fontsize=5)
    if title:
        fig.suptitle(title, fontsize=7.5)
    return fig


def plot_terms_matrix(rows, offsets, column: int, title: str = '', labels_q: Optional[dict] = None,
                      xlabel: str = 'Partner offset (bp)', ylabel: str = 'Anchor offset (bp)', width: float = 7.2,
                      cell: float = 1.15):
    """
    2D offset scans: one row per (label, terms), the five quantities across, each a heatmap of the anchor
    offset (y) against the partner offset (x), mean over backgrounds, unsmoothed, for one column. The four
    absolute quantities share one colour scale and the cooperativity has its own, centred on 0.
    """
    import matplotlib.pyplot as plt
    qnames = dict(QUANT, **(labels_q or {}))
    grids = {k: [_mean_sem(tm[k][..., column])[0] for _, tm in rows] for k, _ in QUANT}
    absolute = np.concatenate([g.ravel() for k in ('pair', 'first', 'second', 'additive') for g in grids[k]])
    lo, hi = np.nanpercentile(absolute, [1, 99])
    cmax = np.nanpercentile(np.abs(np.concatenate([g.ravel() for g in grids['cooperativity']])), 99)
    fig, axes = plt.subplots(len(rows), len(QUANT), figsize=(width, cell * len(rows) + 1.2), squeeze=False,
                             constrained_layout=True)
    step = offsets[1] - offsets[0]
    ext = [offsets[0] - step / 2, offsets[-1] + step / 2, offsets[0] - step / 2, offsets[-1] + step / 2]
    ticks = [int(offsets[0]), int(offsets[len(offsets) // 2]), int(offsets[-1])]
    ims = {}
    for ri, (label, _) in enumerate(rows):
        for ci, (k, _) in enumerate(QUANT):
            ax = axes[ri, ci]
            coop = k == 'cooperativity'
            ims[k] = ax.imshow(grids[k][ri], origin='lower', extent=ext, interpolation='nearest',
                               cmap='RdBu_r' if coop else 'viridis', vmin=-cmax if coop else lo,
                               vmax=cmax if coop else hi)
            ax.set_xticks(ticks if ri == len(rows) - 1 else [])
            ax.set_yticks(ticks if ci == 0 else [])
            ax.tick_params(labelsize=5, length=1.5, pad=1)
            if ri == 0:
                ax.set_title(qnames[k], fontsize=6)
        axes[ri, 0].set_ylabel(label, fontsize=5.5)
    for ci in range(len(QUANT)):
        axes[-1, ci].set_xlabel(xlabel, fontsize=5.5)
    fig.supylabel(ylabel, fontsize=6)
    cb = fig.colorbar(ims['pair'], ax=list(axes[-1, :4]), location='bottom', shrink=0.5, aspect=30)
    cb.ax.tick_params(labelsize=4.5)
    cb.set_label('Predicted signal', fontsize=5)
    cb2 = fig.colorbar(ims['cooperativity'], ax=axes[-1, 4], location='bottom', aspect=12)
    cb2.ax.tick_params(labelsize=4.5)
    cb2.set_label('Cooperativity', fontsize=5)
    if title:
        fig.suptitle(title, fontsize=7.5)
    return fig


# -- rows with a drawing, condition columns grouped by contrast -----------------------------------
def _auto_width(columns, per: float = 0.95) -> float:
    """Figure width for the row figures: room for the label and drawing, then `per` inch per column."""
    return 3.6 + per * len(columns) + 0.2 * len(_blocks(columns))


def _row_frame(n_rows, columns, width, row_h, head_h, title, header, extra_rows=0, draw=True, per=0.95, draw_w=2.9,
               label_w=0.92, block_gap=0.3):
    """
    The shared skeleton of the row figures: a label column, a drawing column, then each contrast's columns
    behind a narrow gap that leaves room for their y labels. Returns the figure, the grid, its height and
    the grid column of each data column.
    """
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    blocks = _blocks(columns)
    width = width or _auto_width(columns, per)
    ratios, pcols = [label_w, draw_w if draw else 0.05, 0.05], []
    for idx in blocks.values():
        ratios.append(block_gap)
        pcols += list(range(len(ratios), len(ratios) + len(idx)))
        ratios += [1] * len(idx)
    head_ratio = 0.9
    if header is None:                       # the top row only carries the block titles
        head_h, head_ratio = head_h - 0.45, 0.45
    height = n_rows * row_h + head_h
    fig = plt.figure(figsize=(width, height))
    gs = gridspec.GridSpec(n_rows + 1 + 2 * extra_rows, len(ratios), width_ratios=ratios,
                           height_ratios=[head_ratio] + [1] * n_rows + [0.32, 0.10] * extra_rows,
                           hspace=0.24 if not extra_rows else 0.12, wspace=0.09, left=0.015, right=0.99,
                           top=1 - 0.5 / height, bottom=0.62 / height)
    ax_h = fig.add_subplot(gs[0, 1] if draw else gs[0, 0:2])
    ax_h.set_axis_off()
    if header is not None:
        seq, note = header
        plot_sequence_logo(ax_h.inset_axes([0.33, 0.45, 0.34, 0.55]), seq)
        ax_h.text(0.5, 0.33, note, transform=ax_h.transAxes, ha='center', va='top', fontsize=6)
    if len(blocks) > 1 or next(iter(blocks)):
        k = 0
        for block, idx in blocks.items():
            ax_b = fig.add_subplot(gs[0, pcols[k]:pcols[k + len(idx) - 1] + 1])
            ax_b.set_axis_off()
            ax_b.text(0.5, 0.12, block, transform=ax_b.transAxes, ha='center', va='bottom', fontsize=8)
            k += len(idx)
    if title:
        fig.suptitle(title, fontsize=7.5, y=0.998)
    return fig, gs, height, pcols, width


def plot_row_lines(rows, columns, quantity: str = 'cooperativity', title: str = '', header: Optional[tuple] = None,
                   ylims: Optional[dict] = None, colors: Optional[Dict[str, str]] = None,
                   part_colors: Optional[Dict[str, str]] = None, fixed: Sequence[str] = (),
                   xlabel: str = 'Motif spacing (bp)', width: Optional[float] = None, row_h: float = 0.86,
                   draw_w: float = 2.9, label_w: float = 0.92, block_gap: float = 0.3):
    """
    One row per (label, drawing, x, terms): the label, a drawing of what was inserted (a sequence string draws
    its logo, a list of (name, sequence) parts draws the construct, None draws nothing), then one panel per
    column. quantity='cooperativity' draws the cooperativity and its SEM over backgrounds in the row colour;
    quantity='absolute' draws both motifs, the additive expectation, each motif alone and the baseline.
    Panels of one contrast share `ylims[contrast]` (see shared_ylims). `header` = (anchor sequence, note)
    draws the anchor's logo above the drawings. `draw_w`, `label_w` and `block_gap` are the widths of the
    drawing column, the row-label column and the gap in front of each contrast, relative to 1 per data
    column: lower them to spend the figure on the panels instead. The gap holds the y tick labels.
    """
    from matplotlib.lines import Line2D
    if quantity not in ('absolute', 'cooperativity'):
        raise ValueError(f"quantity must be 'absolute' or 'cooperativity', got {quantity!r}")
    draw = any(r[1] is not None for r in rows)
    fig, gs, height, pcols, width = _row_frame(len(rows), columns, width, row_h, 1.2, title, header, draw=draw,
                                               draw_w=draw_w, label_w=label_w, block_gap=block_gap)
    logos = [r[1] for r in rows if isinstance(r[1], str)]
    max_len = max((len(s) for s in logos), default=None)
    builds = [r[1] for r in rows if isinstance(r[1], list)]
    span = (-1.5, max(_construct_len(b) for b in builds) + 1.5) if builds else None
    part_colors = _part_colors(builds, part_colors)
    first_col = {b: idx[0] for b, idx in _blocks(columns).items()}
    ax_ref, x_ref = {}, None
    for ri, (label, drawing, x, tm) in enumerate(rows):
        ax_t = fig.add_subplot(gs[ri + 1, 0])
        ax_t.set_axis_off()
        ax_t.text(1.0, 0.5, label, transform=ax_t.transAxes, ha='right', va='center', fontsize=5.4, linespacing=1.3)
        ax_c = fig.add_subplot(gs[ri + 1, 1])
        ax_c.set_axis_off()
        _draw(ax_c, drawing, max_len, span, part_colors, fixed)
        row_c = (colors or {}).get(label, SECOND_C if quantity == 'absolute' else COOP_C)
        for ci, (block, clab) in enumerate(columns):
            ax = fig.add_subplot(gs[ri + 1, pcols[ci]], sharex=x_ref, sharey=ax_ref.get(block))
            x_ref = x_ref or ax
            ax_ref.setdefault(block, ax)
            if quantity == 'absolute':
                for key, lab, col, ls, lw in ABS_LINES:
                    ax.plot(x, _mean_sem(tm[key][..., ci])[0], color=col or row_c, linestyle=ls, linewidth=lw, label=lab)
            else:
                m, s = _mean_sem(tm['cooperativity'][..., ci])
                ax.fill_between(x, m - s, m + s, color=row_c, alpha=0.25, linewidth=0)
                ax.plot(x, m, color=row_c, linewidth=0.6)
            if quantity == 'cooperativity' or _is_diff(clab):
                ax.axhline(0, color='black', linewidth=0.4, linestyle=':')
            ax.tick_params(labelsize=5, length=1.5, pad=1)
            if ri == 0:
                ax.set_title(clab, fontsize=6.5, pad=2)
            if ci != first_col[block]:                 # same scale as the first panel of its contrast
                ax.tick_params(labelleft=False)
            if ri < len(rows) - 1:
                ax.tick_params(labelbottom=False)
    for block, ax in ax_ref.items():
        if ylims and block in ylims:
            ax.set_ylim(*ylims[block])
    fig.supxlabel(xlabel, fontsize=6.5, y=0.3 / height)
    fig.text(0.008, 0.5, 'Predicted signal' if quantity == 'absolute' else 'Cooperativity effect', rotation=90,
             ha='center', va='center', fontsize=7)
    if quantity == 'absolute':
        handles = [Line2D([], [], color=col or SECOND_C, linestyle=ls, linewidth=lw, label=lab)
                   for _, lab, col, ls, lw in ABS_LINES]
        fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.004))
    return fig


def plot_row_matrices(rows, offsets, columns, title: str = '', header: Optional[tuple] = None,
                      vmax: Optional[dict] = None, sigma: float = 1.0, diff_cmap=None, vmax_pct: float = 98.0,
                      label_peak: bool = True,
                      part_colors: Optional[Dict[str, str]] = None, fixed: Sequence[str] = (),
                      xlabel: str = 'Anchor offset (bp)', ylabel: str = 'Partner offset (bp)',
                      width: Optional[float] = None, row_h: float = 0.95):
    """
    One row per (label, drawing, grid), grid (X, Y, column) the cooperativity averaged over backgrounds, as a
    2D map of the anchor offset (x) against the partner offset (y) per column, Gaussian smoothed (sigma in
    grid steps, 0 for none). One colour scale per contrast, symmetric at the vmax_pct percentile of |value|
    (lower it to see weak structure, raise it to 100 so a sharp peak does not saturate); a difference column
    uses `diff_cmap`. Smoothing spreads a single-offset peak, such as a composite element at gap 0, into
    offsets where it does not exist, so use sigma=0 for those. label_peak writes each map's largest value
    (in magnitude) in its corner, so a peak that saturates the scale is still read off the figure.
    """
    from matplotlib.ticker import MaxNLocator
    from scipy.ndimage import gaussian_filter
    draw = any(r[1] is not None for r in rows)
    fig, gs, height, pcols, width = _row_frame(len(rows), columns, width, row_h, 1.8, title, header, extra_rows=1, draw=draw,
                                               per=1.4, draw_w=1.8)
    logos = [r[1] for r in rows if isinstance(r[1], str)]
    max_len = max((len(s) for s in logos), default=None)
    builds = [r[1] for r in rows if isinstance(r[1], list)]
    span = (-1.5, max(_construct_len(b) for b in builds) + 1.5) if builds else None
    part_colors = _part_colors(builds, part_colors)
    sm = {ri: gaussian_filter(np.asarray(r[2], np.float64), (sigma, sigma, 0)) if sigma else np.asarray(r[2])
          for ri, r in enumerate(rows)}
    blocks = _blocks(columns)
    vmax = vmax or {b: np.nanpercentile(np.abs(np.concatenate([sm[ri][..., i].ravel() for ri in sm for i in idx])), vmax_pct)
                    for b, idx in blocks.items()}
    step = offsets[1] - offsets[0]
    ext = [offsets[0] - step / 2, offsets[-1] + step / 2] * 2
    ticks = [int(offsets[0]), int(offsets[len(offsets) // 2]), int(offsets[-1])]
    ims, ax_first = {}, None
    for ri, (label, drawing, _) in enumerate(rows):
        ax_t = fig.add_subplot(gs[ri + 1, 0])
        ax_t.set_axis_off()
        ax_t.text(1.0, 0.5, label, transform=ax_t.transAxes, ha='right', va='center', fontsize=5.4, linespacing=1.3)
        ax_c = fig.add_subplot(gs[ri + 1, 1])
        ax_c.set_axis_off()
        _draw(ax_c, drawing, max_len, span, part_colors, fixed, independent=True)
        for ci, (block, clab) in enumerate(columns):
            ax = fig.add_subplot(gs[ri + 1, pcols[ci]])
            ax_first = ax_first or ax
            v = vmax[block]
            im = ax.imshow(sm[ri][..., ci].T, origin='lower', extent=ext, vmin=-v, vmax=v, interpolation='nearest',
                           cmap=(diff_cmap or 'PuOr_r') if _is_diff(clab) else 'RdBu_r')
            ims.setdefault(block, im)
            if label_peak:
                g = sm[ri][..., ci]
                pk = g.flat[np.nanargmax(np.abs(g))]
                ax.text(0.97, 0.95, f'{pk:+.2g}', transform=ax.transAxes, ha='right', va='top', fontsize=5,
                        color='#333333')
            ax.set_xticks([])
            ax.set_yticks([])
            if ri == 0:
                ax.set_title(clab, fontsize=6.5, pad=2)
            if ri == len(rows) - 1 and ci == 0:
                ax.set_xticks(ticks)
                ax.set_yticks(ticks)
                ax.tick_params(labelsize=4.5, length=1.5, pad=1)
    k = 0
    for block, idx in blocks.items():
        cell = fig.add_subplot(gs[-1, pcols[k]:pcols[k + len(idx) - 1] + 1])
        cell.set_axis_off()
        cb = fig.colorbar(ims[block], cax=cell.inset_axes([0.08, 0, 0.84, 1]), orientation='horizontal')
        cb.ax.xaxis.set_major_locator(MaxNLocator(nbins=3 if len(idx) == 1 else 5, symmetric=True))
        cb.ax.tick_params(labelsize=4.5, length=1.5, pad=1)
        cb.set_label('Cooperativity effect' + (f', {block}' if block else ''), fontsize=5.5, labelpad=1)
        cb.outline.set_linewidth(0.4)
        k += len(idx)
    fig.supxlabel(xlabel, fontsize=6.5, y=0.2 / height)
    fig.text(ax_first.get_position().x0 - 0.2 / width, 0.5, ylabel, rotation=90, ha='center', va='center', fontsize=6.5)
    return fig


# -- every 2D scan of a design in one matrix of panels ---------------------------------------------
def plot_pair_grid(grids: Dict[Tuple[str, str], np.ndarray], anchors: Sequence[str], partners: Sequence[str], offsets,
                   vmax: float, cmap='RdBu_r', label: str = 'Cooperativity effect',
                   row_labels: Optional[Dict[str, str]] = None, cell: float = 1.0):
    """
    The 2D scans of a design as one matrix of panels, anchors down and partners across:
    each panel is a pair's grid (anchor offset, partner offset), drawn with the anchor's offset up and the
    partner's across. Pairs the design does not hold stay empty. One symmetric colour scale (+- vmax) and one colour
    bar for the whole figure; pass the same vmax to the figures that should be compared.
    """
    import matplotlib.pyplot as plt
    na, npart = len(anchors), len(partners)
    cell = min(cell, 7.2 / max(npart, 1))
    fig, axes = plt.subplots(na, npart, figsize=(npart * cell + 1.3, na * cell + 0.9), squeeze=False,
                             gridspec_kw=dict(hspace=0.12, wspace=0.08))
    step = offsets[1] - offsets[0] if len(offsets) > 1 else 1
    ext = [offsets[0] - step / 2, offsets[-1] + step / 2] * 2
    im = None
    for ai, a in enumerate(anchors):
        for pi, p in enumerate(partners):
            ax = axes[ai, pi]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[['left', 'bottom']].set_visible(False)
            if (a, p) in grids:
                im = ax.imshow(grids[(a, p)], origin='lower', extent=ext, cmap=cmap, vmin=-vmax, vmax=vmax,
                               interpolation='nearest')
            else:
                ax.set_facecolor('none')
            if ai == 0:
                ax.set_title(p, fontsize=6, rotation=40, ha='left', va='bottom', loc='left')
            if pi == 0:
                ax.set_ylabel((row_labels or {}).get(a, a), fontsize=6, rotation=0, ha='right', va='center')
    filled = [(ai, pi) for ai, a in enumerate(anchors) for pi, p in enumerate(partners) if (a, p) in grids]
    ax0 = axes[max(filled, key=lambda t: (t[0], -t[1])) if filled else (na - 1, 0)]     # the lowest drawn panel
    ticks = [int(offsets[0]), int(offsets[len(offsets) // 2]), int(offsets[-1])]
    ax0.set_xticks(ticks)
    ax0.set_yticks(ticks)
    ax0.tick_params(labelsize=5, length=1.5, pad=1)
    ax0.set_xlabel('Partner offset (bp)', fontsize=6)
    from ..plotting import _text_width
    names = [(row_labels or {}).get(a, a) for a in anchors]
    left = axes[0, 0].get_position().x0 - (max(_text_width(n.split('\n'), 6) for n in names) + 0.15) / fig.get_figwidth()
    mid = (axes[-1, 0].get_position().y0 + axes[0, 0].get_position().y1) / 2
    fig.text(left, mid, 'Anchor offset (bp)', rotation=90, ha='right', va='center', fontsize=6)
    if im is not None:
        cb = fig.colorbar(im, ax=axes, fraction=min(0.05, max(0.012, 0.12 / npart)), pad=0.02)
        cb.set_label(label, fontsize=6)
        cb.ax.tick_params(labelsize=5)
    return fig
