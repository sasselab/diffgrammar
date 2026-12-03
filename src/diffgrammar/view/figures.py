"""
The viewer's figures, drawn by the package's own plotting functions so that they match the report and the
walkthrough notebooks. Each returns a closed matplotlib figure; the app renders it.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .. import plotting as P
from ..analysis import Analysis, Example
from . import data as V

TRACK_BARS = 1000       # longer tracks are drawn per bin: one bar per base is slow, and finer than the pixels
LOGO_BP = 1000          # the attribution logos show at most this many bases at a time (10 px per base)


def is_long(ex: Example) -> bool:
    """Whether the input is too long to show whole as attribution logos, so the panel shows one locus at a time."""
    return len(ex.record['contributions']) > LOGO_BP


def _closed(fig):
    import matplotlib.pyplot as plt
    plt.close(fig)
    return fig


def motif_logos(an: Analysis, cluster: int, matrix_id: Optional[str] = None):
    """The cluster's contribution logo above one of its JASPAR matches in bits (default the best), aligned to it."""
    hits = V.jaspar_hits(an, cluster)
    if not len(hits):
        return _closed(P.plot_logo_grid([[(an.logos[int(cluster)], f'cl{cluster} consensus')]], width=3.4))
    h = hits.set_index('id').loc[matrix_id or hits['id'].iat[0]]
    logo, jas = V.aligned_logos(an, cluster, h.name)
    rows = [[(logo, f'cl{cluster} consensus')], [(jas, f"{h['tf']} ({h.name})  p = {h['pval']:.0e}")]]
    return _closed(P.plot_logo_grid(rows, row_labels=['Consensus', 'JASPAR'], width=min(7.0, 0.9 + 0.22 * len(logo)),
                                    row_height=1.0))


def cluster_row(an: Analysis, cluster: int):
    """
    The cluster's row of the report's cluster figure (plotting.plot_cluster_report): its seqlets stronger in each
    condition per set, and each condition's contribution at them. The contribution axis is scaled to this cluster.
    None for seqlets called before mot_max_a / mot_max_b were stored.
    """
    meta = V.seqlet_meta(an)
    if not {'mot_max_a', 'mot_max_b'} <= set(meta.columns):
        return None
    hits = an.hits.get(int(cluster))
    name = f"cl{cluster}\n{hits[0]['tf']}" if hits else f'cl{cluster}'
    attributed = an.thresholds.groupby(['set_name', 'contrast'])['coord'].nunique().to_dict()
    fig = P.plot_cluster_report(meta, [int(cluster)], {int(cluster): an.logos[int(cluster)]}, {int(cluster): name},
                                an.sets, [an.contrast.name], attributed, set_labels=an.set_labels,
                                color_a=an.colors[an.label_a], color_b=an.colors[an.label_b],
                                label_a=an.label_a, label_b=an.label_b, row_height=0.9)
    return _closed(fig)


def region_tracks(an: Analysis, ex: Example, highlight: Optional[int] = None, n_bins: int = 2000):
    """
    The region's contributions under each condition and their difference: Analysis.plot_example_tracks on short
    inputs; on long ones the largest and smallest contribution of each bin (so that one strong base still shows),
    with the seqlets marked along the top and those of cluster `highlight` in colour.
    """
    L = len(ex.record['contributions'])
    if L <= TRACK_BARS:
        return an.plot_example_tracks(ex)
    import matplotlib.pyplot as plt
    la, lb = an.label_a, an.label_b
    r, tracks = ex.record, ex.tracks
    colors = {ex.diff_name: (an.colors[la], an.colors[lb])}
    edges = np.linspace(0, L, min(n_bins, L) + 1).astype(int)
    fig, axes = plt.subplots(len(tracks), 1, figsize=(7.0, 1.3 * len(tracks) + 0.3), sharex=True,
                             constrained_layout=True)
    for ax, (label, c) in zip(axes, tracks.items()):
        hi, lo = np.maximum.reduceat(c, edges[:-1]), np.minimum.reduceat(c, edges[:-1])
        neg, pos = colors.get(label, ('#999999', '#444444'))
        ax.fill_between(edges, 0, np.r_[np.maximum(hi, 0), max(hi[-1], 0)], step='post', color=pos, lw=0)
        ax.fill_between(edges, np.r_[np.minimum(lo, 0), min(lo[-1], 0)], 0, step='post', color=neg, lw=0)
        ax.axhline(0, color='black', lw=0.5)
        ax.set_xlim(0, L)
        ax.set_ylabel(label)
        for s in ex.seqlets:
            hl = highlight is not None and int(s['cluster']) == int(highlight)
            ax.vlines((s['start'] + s['end']) / 2, 0.88 if hl else 0.94, 1.0, transform=ax.get_xaxis_transform(),
                      color='#D98E04' if hl else '#777777', lw=0.8 if hl else 0.5)
    axes[-1].set_xlabel('Input position (bp)')
    axes[0].set_title(f"{r['coord']} ({r['set_name']}): budget {r['pred']:.1f} from {r['budget_source']}", fontsize=9)
    return _closed(fig)


def region_logo(an: Analysis, ex: Example, highlight=None, locus: Optional[int] = None,
                share_y: bool = True, window: Optional[tuple] = None, ymax: Optional[float] = None, pad: int = 40):
    """
    The region as attribution logos (Analysis.plot_example_logos): each base at its contribution in A, B and
    B − A, each seqlet named by its motif, those of cluster `highlight` in colour. The whole input up to LOGO_BP
    bases; on a longer input one locus of data.seqlet_loci (default the one with the strongest seqlet of
    `highlight`) with pad bases around it, at most LOGO_BP. An explicit `window` (lo, hi) overrides that, and may
    reach beyond the input; ymax fixes the contribution scale (for several regions on one scale).
    """
    L = len(ex.record['contributions'])
    if window is not None:
        window = (int(window[0]), int(window[1]))
    elif L > LOGO_BP:
        loci = V.seqlet_loci(ex)
        if loci:
            group = loci[V.strongest_locus(loci, highlight) if locus is None else locus]
            lo, hi = max(0, group[0]['start'] - pad), min(L, group[-1]['end'] + pad)
            if hi - lo > LOGO_BP:
                lo = max(0, min((group[0]['start'] + group[-1]['end']) // 2 - LOGO_BP // 2, L - LOGO_BP))
                hi = lo + LOGO_BP
            window = (lo, hi)
        else:
            window = (0, LOGO_BP)
    names = list(V.motif_names(pd.DataFrame(ex.seqlets))) if ex.seqlets else None
    return an.plot_example_logos(ex, window=window, names=names, highlight=highlight, share_y=share_y, ymax=ymax)


def region_logos(an: Analysis, ex: Example, per_row: int = 5):
    """The region's seqlets as contribution logos, titled by motif, position and direction."""
    if not ex.seqlets:
        return None
    names = V.motif_names(pd.DataFrame(ex.seqlets))
    items = [(logo, f"{name}  {s['start']}-{s['end']}  {'+' if s['sign'] > 0 else '−'}")
             for s, name, logo in zip(ex.seqlets, names, V.seqlet_logos(an, ex.seqlets))]
    rows = [items[i:i + per_row] for i in range(0, len(items), per_row)]
    return _closed(P.plot_logo_grid(rows, width=7.0))


def selection_funnel(an: Analysis):
    """Every contrast's selection, as bars per set (Analysis.plot_selection_funnel); None without a region table."""
    return an.plot_selection_funnel()


def predicted_signal(an: Analysis):
    return an.plot_predicted_signal()


def measured_predicted(an: Analysis):
    return an.plot_measured_predicted()


def selection_scatter(an: Analysis):
    """The attribute step's candidates, measured against predicted (Analysis.plot_region_selection); None without them."""
    if 'attribute' not in an.cfg:
        return None
    return an.plot_region_selection()


def seqlet_threshold(an: Analysis):
    return an.plot_seqlet_threshold()


def cluster_report(an: Analysis):
    """The report's cluster figure (report/cluster_report): None for a run whose seqlets predate mot_max_a / mot_max_b."""
    return an.plot_cluster_report()


def cooc_counts(an: Analysis, level: str = 'subfamily'):
    """
    Motif co-occurrence as absolute region counts, sign-matched (view.data.cooc_counts), one panel per class in its
    colour: each motif's regions as bars, the regions carrying both as a heatmap, dots where a pair is more often
    together than independence. None with fewer than two motifs.
    """
    c = V.cooc_counts(an, level)
    if len(c['keys']) < 2:
        return None
    panels = [{**p, 'title': f"{an.set_labels.get(p['set_name'], p['set_name'])}   ({p['regions']:,} regions)",
               'color': an.set_colors.get(p['set_name'], '#555555')} for p in c['panels']]
    signed = any(p['sign'] for p in c['panels'])
    sub = level == 'subfamily'
    return _closed(P.plot_cooc_counts(
        c['labels'], c['families'], panels,
        title=f'Motif co-occurrence as absolute region counts\n{level} level',
        legend_title='Subfamilies grouped and coloured by TF family' if sub else 'Clusters grouped and coloured by subfamily',
        single='family with one subfamily here' if sub else 'subfamily with one cluster here',
        dot_label=f"more often together than independence (Fisher, FDR < {c['alpha']:g})"))


def logo_thumbnail(an: Analysis, cluster: int, width: float = 1.4, height: float = 0.36, dpi: int = 120) -> str:
    """A cluster's contribution logo as a small transparent PNG data URI, for a table cell (plotting.draw_logo)."""
    import base64
    import io
    import matplotlib.pyplot as plt
    m = np.asarray(an.logos[int(cluster)], float)
    fig = plt.figure(figsize=(width, height), dpi=dpi)
    ax = fig.add_axes((0, 0, 1, 1))
    P.draw_logo(ax, m)
    ax.set_xlim(-0.5, len(m) - 0.5)
    ax.set_ylim(min(float(np.clip(m, None, 0).sum(axis=1).min()), 0.0), max(float(np.clip(m, 0, None).sum(axis=1).max()), 1e-9))
    ax.axis('off')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', transparent=True)
    plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def group_report(an: Analysis, level: str, key: str):
    """
    The report's cluster figure (Analysis.plot_cluster_report) for the clusters of one name of view.data.group_table,
    with [expression] a panel per set of the fold changes of the genes of the regions where each cluster has a seqlet.
    """
    t = V.group_table(an, level)
    rows = t[t['key'] == key] if len(t) else t
    return an.plot_cluster_report(clusters=list(rows['clusters'].iat[0]), targets=True) if len(rows) else None


def motif_bubbles(an: Analysis):
    """
    The report's bubble plot (report/motif_bubbles) at the report's level, for the analysis contrast: the motifs in most
    regions of each set, the share of each set's regions carrying them and, with two classes (differential_sets: A, B),
    the log2 prevalence ratio B over A in the classes' colours, and with [expression] the fold change of each motif's
    candidate TFs (expression.tf_members). Its motif table is computed as the report step computes it, so the report
    need not have run. None without the families step.
    """
    import textwrap
    from .. import summaries as S
    r = an.cfg['report']
    level = r['level']
    if not V.has(an, 'families/cluster_families.csv'):
        return None
    meta, c = an.seqlets.meta, an.contrast.name
    den = S.denominators(meta, an.thresholds, r['denominator'])
    lab = S.label_seqlets(meta, an.families, min_cluster_size=r['min_cluster_size'])
    table = S.motif_table(lab[lab['contrast'] == c], level=level, den=den)
    sets = [s for s in an.sets if s in set(table['set_name'])]
    motifs = list(dict.fromkeys(m for s in sets for m in S.top_motifs(table, level, s, n=r['top_n'])))
    largest = an.families.sort_values('n_seqlets', ascending=False).drop_duplicates(level)
    logos = {row[level]: an.logos[int(row['cluster'])] for _, row in largest.iterrows() if int(row['cluster']) in an.logos}
    labels = ['\n'.join(textwrap.wrap(an.set_labels.get(s, s), 8, break_long_words=False)) +
              f'\nn={int(den.get((s, c), 0)):,}' for s in sets]
    pair = V.differential_sets(an)
    A, B = pair if pair else (None, None)
    colors = an.set_colors
    de = None
    if an.expression_table is not None:
        from .. import expression as X
        de = X.tf_members(an.expression_table, an.annotations, an.families, an.hits, level, motifs)
    la, lb = an.set_labels.get(A, A), an.set_labels.get(B, B)
    fig = P.plot_motif_bubbles(table, motifs, [(s, c) for s in sets], level=level, logos=logos,
                               column_labels=labels, color_a=colors.get(A, P.DEFAULT_A), color_b=colors.get(B, P.DEFAULT_B),
                               label_a=an.label_a, label_b=an.label_b, color_by=r['color_by'],
                               ratio=S.prevalence_ratio(table, level, B, A) if pair else None,
                               ratio_label=f'log$_2$ prevalence, {lb} / {la}' if pair else '', de=de,
                               de_label=f'TF log$_2$FC ({an.label_b} / {an.label_a})')
    return _closed(fig)


def motif_expression(an: Analysis, cluster: int):
    """The genes assigned to the regions carrying a cluster, per set, against the set's other genes; None without [expression]."""
    return an.plot_motif_targets('cluster', [int(cluster)], None)


def effect_scatter(an: Analysis, name: str, *color_by):
    """A configured pair of [report] effect_pairs, from the table the report step wrote or computed here."""
    from ..effects import stored_pair, scatter_args
    table, x, y, sets, value = stored_pair(an, name)
    return _closed(P.plot_effect_scatter(*scatter_args(an, table, x, y, color_by, sets, value)))


MAX_NAMED = 15          # the pairs named on each side of the differential volcano, most significant first


def _tf_name(label: str) -> str:
    """A motif label as one TF name: the first of 'ETV7/ETS1 +3'; cluster labels such as 'cl87 ETV7' stay whole."""
    import re
    return re.sub(r' \+\d+$', '', str(label).split('/')[0])


def _motif_colors(keys: list, avoid: tuple) -> dict:
    """One colour per motif key, in order, from tab10, tab20b, tab20c and tab20 without greys, pale colours and colours
    close to those in `avoid` (the two classes')."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex, to_rgb
    reserved = [to_rgb(c) for c in avoid]

    def usable(c):
        r = to_rgb(c)
        return (max(r) - min(r) >= 0.10 and sum(r) / 3 <= 0.80
                and all(sum((a - b) ** 2 for a, b in zip(r, q)) > 0.06 for q in reserved))
    pool = [to_hex(c) for cm in ('tab10', 'tab20b', 'tab20c', 'tab20') for c in plt.get_cmap(cm).colors]
    palette = [c for c in dict.fromkeys(pool) if usable(c)]
    return {k: palette[i % len(palette)] for i, k in enumerate(keys)}


def _slots(targets, top: float = 0.90, bottom: float = 0.03, step: float = 0.05) -> list:
    """
    Heights (axes fraction) for names next to markers at `targets`, highest first: each at its marker's height where
    it can be, else just far enough below the one above (or above the one below, near the bottom) not to overlap.
    """
    y = [min(t, top) for t in targets]
    for i in range(1, len(y)):
        y[i] = min(y[i], y[i - 1] - step)
    if y and y[-1] < bottom:
        y[-1] = bottom
        for i in range(len(y) - 2, -1, -1):
            y[i] = max(y[i], y[i + 1] + step)
    return y


def differential_volcano(an: Analysis, level: str = 'subfamily', colors: tuple = ('#1f77b4', '#d62728'),
                         source: str = 'seqlets'):
    """
    pair_differential as a volcano: each compared pair at the difference of its odds ratios between the classes (x)
    and -log10 p (y), drawn by split_volcano. colors: the two classes' (A, B); source: where the motifs come from
    (view.data.motif_sites). None for a run without two classes.
    """
    d = V.pair_differential(an, level, source)
    if d.empty:
        return None
    A, B = d.attrs['sets']
    labels = getattr(an, 'set_labels', None) or {}
    la, lb = labels.get(A, A), labels.get(B, B)
    t = d[d['tested']]
    n_hit = int((t['q'] <= d.attrs['alpha']).sum())
    return split_volcano(t, d.attrs['alpha'], (la, lb), colors, xlabel=f'log$_2$ odds ratio, {lb} minus {la}',
                         title=f'Differential motif pairing, Woolf homogeneity test\n{n_hit} of {len(t)} compared pairs '
                               f'at FDR < {d.attrs["alpha"]:g}' + (', motifs by scanning' if source == 'scan' else ''))


def pair_regression_volcano(an: Analysis, colors: tuple = ('#1f77b4', '#d62728'), source: str = 'scan'):
    """
    The pair-regression step's pairs from one source (view.data.pair_regression) as a volcano: each pair at its term on
    the measured log2 fold change (x) and -log10 p (y), drawn by split_volcano. colors: the contrast's (A, B). None
    without that source.
    """
    d = V.pair_regression(an, source)
    if d.empty:
        return None
    alpha = float(d.attrs.get('alpha', 0.05))
    n_hit = int((d['q'] <= alpha).sum())
    where = 'motifs by scanning' if source == 'scan' else 'seqlets of the attributed regions'
    return split_volcano(d.rename(columns={'pair': 'diff'}), alpha, (an.label_a, an.label_b), colors,
                         xlabel=f'Pair term, log$_2$ fold change {an.label_b} / {an.label_a}',
                         title=f'Motif pairs against the measured differential, {where}, {d.attrs.get("regions", 0):,} '
                               f'regions\n{n_hit} of {len(d)} pairs at FDR < {alpha:g}')


def split_volcano(t: pd.DataFrame, alpha: float, names_ab: tuple, colors: tuple, xlabel: str, title: str):
    """
    Pairs (a, b, a_label, b_label, diff, p, q) at diff (x) and -log10 p (y). A pair at q <= alpha is a marker split
    between its two motifs, each half in its motif's colour, and is named on its side in the same colours (the MAX_NAMED
    most significant per side); the rest are grey. names_ab, colors: the sides' names and colours, negative first.
    """
    import matplotlib.pyplot as plt
    from collections import Counter
    from matplotlib.markers import MarkerStyle
    from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
    la, lb = names_ab
    t = t.assign(nlp=lambda x: -np.log10(np.clip(x['p'].to_numpy(float), 1e-300, 1.0)))
    hit = t['q'] <= alpha
    hits = t[hit]
    full = {**dict(zip(t['a'], t['a_label'])), **dict(zip(t['b'], t['b_label']))}
    names = {k: _tf_name(v) for k, v in full.items()}
    dup = pd.Series(names, dtype=object).duplicated(keep=False)
    names = {k: (full[k] if dup[k] else v) for k, v in names.items()}           # two motifs, one TF name: the labels
    freq = Counter(list(hits['a']) + list(hits['b']))
    col = _motif_colors([k for k, _ in sorted(freq.items(), key=lambda kv: (-kv[1], names[kv[0]]))], colors)
    with plt.rc_context(P.RC):
        fig, ax = plt.subplots(figsize=(8.4, 5.4), constrained_layout=True)
        ax.axvline(0, lw=0.5, color='0.92', zorder=0)
        ax.scatter(t.loc[~hit, 'diff'], t.loc[~hit, 'nlp'], s=9, c='#c9c9c9', alpha=0.7, linewidths=0, rasterized=True,
                   zorder=2)
        for _, r in hits.iterrows():
            for side, k in (('left', r['a']), ('right', r['b'])):
                ax.plot(r['diff'], r['nlp'], ls='none', marker=MarkerStyle('o', fillstyle=side), ms=10, mfc=col[k],
                        mec='white', mew=0.8, zorder=4)
        span = float(t['diff'].abs().max()) if len(t) else 1.0
        lim = 1.1 * span * (1.8 if len(hits) else 1.0)        # the outer part of each side for the names
        top = max(2.0, 1.12 * float(t['nlp'].max())) if len(t) else 2.0
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-0.04 * top, top)

        def ladder(rows, x, align):
            rows = rows.nlargest(MAX_NAMED, 'nlp')
            at = _slots([ax.transLimits.transform((u, v))[1] for u, v in zip(rows['diff'], rows['nlp'])])
            for y, (_, r) in zip(at, rows.iterrows()):
                box = HPacker(pad=0, sep=0, align='center', children=[
                    TextArea(names[r['a']], textprops=dict(color=col[r['a']], size=7.2)),
                    TextArea(' \u00d7 ', textprops=dict(color='0.45', size=7.2)),
                    TextArea(names[r['b']], textprops=dict(color=col[r['b']], size=7.2))])
                ax.add_artist(AnnotationBbox(box, (r['diff'], r['nlp']), xybox=(x, y), xycoords='data',
                                             boxcoords='axes fraction', box_alignment=(align, 0.5), frameon=False, pad=0,
                                             arrowprops=dict(arrowstyle='-', lw=0.5, color='0.55', shrinkA=2, shrinkB=5)))
        ladder(hits[hits['diff'] < 0], 0.012, 0.0)
        ladder(hits[hits['diff'] > 0], 0.988, 1.0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('\u2212log$_{10}$ $p$')
        ax.set_title(title, linespacing=1.35)
        ax.text(0.012, 0.985, f'higher in {la}', transform=ax.transAxes, ha='left', va='top', fontsize=8.5, color=colors[0])
        ax.text(0.988, 0.985, f'higher in {lb}', transform=ax.transAxes, ha='right', va='top', fontsize=8.5, color=colors[1])
        if len(hits):
            note = 'Each marker is split between its two motifs; the label carries the same colours'
            if max((hits['diff'] < 0).sum(), (hits['diff'] > 0).sum()) > MAX_NAMED:
                note += f'; the {MAX_NAMED} most significant are named on each side'
            ax.text(0.5, -0.135, note, transform=ax.transAxes, ha='center', va='top', fontsize=8, color='0.35')
    return _closed(fig)
