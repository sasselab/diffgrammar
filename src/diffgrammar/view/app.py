"""
A finished run in the browser: the motif map and table, one motif's logos, report row, regions, positions and
JASPAR matches, which motif pairs differ between the classes and their regions, any region's tracks and seqlets,
and the marginalized pairs.

    diffgrammar view                                  # in the folder of the run's config.toml

Every number and figure comes from diffgrammar.view.data / figures (Python, kept for the session); this file
only lays them out and passes selections between them. The config is also read from DIFFGRAMMAR_CONFIG.
"""
import base64
import html
import io
import json
import os
import struct
import sys
import warnings

import altair as alt
import numpy as np
import matplotlib
import matplotlib.colors as mcolors
import pandas as pd
import streamlit as st

matplotlib.use('Agg')
warnings.filterwarnings('ignore', message='Automatically deduplicated selection parameter')   # one row pick, many columns

from diffgrammar import Analysis            # noqa: E402
from diffgrammar.marginalize.plots import ABS_LINES, SECOND_C    # noqa: E402
from diffgrammar.view import data as V      # noqa: E402
from diffgrammar.view import figures as F   # noqa: E402
from diffgrammar.view import pages as PG    # noqa: E402
from diffgrammar.view import tracks as T     # noqa: E402
from diffgrammar.plotting import plot_logo_grid as P_logo_grid   # noqa: E402
from diffgrammar.plotting import SINGLE_FAMILY_C, TARGET_COLOR, family_colors   # noqa: E402

st.set_page_config(page_title='diffgrammar', layout='wide', initial_sidebar_state='collapsed')


@st.cache_resource(show_spinner='Reading the run')
def load(config: str, contrast: str = None) -> Analysis:
    return Analysis(config, contrast=contrast)


@st.cache_resource(max_entries=64, show_spinner=False)
def _figure(name: str, config: str, contrast, args: tuple):
    an = load(config, contrast)
    if name.startswith('region_'):
        return getattr(F, name)(an, V.region(an, args[0]), *args[1:])
    return getattr(F, name)(an, *args)


def figure(name: str, config: str, *args):
    """A figure of diffgrammar.view.figures, drawn once per session, contrast and arguments."""
    return _figure(name, config, st.session_state.get('contrast'), args)


@st.cache_data(max_entries=64, show_spinner=False)
def _rendered(name: str, config: str, contrast, args: tuple, dpi: int, tight: bool = False):
    fig = _figure(name, config, contrast, args)
    if fig is None:
        return None
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, **({'bbox_inches': 'tight', 'pad_inches': 0.05} if tight else {}))
    png = buf.getvalue()
    w, h = struct.unpack('>II', png[16:24])          # the PNG's own size, which a tight box changes
    return png, int(w), int(h)


def rendered(name: str, config: str, *args, dpi: int = 100, tight: bool = False):
    """
    A figure of diffgrammar.view.figures as PNG bytes and its size in pixels, once per session, contrast and arguments.
    tight: cropped to what is drawn, for figures whose labels reach past their own edge (the report's).
    """
    return _rendered(name, config, st.session_state.get('contrast'), args, dpi, tight)


def show(fig, width='stretch'):
    if fig is not None:
        st.pyplot(fig, width=width)


# The bar stays under Streamlit's own header (3.75rem, which keeps the app menu) as the page scrolls: sticky
# within the main scroll area, above the page's charts and tables, below the header and the widgets' pop-ups.
# Streamlit draws a keyed container inside a layout wrapper as tall as the container, so the wrapper is what sticks.
BAR_CSS = """<style>
.stMain [data-testid="stMainBlockContainer"] {{ padding-top: 3.75rem !important; }}
[data-testid="stLayoutWrapper"]:has(> .st-key-topbar), [data-testid="stLayoutWrapper"]:has(> * > .st-key-topbar),
.st-key-topbar {{ position: sticky; top: 3.75rem; z-index: 999989; background: {bg}; }}
.st-key-topbar {{ border-bottom: 1px solid {line}; padding: 0.45rem 0 0.55rem 0; }}
</style>"""


def bar_style() -> str:
    """BAR_CSS in the colours of the theme the browser shows."""
    dark = getattr(getattr(st.context, 'theme', None), 'type', None) == 'dark'
    bg = st.get_option('theme.backgroundColor') or ('#0e1117' if dark else '#ffffff')
    return BAR_CSS.format(bg=bg, line='rgba(250, 250, 250, 0.2)' if dark else 'rgba(49, 51, 63, 0.2)')


def run_title(an, with_contrast: bool = True) -> str:
    """
    The run's name for the bar, as a title (ledidi_designs reads Ledidi designs): a slim bar shaded from B's colour to
    A's, the name large, and the contrast as a soft pill with each condition in its colour. One line of HTML, as
    markdown reads an indented line as code.
    """
    la, lb = an.label_a, an.label_b
    name = (an.cfg['run'].get('name') or 'diffgrammar').replace('_', ' ')
    pill = (f'<span style="font-size:0.95rem;font-weight:600;padding:0.25rem 0.75rem;border-radius:999px;'
            f'background:rgba(128,128,128,0.12);white-space:nowrap"><span style="color:{an.colors[lb]}">{html.escape(lb)}</span>'
            f' \u2212 <span style="color:{an.colors[la]}">{html.escape(la)}</span></span>') if with_contrast else ''
    return (f'<div style="display:flex;align-items:center;gap:0.8rem">'
            f'<span style="width:5px;height:2rem;border-radius:3px;background:linear-gradient(180deg,{an.colors[lb]},'
            f'{an.colors[la]})"></span><span style="font-size:1.75rem;font-weight:700;letter-spacing:-0.02em;'
            f'line-height:1.1">{html.escape(name[:1].upper() + name[1:])}</span>{pill}</div>')


config = next((a for a in sys.argv[1:] if a.endswith('.toml')), None) or os.environ.get('DIFFGRAMMAR_CONFIG') or \
    st.text_input('Run config (TOML)')
if not config:
    st.info('Give the config of a run: `diffgrammar view config.toml`.')
    st.stop()
an = load(config)
contrasts = list(an.cfg['contrasts'])

# -- the bar: the run and its contrast here, the pages added at the end, once every page is defined ----------------
bar = st.container(key='topbar', horizontal=True, horizontal_alignment='distribute', vertical_alignment='center')
with bar:
    st.html(bar_style())
    st.markdown(run_title(an, with_contrast=len(contrasts) == 1), width='content', unsafe_allow_html=True)
    if len(contrasts) > 1:
        an = load(config, st.selectbox('Contrast', contrasts, key='contrast', label_visibility='collapsed', width=260,
                                       format_func=lambda c: f'{c}: {an.cfg["contrasts"][c].get("label_b", "B")} − '
                                                             f'{an.cfg["contrasts"][c].get("label_a", "A")}'))
ca, cb = an.colors[an.label_a], an.colors[an.label_b]
lab = lambda s: an.set_labels.get(s, s)      # noqa: E731


# -- one region ---------------------------------------------------------------------------------
def region_panel(coord: str, highlight=None, scan: bool = False):
    try:
        ex = V.region(an, coord)
    except (KeyError, FileNotFoundError, StopIteration):
        st.info(f'{coord}: its attributions are not in this folder, so there are no tracks to show. An export keeps '
                'the attributions of a sample of regions (attributions_kept.csv); the run itself has them all.')
        return
    hits = note = None
    if scan:
        try:
            with st.spinner("Scanning the sequence with the subfamilies' JASPAR matrices…", show_time=True):
                hits = V.region_scan(an, coord)
        except ValueError:
            note = 'This attribution store cannot give the input sequences, so there is nothing to scan.'
        except (KeyError, FileNotFoundError, StopIteration):
            note = 'Its input sequence is not in this folder, so there is nothing to scan.'
        else:
            if hits.empty:
                lo, hi = hits.attrs['window']
                note = (f"No subfamily matrix reaches p < {hits.attrs['threshold']:g} in the scanned part of this "
                        f'sequence ({lo:,}–{hi:,} bp of the input).')
                hits = None
    st.markdown(f'#### {coord}  ·  {lab(ex.record["set_name"])}')
    if V.gene_run(an):
        gene_elements_panel(coord)
    elif an.expression_table is not None:
        got = an.region_genes[an.region_genes['coord'] == coord].merge(an.expression_table, on='gene', how='left')
        if len(got):
            st.caption('Assigned genes: ' + ', '.join(f'{g} (log2FC {v:+.2f}{", padj < 0.05" if q < 0.05 else ""})' if pd.notna(v) else f'{g} (not in the table)'
                                                     for g, v, q in zip(got['gene'], got['log2fc'], got['padj'])))
        else:
            st.caption('No gene assigned to this region.')
    dark = getattr(getattr(st.context, 'theme', None), 'type', None) == 'dark'
    page, height = T.track_view(an, ex, highlight, dark, scan=hits)
    st.iframe(page, height=height)
    if hits is not None:
        lo, hi = hits.attrs['window']
        extra = (f" Bottom rows, the sequence alone, no attributions: each subfamily's best JASPAR matrices scanned "
                 f"over the central {hi - lo:,} bp of the input ({lo:,}–{hi:,}, both strands, "
                 f"p < {hits.attrs['threshold']:g}), one row per family in its colour, its subfamilies as different "
                 'shapes, a mark per hit over the span it covers. A motif can appear there that no seqlet supports, '
                 'and a seqlet can have no match there. Hover a mark for the matrix, strand, score and p.')
    else:
        extra = f' Motifs by scanning the sequence: {note}' if note else ''
    st.caption((f'Each base at its contribution to {an.label_b}: up where it raises the signal, down where it lowers it. '
                if an.single else
                f'Each base at its contribution in {an.label_a}, in {an.label_b} and in their difference by size: up where '
                f'the base contributes more in {an.label_b}, down where more in {an.label_a}, whatever its sign (so a base '
                f'repressing in both, more in {an.label_a}, points down). ') +
               'Bars zoomed out, the bases as letters zoomed in. Wheel, + and − or a double click zoom, drag moves, hover reads the numbers. '
               'Seqlets along the top in their subfamily’s colour (the Colour menu switches to family, cluster or ' +
               ('the direction they act in' if an.single else 'the condition they are stronger in') +
               ') and shaded down the tracks' +
               (', those of the chosen cluster in gold' if highlight is not None else '') +
               '; the cut dotted on the difference.' + extra)
    n = len(ex.seqlets)
    if n and st.toggle(f"Its {n} seqlet{'s' * (n != 1)} as a table, with their logos", key=f'seqlet_table_{coord}'):
        t = pd.DataFrame(ex.seqlets).assign(motif=lambda d: V.motif_names(d))
        cols = [c for c in ('motif', 'cluster', 'subfamily', 'start', 'end', 'seq', 'sign', 'mot_max') +
                (() if an.single else ('mot_max_a', 'mot_max_b')) if c in t]
        st.dataframe(t[cols].rename(columns={'mot_max_a': f'{an.label_a} contribution',
                                             'mot_max_b': f'{an.label_b} contribution'}),
                     hide_index=True, column_config={c: st.column_config.NumberColumn(format='%.3f')
                                                     for c in ('mot_max', f'{an.label_a} contribution',
                                                               f'{an.label_b} contribution')})
        show(figure('region_logos', config, coord))


# -- families ---------------------------------------------------------------------------------------
GROUP_NAMES = {'subfamily': 'Subfamily', 'group': 'Family', 'tf': 'Best JASPAR match'}
GROUP_PLURAL = {'subfamily': 'subfamilies', 'group': 'families', 'tf': 'best JASPAR matches'}


@st.cache_data(show_spinner=False, max_entries=512)
def logo_uri(config: str, contrast, cluster: int) -> str:
    """A cluster's logo as a small PNG data URI for a table cell, drawn once per run, contrast and cluster."""
    return F.logo_thumbnail(load(config, contrast), cluster)


ROW_PX = 42                    # one name of the Families list
BOX_PX = 680                   # the Families list's box, and the cluster figure's box beside it
FAMILY_COLUMNS = ('Best matches', 'Clusters', 'Regions', 'Share of regions', 'TF RNA-seq', 'log2 ratio')
FAMILY_HIDDEN = ('Clusters', 'Regions', 'log2 ratio')  # off until turned on under Columns, above the list
NAMED_TFS = 3                  # TFs named per row of the Families list, the strongest significant ones
CHECK = 'M-0.8,0.05L-0.25,0.6L0.85,-0.55'  # the tick of a row's box, a symbol path in [-1, 1]

# Streamlit draws a chart's toolbar (Show data, Download as PNG, Copy Vega-Lite spec, Fullscreen) above the chart and
# only on hover, which in the Families list's scroll box is outside the box, where the box cuts it off. There it sits
# in the box's top right corner instead, always shown and in front of the rows that scroll under it.
LIST_CSS = """<style>
:is(.st-key-family_list, .st-key-family_figure) [data-testid="stElementToolbar"] { position: sticky !important;
    top: 0 !important; opacity: 1 !important; z-index: 3; display: flex; justify-content: flex-end;
    padding: 0 0 0.3rem 0 !important; pointer-events: none; }
:is(.st-key-family_list, .st-key-family_figure) [data-testid="stElementToolbarButtonContainer"] { pointer-events: auto; }
</style>"""


def families_chart(t: pd.DataFrame, sets: list, expr: dict, lim: float, level: str, show=frozenset(FAMILY_COLUMNS)):
    """
    The Families list as one chart, a row per name, most regions first: a box ticked on the selected row, its logo,
    name, best matches, clusters and regions, each class's share of its regions as a bar in the class's colour, and
    its candidate TFs' RNA-seq fold changes as dots, named where padj < 0.05, gene, log2FC and padj on hover. A click on
    a row selects it ('row'). The chart's own data is the list as a table, for the toolbar's Show data.
    show: the FAMILY_COLUMNS to draw besides the box, the logo and the name.
    """
    n = len(t)
    rows = t.reset_index(drop=True).assign(i=lambda d: np.arange(len(d)))
    rows = rows.assign(y0=rows['i'] - 0.5, y1=rows['i'] + 0.5, box0=rows['i'] - 8 / ROW_PX, box1=rows['i'] + 8 / ROW_PX,
                       logo=[logo_uri(config, st.session_state.get('contrast'), cl[0]) if cl else None for cl in rows['clusters']])
    rows = rows.drop(columns=['clusters'])
    ys = alt.Scale(domain=[-0.5, n - 0.5], reverse=True, nice=False, zero=False)
    y = alt.Y('i:Q', scale=ys, axis=None)
    pick = alt.selection_point(fields=['key'], on='click', name='row', value=[{'key': rows['key'].iat[0]}], clear=False)
    tips = [alt.Tooltip('key:N', title=GROUP_NAMES[level].lower()), alt.Tooltip('regions:Q', title='regions', format=','),
            alt.Tooltip('n_clusters:Q', title='clusters')]

    def column(width: int, title: str, *layers, data=None):
        band = alt.Chart(rows).mark_rect(stroke='#ededed', strokeWidth=0.5).encode(
            y=alt.Y('y0:Q', scale=ys, axis=None), y2='y1', x=alt.value(0), x2=alt.value(width),
            fill=alt.condition(pick, alt.value('#fbe3e0'), alt.value('#ffffff')), tooltip=tips).add_params(pick)
        return alt.layer(band, *layers).properties(
            width=width, height=n * ROW_PX,
            title=alt.Title(title, anchor='start', fontSize=12, fontWeight='normal', color='#555555'))

    text = dict(baseline='middle', fontSize=12)
    on = st.get_option('theme.primaryColor') or '#ff4b4b'       # Streamlit's own ticked box
    box = alt.Chart(rows).mark_rect(cornerRadius=3, strokeWidth=1.2).encode(
        x=alt.value(5), x2=alt.value(21), y=alt.Y('box0:Q', scale=ys, axis=None), y2='box1', tooltip=tips,
        fill=alt.condition(pick, alt.value(on), alt.value('#ffffff')),
        stroke=alt.condition(pick, alt.value(on), alt.value('#9a9a9a')))
    tick = alt.Chart(rows).mark_point(shape=CHECK, filled=False, size=90, strokeWidth=2, color='#ffffff').encode(
        x=alt.value(13), y=y, opacity=alt.condition(pick, alt.value(1.0), alt.value(0.0)), tooltip=tips)
    cols = [column(26, ' ', box, tick),
            column(100, 'Logo', alt.Chart(rows).mark_image(width=92, height=ROW_PX - 10).encode(
                x=alt.value(50), y=y, url='logo:N', tooltip=tips)),
            column(200, GROUP_NAMES[level], alt.Chart(rows).mark_text(align='left', limit=192, **text).encode(
                x=alt.value(4), y=y, text='key:N', tooltip=tips))]
    if level != 'tf' and 'Best matches' in show:
        cols.append(column(140, 'Best matches', alt.Chart(rows).mark_text(align='left', baseline='middle', fontSize=11,
                                                                          color='#666666', limit=132).encode(
            x=alt.value(4), y=y, text='top_tfs:N', tooltip=tips)))
    if 'Clusters' in show:
        cols.append(column(60, 'Clusters', alt.Chart(rows).mark_text(align='right', **text).encode(
            x=alt.value(52), y=y, text='n_clusters:Q', tooltip=tips)))
    if 'Regions' in show:
        cols.append(column(70, 'Regions', alt.Chart(rows).mark_text(align='right', **text).encode(
            x=alt.value(62), y=y, text=alt.Text('regions:Q', format=','), tooltip=tips)))
    top = max(float(t[[f'pct|{s_}' for s_ in sets]].max().max()), 1.0)
    k = len(sets)
    share = pd.DataFrame([{'key': r_.key, 'class': lab(s_), 'pct': float(rows.at[r_.i, f'pct|{s_}']),
                           'b0': r_.i - 0.38 + 0.76 * j / k, 'b1': r_.i - 0.38 + 0.76 * (j + 1) / k - 0.04,
                           'bc': r_.i - 0.38 + 0.76 * (j + 0.5) / k - 0.02, 'zero': 0.0,
                           'regions_class': int(rows.at[r_.i, f'regions|{s_}'])}
                          for r_ in rows[['i', 'key']].itertuples() for j, s_ in enumerate(sets)])
    share['label'] = share['pct'].map(lambda v: f'{v:.0f}%')
    xs = alt.Scale(domain=[0, top * 1.45], nice=False, zero=True)
    cscale = alt.Scale(domain=[lab(s_) for s_ in sets], range=[set_color(s_) for s_ in sets])
    stips = [alt.Tooltip('key:N', title=GROUP_NAMES[level].lower()), alt.Tooltip('class:N'),
             alt.Tooltip('regions_class:Q', title='regions carrying it'), alt.Tooltip('pct:Q', title='% of the class', format='.1f')]
    if 'Share of regions' in show:
        cols.append(column(130, 'Share of regions',
                           alt.Chart(share).mark_rect().encode(x=alt.X('zero:Q', scale=xs, axis=None), x2='pct',
                                                               y=alt.Y('b0:Q', scale=ys, axis=None), y2='b1',
                                                               color=alt.Color('class:N', scale=cscale, legend=None), tooltip=stips),
                           alt.Chart(share).mark_text(align='left', baseline='middle', dx=3, fontSize=10, fontWeight='bold').encode(
                               x=alt.X('pct:Q', scale=xs, axis=None), y=alt.Y('bc:Q', scale=ys, axis=None), text='label:N',
                               color=alt.Color('class:N', scale=cscale, legend=None), tooltip=stips)))
    if expr and 'TF RNA-seq' in show:
        pts = []
        for r_ in rows[['i', 'key']].itertuples():
            d = expr.get(r_.key)
            if d is None or not len(d):
                continue
            d = d.sort_values('log2fc')
            off = np.linspace(-0.3, 0.3, len(d)) if len(d) > 1 else np.zeros(1)
            for (g, v, q, bm), o in zip(d[['gene', 'log2fc', 'padj', 'base_mean']].itertuples(index=False, name=None), off):
                pts.append({'key': r_.key, 'gene': g, 'log2fc': float(v), 'x': float(np.clip(v, -lim, lim)), 'yy': r_.i + o,
                            'padj': float(q), 'base_mean': float(bm) if bm == bm else np.nan,
                            'look': (f'up in {an.label_b}' if v > 0 else f'up in {an.label_a}') if q < 0.05 else 'not significant'})
        pts = pd.DataFrame(pts)
        xs_e = alt.Scale(domain=[-lim * 1.05, lim * 1.05], nice=False, zero=False)
        looks = [f'up in {an.label_b}', f'up in {an.label_a}', 'not significant']
        etips = [alt.Tooltip('gene:N'), alt.Tooltip('log2fc:Q', title=f'log2FC {an.label_b} / {an.label_a}', format='+.2f'),
                 alt.Tooltip('padj:Q', format='.2g'), alt.Tooltip('base_mean:Q', title='mean expression', format=',.0f'),
                 alt.Tooltip('key:N', title=GROUP_NAMES[level].lower())]
        ex, ey = alt.X('x:Q', scale=xs_e, axis=None), alt.Y('yy:Q', scale=ys, axis=None)
        named = (pts[pts['padj'] < 0.05].assign(strength=lambda d: d['log2fc'].abs())       # the 3 strongest named,
                 .sort_values('strength', ascending=False).groupby('key', sort=False).head(NAMED_TFS))  # the rest on hover
        zero = alt.Chart(pd.DataFrame({'x': [0.0], 'y0': [-0.5], 'y1': [n - 0.5]})).mark_rule(color='#9a9a9a').encode(
            x=alt.X('x:Q', scale=xs_e, axis=None), y=alt.Y('y0:Q', scale=ys, axis=None), y2='y1')
        dots = alt.Chart(pts).mark_circle(opacity=1).encode(
            x=ex, y=ey, tooltip=etips,
            color=alt.Color('look:N', scale=alt.Scale(domain=looks, range=[cb, ca, '#c4c4c4']), legend=None),
            size=alt.condition(alt.datum.look == 'not significant', alt.value(22), alt.value(55)))
        names = [alt.Chart(part).mark_text(baseline='middle', fontSize=9, fontStyle='italic', dx=dx, align=align,
                                           angle=angle).encode(       # slanted away from the dot, so close names part
                     x=ex, y=ey, text='gene:N', tooltip=etips,
                     color=alt.Color('look:N', scale=alt.Scale(domain=looks, range=[cb, ca, '#c4c4c4']), legend=None))
                 for part, dx, align, angle in ((named[named['log2fc'] > 0], 5, 'left', 315),     # 0 to 360 degrees,
                                                (named[named['log2fc'] <= 0], -5, 'right', 45))]  # clockwise
        cols.append(column(230, f'TF RNA-seq, log2FC ±{lim:g}', zero, dots, *names))
    if 'log2 ratio' in show and 'log2_ratio' in rows:
        pair = V.differential_sets(an)
        rr = rows.assign(towards=np.where(rows['log2_ratio'] > 0, lab(pair[1]), lab(pair[0])) if pair else '')
        dirs = alt.Scale(domain=[lab(pair[1]), lab(pair[0])], range=[set_color(pair[1]), set_color(pair[0])]) if pair else alt.Undefined
        cols.append(column(80, 'log2 ratio', alt.Chart(rr).mark_text(align='right', **text).encode(
            x=alt.value(72), y=y, text=alt.Text('log2_ratio:Q', format='+.2f'), tooltip=tips,
            color=alt.Color('towards:N', scale=dirs, legend=None))))
    table = pd.DataFrame({GROUP_NAMES[level]: t['key'].to_numpy()})      # what Show data shows, every column
    if level != 'tf':
        table['Best matches'] = t['top_tfs'].to_numpy()
    for c, name in (('n_clusters', 'Clusters'), ('seqlets', 'Seqlets'), ('regions', 'Regions')):
        table[name] = t[c].to_numpy()
    for s_ in sets:
        table[f'{lab(s_)} regions'] = t[f'regions|{s_}'].to_numpy()
        table[f'{lab(s_)} % of regions'] = t[f'pct|{s_}'].round(1).to_numpy()
    if 'log2_ratio' in t:
        table[f'log2 ratio {an.label_b} / {an.label_a}'] = t['log2_ratio'].round(2).to_numpy()
    if expr:
        sig = {k: d[d['padj'] < 0.05].sort_values('log2fc', ascending=False) for k, d in expr.items() if len(d)}
        table[f'TFs, log2FC {an.label_b} / {an.label_a} (padj < 0.05)'] = [
            ', '.join(f'{g} {v:+.2f}' for g, v in zip(sig[k]['gene'], sig[k]['log2fc'])) if k in sig else '' for k in t['key']]
    return alt.hconcat(*cols, spacing=4, data=table).resolve_scale(color='independent').configure_view(
        strokeWidth=0).properties(autosize=alt.AutoSizeParams(type='pad', contains='padding'))


GROUP_ROW_PX = (38, 78)        # a cluster's row in the group chart, at least and at most; between, the rows fill the box
GROUP_W = {'label': 106, 'seqlets': 78, 'contribution': 84, 'genes': 84}     # the group chart's columns, in px


def open_cluster(chart: str, pills: str):
    """A click on a row of the group chart opens that cluster below, as its button would."""
    def go():
        got = st.session_state.get(chart, {}).get('selection', {}).get('cl', [])
        if got:
            st.session_state[pills] = int(got[0]['cluster'])
    return go


def group_chart(g: pd.DataFrame, picked=None):
    """
    The report's cluster figure for one name of the Families list as one chart (view.data.group_report_table): per
    cluster its logo, then per report set its seqlets stronger in each condition (stacked bars, the counts beside
    them), each condition's contribution at them (boxes, whiskers by matplotlib's rule and no fliers, as the figure)
    and, with [expression], the fold changes of its regions' genes (a box; dashed, the set's median). Stronger in B
    first, a dotted line below them. The rows share the Families box's height; each axis reaches the farthest whisker
    with zero and the medians in view. Hover for the numbers; a click on a row selects its cluster ('cl'), as `picked`
    does. The chart's own data is its numbers as a table, for the toolbar's Show data.
    """
    sets, split, ref = g.attrs['sets'], g.attrs['split'], g.attrs['ref']
    genes = 'g_n' in g
    order = list(dict.fromkeys(g['cluster']))
    n = len(order)
    px = int(np.clip((BOX_PX - 150) / n, *GROUP_ROW_PX))
    ys = alt.Scale(domain=[-0.5, n - 0.5], reverse=True, nice=False, zero=False)
    pick = alt.selection_point(fields=['cluster'], on='click', name='cl', clear=False,
                               **({'value': [{'cluster': int(picked)}]} if picked is not None else {}))
    rows = pd.DataFrame({'cluster': order, 'row': range(n)})
    rows = rows.assign(y0=rows['row'] - 0.5, y1=rows['row'] + 0.5, odd=rows['row'] % 2, name=[cluster_label(c) for c in order])
    g = g.assign(name=g['cluster'].map(dict(zip(rows['cluster'], rows['name']))), cls=g['set_name'].map(lab))
    tip0 = [alt.Tooltip('name:N', title='cluster')]
    row_y = alt.Y('row:Q', scale=ys, axis=None)
    axis = dict(tickCount=3, grid=False, labelFontSize=9, labelFlush=True, titleFontSize=9.5, titleFontWeight='normal')

    def panel(width: int, *layers):
        band = alt.Chart(rows).mark_rect().encode(
            y=alt.Y('y0:Q', scale=ys, axis=None), y2='y1', x=alt.value(0), x2=alt.value(width), tooltip=tip0,
            fill=alt.when(pick, empty=False).then(alt.value('#fbe3e0')).when(alt.datum.odd == 1)
            .then(alt.value('#f5f5f5')).otherwise(alt.value('#ffffff'))).add_params(pick)
        line = [alt.Chart(pd.DataFrame({'y': [split - 0.5]})).mark_rule(color='#999999', strokeDash=[2, 2]).encode(
            y=alt.Y('y:Q', scale=ys, axis=None))] if 0 < split < n else []
        return alt.layer(band, *line, *layers).properties(width=width, height=n * px)

    def title(text, sub):
        return alt.Title(text, subtitle=sub, anchor='start', fontSize=11, subtitleFontSize=10, fontWeight='bold',
                         subtitleColor='#555555', offset=6)

    W = GROUP_W
    logos = rows.assign(logo=[logo_uri(config, st.session_state.get('contrast'), c) for c in order])
    cols = [panel(W['label'],
                  alt.Chart(rows).mark_text(align='left', baseline='middle', fontSize=10, lineBreak=' ', limit=42).encode(
                      x=alt.value(2), y=row_y, text='name:N', tooltip=tip0),
                  alt.Chart(logos).mark_image(width=60, height=px - 12).encode(
                      x=alt.value(W['label'] - 31), y=row_y, url='logo:N', tooltip=tip0)
                  ).properties(title=title(' ', ' '))]

    n_eq = g['n_eq'] if 'n_eq' in g else pd.Series(0, index=g.index)      # sites equal in both conditions, grey
    tot = g['n_a'] + n_eq + g['n_b']                       # the counts sit beside the bar, A's above B's: room for them
    room = 1 - (6 + 5.6 * np.maximum(g['n_a'].astype(str).str.len(), g['n_b'].astype(str).str.len())) / W['seqlets']
    xs_n = alt.Scale(domain=[0, float((tot / room).max()) or 1.0], nice=False, zero=True)
    g = g.assign(tot=tot, n_eq=n_eq, b0=g['row'] - 0.3, b1=g['row'] + 0.3, ya=g['row'] - 0.17, yb=g['row'] + 0.17)
    EQUAL = 'equal in both'
    neg, pos = an.directions             # stronger in A / in B, or lowers / raises the one condition
    bars = pd.concat([g.assign(who=neg, x0=0, x1=g['n_a']), g.assign(who=EQUAL, x0=g['n_a'], x1=g['n_a'] + g['n_eq']),
                      g.assign(who=pos, x0=g['n_a'] + g['n_eq'], x1=g['tot'])])
    cscale = alt.Scale(domain=[neg, EQUAL, pos], range=[ca, '#b0b0b0', cb])
    ntips = tip0 + [alt.Tooltip('cls:N', title='set'), alt.Tooltip('n_a:Q', title=neg),
                    alt.Tooltip('n_eq:Q', title=EQUAL), alt.Tooltip('n_b:Q', title=pos)]

    boxes = pd.concat([g.assign(cond=c, yc=g['row'] + off, **{k: g[f'{p}{k}'] for k in ('whislo', 'q1', 'med', 'q3', 'whishi', 'n')})
                       for c, p, off in ((an.label_a, 'a_', -0.17), (an.label_b, 'b_', 0.17))
                       if f'{p}whislo' in g])    # a single-track run has B's boxes only
    boxes = boxes[boxes['n'] > 0].assign(lo=lambda d: d['yc'] - 0.12, hi=lambda d: d['yc'] + 0.12)
    lo, hi = min(0.0, float(boxes['whislo'].min())), max(0.0, float(boxes['whishi'].max()))
    xs_c = alt.Scale(domain=[lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)], nice=False, zero=False)
    btips = tip0 + [alt.Tooltip('cls:N', title='set'), alt.Tooltip('cond:N', title='condition'),
                    alt.Tooltip('n:Q', title='seqlets'), alt.Tooltip('med:Q', title='median', format='.2f'),
                    alt.Tooltip('q1:Q', title='Q1', format='.2f'), alt.Tooltip('q3:Q', title='Q3', format='.2f'),
                    alt.Tooltip('whislo:Q', title='whisker low', format='.2f'),
                    alt.Tooltip('whishi:Q', title='whisker high', format='.2f')]
    if genes:
        gb = g[g['g_n'] > 0].assign(lo=lambda d: d['row'] - 0.22, hi=lambda d: d['row'] + 0.22)
        refs = [v for v in ref.values() if np.isfinite(v)]
        glo = min([0.0, float(gb['g_whislo'].min()) if len(gb) else 0.0] + refs)
        ghi = max([0.0, float(gb['g_whishi'].max()) if len(gb) else 0.0] + refs)
        xs_g = alt.Scale(domain=[glo - 0.05 * (ghi - glo or 1), ghi + 0.05 * (ghi - glo or 1)], nice=False, zero=False)
        gtips = tip0 + [alt.Tooltip('cls:N', title='set'), alt.Tooltip('g_n:Q', title='genes'),
                        alt.Tooltip('g_med:Q', title='median log2FC', format='+.2f'),
                        alt.Tooltip('g_q1:Q', title='Q1', format='+.2f'), alt.Tooltip('g_q3:Q', title='Q3', format='+.2f')]

    for s in sets:
        gs, bs, xs = g[g['set_name'] == s], bars[bars['set_name'] == s], boxes[boxes['set_name'] == s]
        shown = gs[gs['tot'] > 0]
        block = [panel(W['seqlets'],
                       alt.Chart(bs).mark_rect().encode(
                           x=alt.X('x0:Q', scale=xs_n, axis=alt.Axis(title='Seqlets', **axis)), x2='x1',
                           y=alt.Y('b0:Q', scale=ys, axis=None), y2='b1',
                           color=alt.Color('who:N', scale=cscale, legend=None), tooltip=ntips),
                       alt.Chart(shown).mark_text(align='left', baseline='middle', dx=3, fontSize=9, color=ca).encode(
                           x=alt.X('tot:Q', scale=xs_n, axis=None), y=alt.Y('ya:Q', scale=ys, axis=None),
                           text='n_a:Q', tooltip=ntips),
                       alt.Chart(shown).mark_text(align='left', baseline='middle', dx=3, fontSize=9, color=cb).encode(
                           x=alt.X('tot:Q', scale=xs_n, axis=None), y=alt.Y('yb:Q', scale=ys, axis=None),
                           text='n_b:Q', tooltip=ntips)),
                 panel(W['contribution'],
                       alt.Chart(pd.DataFrame({'x': [0.0]})).mark_rule(color='#9a9a9a').encode(
                           x=alt.X('x:Q', scale=xs_c, axis=alt.Axis(title=['Contribution', 'at the seqlet'], **axis))),
                       alt.Chart(xs).mark_rule(color='#555555').encode(
                           x=alt.X('whislo:Q', scale=xs_c, axis=None), x2='whishi', y=alt.Y('yc:Q', scale=ys, axis=None),
                           tooltip=btips),
                       alt.Chart(xs).mark_rect(opacity=0.85).encode(
                           x=alt.X('q1:Q', scale=xs_c, axis=None), x2='q3', y=alt.Y('lo:Q', scale=ys, axis=None), y2='hi',
                           color=alt.Color('cond:N', scale=cscale, legend=None), tooltip=btips),
                       alt.Chart(xs).mark_rule(color='#000000', strokeWidth=1.2).encode(
                           x=alt.X('med:Q', scale=xs_c, axis=None), y=alt.Y('lo:Q', scale=ys, axis=None), y2='hi',
                           tooltip=btips))]
        if genes:
            gg = gb[gb['set_name'] == s]
            block.append(panel(W['genes'],
                               alt.Chart(pd.DataFrame({'x': [0.0]})).mark_rule(color='#9a9a9a').encode(
                                   x=alt.X('x:Q', scale=xs_g, axis=alt.Axis(
                                       title=['Nearby genes', f'log2FC {an.label_b}/{an.label_a}'], **axis))),
                               *([alt.Chart(pd.DataFrame({'x': [ref[s]]})).mark_rule(color='#555555', strokeDash=[4, 3])
                                  .encode(x=alt.X('x:Q', scale=xs_g, axis=None))] if np.isfinite(ref.get(s, np.nan)) else []),
                               alt.Chart(gg).mark_rule(color='#555555').encode(
                                   x=alt.X('g_whislo:Q', scale=xs_g, axis=None), x2='g_whishi', y=row_y, tooltip=gtips),
                               alt.Chart(gg).mark_rect(opacity=0.85, color=TARGET_COLOR).encode(
                                   x=alt.X('g_q1:Q', scale=xs_g, axis=None), x2='g_q3',
                                   y=alt.Y('lo:Q', scale=ys, axis=None), y2='hi', tooltip=gtips),
                               alt.Chart(gg).mark_rule(color='#000000', strokeWidth=1.2).encode(
                                   x=alt.X('g_med:Q', scale=xs_g, axis=None), y=alt.Y('lo:Q', scale=ys, axis=None),
                                   y2='hi', tooltip=gtips)))
        with_seqlet, attributed = g.attrs['header'][s]
        cols.append(alt.hconcat(*block, spacing=6).properties(
            title=title(lab(s), f'{with_seqlet:,} of {attributed:,} regions with a seqlet')))

    table = g.assign(cluster=g['name'], set_name=g['cls'])[['cluster', 'set_name', 'n_a', 'n_eq', 'n_b', 'a_med', 'b_med'] +
                                                           (['g_n', 'g_med'] if genes else [])]
    table = table.rename(columns={'set_name': 'set', 'n_a': f'stronger in {an.label_a}', 'n_eq': EQUAL,
                                  'n_b': f'stronger in {an.label_b}',
                                  'a_med': f'median contribution, {an.label_a}', 'b_med': f'median contribution, {an.label_b}',
                                  'g_n': 'nearby genes', 'g_med': f'median gene log2FC {an.label_b}/{an.label_a}'}).round(3)
    return alt.hconcat(*cols, spacing=10, data=table).resolve_scale(color='independent').configure_view(
        strokeWidth=0).properties(autosize=alt.AutoSizeParams(type='pad', contains='padding'))


def cluster_label(cluster: int) -> str:
    """A cluster as the cluster figure names it: cl<id> and its best JASPAR match."""
    hits = an.hits.get(int(cluster))
    return f"cl{cluster} {hits[0]['tf']}" if hits else f'cl{cluster}'


def cluster_panel(cluster: int):
    """
    One cluster of the Families selection: its consensus above one of its JASPAR matches (the best by default),
    aligned, and the regions carrying it as dots in their class's colour (region_map). Returns the region a click
    picked, or None.
    """
    left, right = st.columns([2, 3])
    with left:
        st.markdown('**Which TF it looks like**')
        hits = V.jaspar_hits(an, cluster).set_index('id')
        mid = None
        if len(hits):
            mid = st.selectbox('JASPAR match', list(hits.index), key=f'hit_{cluster}',
                               format_func=lambda i: f"{hits.loc[i, 'tf']} ({i}), p {hits.loc[i, 'pval']:.0e}")
        with st.spinner(f'Aligning {cluster_label(cluster)} to JASPAR…', show_time=True):
            png, w, _ = rendered('motif_logos', config, cluster, mid, dpi=200, tight=True)
        st.image(png, width=int(w / 2))                  # at its own size, drawn at twice the pixels
        st.caption('Its consensus above the matrix, aligned; the matches as the families step found them, best first.' +
                   (f" [{mid} on JASPAR]({hits.loc[mid, 'url']})" if mid else ' It has no JASPAR match.'))
    with right:
        st.markdown('**The regions that carry it**')
        with st.spinner(f'Finding the regions that carry {cluster_label(cluster)}…', show_time=True):
            regs = V.motif_regions(an, cluster)
            info = V.region_table(an, 'cluster').set_index('coord')
            regs = regs.assign(best=regs['mot_max'].abs(), n=regs['all_seqlets'],
                               motifs=info['motifs'].reindex(regs['coord']).to_numpy(),
                               budget=info['budget'].reindex(regs['coord']).to_numpy(),
                               measured=info['measured'].reindex(regs['coord']).to_numpy())
            partial = V.available_regions(an) is not None
            shown = regs[V.has_tracks(an, regs['coord']).to_numpy()] if partial else regs
        picked = region_map(shown, {}, f'map_{cluster}', 'best', f'Strongest seqlet of cl{cluster}, |contribution|', 'set')
        st.caption(f"{len(regs):,} regions carry it, a dot each in its class's colour. Hover for its motifs, click to "
                   'open it below, wheel to zoom.' + (f' {len(shown):,} have their attributions in this folder.' if partial else ''))
    return picked


def families_page():
    """
    The clusters by subfamily, family or best JASPAR match (view.data.group_table): every name with its clusters and
    regions, most regions first; a row opens the report's cluster figure for its clusters beside the list, then one
    of them its JASPAR evidence and its regions (cluster_panel) across the page, and a region its tracks below.
    """
    if not V.has(an, 'families/cluster_families.csv'):
        st.info('Needs the `families` step.')
        return
    level = st.radio('Clusters by', list(GROUP_NAMES), horizontal=True, key='group_level', format_func=GROUP_NAMES.get)
    t = V.group_table(an, level)
    if t.empty:
        st.info("No seqlet of this contrast in the report's sets.")
        return
    sets, pair = t.attrs['sets'], V.differential_sets(an)
    st.markdown(f"**{len(t)} {GROUP_PLURAL[level]}** over {int(t['n_clusters'].sum())} clusters, most regions first.")
    left, right = st.columns([3, 2])
    expr = V.group_expression(an, level)
    lim = float(np.ceil(max((float(np.abs(d['log2fc']).max()) for d in expr.values() if len(d)), default=1.0))) if expr else 1.0
    with left:
        offer = [c for c in FAMILY_COLUMNS if not (c == 'Best matches' and level == 'tf') and not (c == 'TF RNA-seq' and not expr)
                 and not (c == 'log2 ratio' and 'log2_ratio' not in t)]
        with st.popover('Columns', icon=':material/view_column:', help='The columns of the list'):
            show = frozenset(c for c in offer if st.toggle(c, value=c not in FAMILY_HIDDEN, key=f'fam_col_{c}'))
        with st.spinner(f'Drawing the {GROUP_PLURAL[level]} and their logos…', show_time=True):
            chart = families_chart(t, sets, expr, lim, level, show)
        st.html(LIST_CSS)
        with st.container(height=BOX_PX, key='family_list'):
            st.altair_chart(chart, key=f'groups_{level}', on_select='rerun', selection_mode='row', width='content')
        st.caption(f"Regions: those with a seqlet in one of its clusters, every cluster counted; bars: the share of each "
                   f"class's {t.attrs['denominator']} regions. Logo: its largest cluster. " +
                   (f"TF RNA-seq: its candidate TFs' log2 fold change {an.label_b} / {an.label_a}, named and coloured where "
                    'padj < 0.05; hover a dot for its numbers. ' if expr else '') +
                   'Click a row or its box to see all its clusters; Show data, top right of the list, gives the '
                   'numbers as a table to download.')
    picked = st.session_state.get(f'groups_{level}', {}).get('selection', {}).get('row', [])
    hit = t[t['key'] == picked[0].get('key')] if picked else t.iloc[0:0]
    r = hit.iloc[0] if len(hit) else t.iloc[0]
    with right:
        st.markdown(f"#### {r['key']}")         # its numbers and candidate TFs are on its row of the list
        pills = f"fam_cluster_{level}_{r['key']}"
        with st.spinner(f"Drawing the clusters of {r['key']}…", show_time=True):
            g = V.group_report_table(an, level, r['key'])
        if g.empty:
            st.info("The cluster figure needs each condition's contribution at the seqlets: rerun `seqlets`.")
        else:
            with st.container(height=BOX_PX, key='family_figure'):        # beside the list, as tall
                st.altair_chart(group_chart(g, st.session_state.get(pills)), key=f"group_{level}_{r['key']}",
                                on_select=open_cluster(f"group_{level}_{r['key']}", pills), selection_mode='cl',
                                width='content')
            from diffgrammar import expression as X
            st.caption(f'Per cluster: its seqlets stronger in {an.label_a} and in {an.label_b} (counts beside the bars; grey, '
                       'equal in both: found on a condition alone, no differential) '
                       f"and each condition's contribution at them (box: quartiles and median; whiskers: the farthest "
                       f'seqlet within 1.5 box lengths); stronger in {an.label_b} on average above the dotted line.' +
                       (f' Nearby genes: the RNA-seq log2FC {an.label_b} / {an.label_a} of the genes of the regions where the '
                        f'cluster has a seqlet ({X.describe(an.cfg)}), each gene once; dashed, the median over all the '
                        "set's regions." if an.expression_table is not None else '') +
                       ' Hover for the numbers; click a row to open that cluster below.')
    st.markdown(f"#### One cluster of {r['key']}")
    st.caption('Pick one to see which TF its motif looks like and the regions that carry it; a click on a region opens '
               'its tracks below.')
    cluster = st.pills('Cluster', [int(c) for c in r['clusters']], key=f"fam_cluster_{level}_{r['key']}",
                       format_func=cluster_label, label_visibility='collapsed')     # or a click on the chart's row
    region = cluster_panel(int(cluster)) if cluster is not None else None
    if region is not None:
        st.divider()
        region_panel(region, highlight=int(cluster), scan=True)


# -- co-occurrence, in words --------------------------------------------------------------------
def cooc_method(src: str = 'seqlets') -> str:
    """How co-occurrence within a class is tested (diffgrammar.view.data.pair_stats), in words, for a source of motifs."""
    s = V.cooc_settings(an)
    site = ("both motifs were called as seqlets above the region's cut" if src == 'seqlets' else
            f"a scan finds both motifs' JASPAR matrices in the region at p < {float(s['scan_threshold']):g}")
    return ("Chance: the motif labels shuffled among the sites of regions with the same number of sites, so a motif that "
            f"tends to be alone in its region keeps that. A pair counts when {site}. Tested: pairs expected in at least "
            f"{s['min_expected']:g} region(s); rarer ones are left out before the correction, as they can be neither "
            'depleted nor convincingly enriched. p: two-sided, by permutation of those labels. q: two stages, read the way '
            "the page is (a motif, then its partners). First, whether a motif's partners together depart from chance "
            '(Simes, BH over the motifs); then each partner, within the motifs that pass, at the level the first stage '
            f"leaves (BH; Benjamini and Bogomolov 2014). A pair passes at q ≤ {ALPHA} when either of its motifs' lists "
            'keeps it.')


COOC_LOOK = {'passes': 'Passes', 'does not pass': 'Does not pass', 'motifs not selected': 'Does not pass',
             'not tested': 'Not tested'}


# -- regions: a motif, its partners per class, and example regions aligned on it ----------------------
X_COLOR, P_COLOR = '#F2C14E', '#8EC3EA'      # the chosen motif's site, the partner's site, in the logos
MAP_MAX = 5000                              # dots in a region map: the strongest of a larger pool


def set_color(s: str) -> str:
    """The colour of a region set: its condition's colour when the set is named after it."""
    if s.startswith(an.label_b):
        return cb
    if s.startswith(an.label_a):
        return ca
    return mcolors.to_hex(an.set_colors.get(s, '#888888'))


def region_map(pool: pd.DataFrame, colors: dict, key: str, y_field: str, y_title: str, color_by: str,
               context: pd.DataFrame = None):
    """
    One dot per region of `pool` (a cluster's regions on the Families page): x the signed predicted difference, y `y_field`, colour by class
    ('set') or by a motif key column through `colors`. Hover for details, click to open, wheel to zoom. Returns the
    clicked region's coordinate, or None.
    """
    d = pool.sort_values('best', ascending=False).head(MAP_MAX).copy()
    d['color'] = d['set_name'].map(set_color) if color_by == 'set' else d[color_by].map(lambda k: colors.get(k, '#d0d0d0'))
    tips = [alt.Tooltip('coord:N', title='region'), alt.Tooltip('set_name:N', title='set'),
            alt.Tooltip('motifs:N', title='motifs'),
            alt.Tooltip('budget:Q', title=f'predicted {an.label_b} − {an.label_a}', format='.3f'),
            alt.Tooltip('best:Q', title='strongest seqlet', format='.3f'), alt.Tooltip('n:Q', title='seqlets')]
    if 'measured' in d and d['measured'].notna().any():
        tips.append(alt.Tooltip('measured:Q', title='measured difference', format='.3g'))
    pick = alt.selection_point(fields=['coord'], name='pick', on='click')
    x = alt.X('budget:Q', title=f'Predicted {an.label_b} − {an.label_a} (the seqlet budget)')
    y = alt.Y(f'{y_field}:Q', title=y_title)
    layers = []
    if context is not None and len(context):
        ctx = context.sort_values('best', ascending=False).head(MAP_MAX)
        layers.append(alt.Chart(ctx).mark_circle(size=12, color='#d9d9d9')
                      .encode(x=x, y=y, tooltip=[alt.Tooltip('coord:N', title='region, not on this path'),
                                                 alt.Tooltip('motifs:N', title='motifs')]))
    layers.append(alt.Chart(d).mark_circle(size=44, stroke='black', strokeWidth=0.4)
                  .encode(x=x, y=y, color=alt.Color('color:N', scale=None, legend=None),
                          opacity=alt.condition(pick, alt.value(1.0), alt.value(0.8)), tooltip=tips)
                  .add_params(pick))
    st.altair_chart(alt.layer(*layers).interactive().properties(height=360), key=key, on_select='rerun',
                    selection_mode='pick', width='stretch')
    sel = st.session_state.get(key, {}).get('selection', {}).get('pick', [])
    return sel[0]['coord'] if sel else None


# -- from a gene back to its regions ------------------------------------------------------------
def gene_elements_panel(coord: str):
    """
    A gene run's region is the gene itself: its seqlets as elements along the locus, each with its contribution to the
    gene's predicted change, which the contributions together add up to.
    """
    with st.spinner('Placing the elements of this gene', show_time=True):
        el, info = V.gene_elements(an, coord)
    row = V.gene_expression(an, info['gene'])
    meas = (f"; measured log2FC {float(row['log2fc']):+.2f}" if row is not None and pd.notna(row['log2fc']) else '')
    if el.empty:
        st.markdown(f"**{info['gene']}**: no seqlet in its window{meas}.")
        return
    big = el.loc[el['effect'].abs().idxmax()]
    where = f"{big['kb']:+.1f} kb" + (' from the TSS' if info['relative_to_tss'] else ' into the window')
    st.markdown(f"**{info['gene']}**: its {info['n']} elements carry **{info['share']:.0%}** of the predicted "
                f"{an.label_b} − {an.label_a} change ({info['total']:+.3g}){meas}. Largest: {big['motif']} at {where}, "
                f"{'repressing' if big['repressive'] else 'activating'} more in "
                f"{an.label_b if big['effect'] > 0 else an.label_a} ({big['contribution']:+.3g} of the change).")
    d = el.assign(colour=np.where(el['effect'] > 0, cb, ca), share=el['contribution'] / info['total'],
                  role=np.where(el['repressive'], 'represses', 'activates'), fill=np.where(el['repressive'], 0.0, 1.0))
    x = alt.X('kb:Q', title='Element centre − TSS (kb, in the gene\'s direction)' if info['relative_to_tss']
              else 'Element centre (kb into the window)')
    y = alt.Y('effect:Q', title=f'Contribution, {an.label_b} ↑ {an.label_a} ↓')
    tips = [alt.Tooltip('motif:N'), alt.Tooltip('kb:Q', title='kb', format='+.1f'), alt.Tooltip('role:N', title='on average it'),
            alt.Tooltip('a:Q', title=an.label_a, format='+.3g'), alt.Tooltip('b:Q', title=an.label_b, format='+.3g'),
            alt.Tooltip('contribution:Q', title=f'part of the {an.label_b} − {an.label_a} change', format='+.3g'),
            alt.Tooltip('share:Q', title='share of the predicted change', format='+.1%')]
    stems = alt.Chart(d).mark_rule(strokeWidth=1.2).encode(x=x, y=y, y2=alt.datum(0),
                                                           color=alt.Color('colour:N', scale=None, legend=None))
    heads = alt.Chart(d).mark_point(filled=True, size=44, strokeWidth=1.4).encode(
        x=x, y='effect:Q', color=alt.Color('colour:N', scale=None, legend=None),
        fillOpacity=alt.FillOpacity('fill:Q', scale=None, legend=None), tooltip=tips)
    layers = [alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color='#888').encode(y='y:Q'), stems, heads]
    if info['relative_to_tss']:
        layers.insert(0, alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color='#444', strokeDash=[4, 3]).encode(x='x:Q'))
    st.altair_chart(alt.layer(*layers).interactive().properties(height=240), width='stretch')
    st.caption(f"Each stem one seqlet of the gene, its contributions summed over its span: up where it acts more strongly "
               f"in {an.label_b}, down where more in {an.label_a}, by size and whatever its sign. Hollow: it represses on "
               f"average, so acting more in {an.label_a} raises {an.label_b} over {an.label_a}. Hover for its sum in each "
               "condition and its part of the predicted change; all contributions, seqlets or not, add up to the change, so "
               "together the seqlets can carry more than all of it when the rest of the window pushes the other way." +
               ('' if info['relative_to_tss'] else
                ' Set [run] tss_position (the input position of the TSS; Decima: 163840) to place them relative to the TSS.'))


def stacked_logos(items):
    """Logo images one above the other in one frame that scrolls sideways, so windows of one width stay aligned;
    items: ('heading', None, 0, 0) for a group heading, or (title, png, width, height)."""
    html, height = [], 10
    for title, png, w, h in items:
        if png is None:
            html.append(f'<div style="font:bold 13px sans-serif;color:#222;margin:14px 0 2px 4px">{title}</div>')
            height += 30
        else:
            html.append(f'<div style="font:12px sans-serif;color:#444;margin:6px 0 2px 4px">{title}</div>'
                        f'<img src="data:image/png;base64,{base64.b64encode(png).decode()}" width="{w}" height="{h}" style="display:block">')
            height += h + 24
    st.iframe('<body style="margin:0">' + ''.join(html) + '</body>', height=height)


# -- the co-occurrence overview: which pairs differ between the classes, and within each class ------------
ALPHA = float(V.cooc_settings(an)['alpha'])          # the [cooccurrence] level, at which pair_stats ran its two stages
LESS_C, CHANCE_C, BOTH_C, UNTESTED_C = '#6baed6', '#cccccc', '#525252', '#e8e8e8'


def pair_name(a_label: str, b_label: str) -> str:
    return f'{a_label} & {b_label}'


def chart_keys(level: str) -> dict:
    """The charts' keys by chart. `ov_rev` grows after each pick, so the charts come back with no selection and any
    next click, also on the same pair, is new."""
    rev = st.session_state.get('ov_rev', 0)
    return {**{f'obs|{s_}': f'ov_obs_{level}_{s_}_{rev}' for s_ in an.sets}, 'pairing': f'ov_pairing_{level}_{rev}'}


def partner_key(level: str, x: str) -> str:
    """The key of the partner picker of motif x in the pair panel."""
    return f'partner_{level}_{x}'


def apply_pair(level: str, a: str, b: str, set_name=None):
    """
    Open a pair in the panel below: its motif becomes the more used of the two and the other its partner, with the
    examples in the given class when the pair has regions there (else where it has most, else both classes; set_name
    'both', from a comparison of the classes, always both). A pair that shares no region opens too, as its 2x2 tables
    say how rarely the two meet; a == b opens the motif with a second site of its own.
    """
    tot = V.motif_usage(an, level).groupby('key')['regions'].sum()
    if a not in tot.index or b not in tot.index:
        return
    x, partner = (a, b) if tot[a] >= tot[b] else (b, a)
    pc = V.pair_counts(an, level)
    rows = pc[(pc['a'] == min(a, b)) & (pc['b'] == max(a, b))] if a != b else pc.iloc[0:0]
    st.session_state['x_key'] = x
    st.session_state[partner_key(level, x)] = partner
    st.session_state['forced_partner'] = (x, partner)
    by_set = rows.set_index('set_name')['shared'] if len(rows) else pd.Series(dtype=int)
    if set_name != 'both' and set_name in by_set.index:
        cls = set_name
    elif set_name != 'both' and len(by_set):
        cls = by_set.idxmax()
    else:
        cls = 'both'
    st.session_state['examples_class'] = cls
    st.session_state['picked_pair'] = {'x': x, 'partner': partner, 'set': None if cls == 'both' else cls,
                                       'other': b if x == a else a}


def passing_key(level: str) -> str:
    """The key of the list of passing pairs, renewed with the charts so a picked row is used once."""
    return f"ov_sig_{level}_{st.session_state.get('ov_rev', 0)}"


def differing_key(level: str) -> str:
    """The key of the list of pairs that differ between the classes, renewed like passing_key."""
    return f"ov_dsig_{level}_{st.session_state.get('ov_rev', 0)}"


SOURCE_NAMES = {'seqlets': 'Seqlets (the attributions)', 'scan': 'Scanning (JASPAR matrices)'}


def motif_source(level: str = 'subfamily') -> str:
    """The page's source of motifs ("Motifs from"); a scan uses JASPAR matrices for subfamilies, a cluster's own for clusters."""
    return st.session_state.get('motif_source', 'seqlets')


def differing_pairs(level: str) -> pd.DataFrame:
    """The rows of pair_differential that pass (q <= ALPHA), in its order: the list the page shows."""
    d = V.pair_differential(an, level, motif_source(level))
    return d[d['q'] <= ALPHA].reset_index(drop=True) if len(d) else d


def regression_key() -> str:
    """The key of the list of pairs from the pair-regression step, renewed like passing_key."""
    return f"ov_rsig_{st.session_state.get('ov_rev', 0)}"


def regression_sources() -> list:
    """The sources of motifs the run has the pair regression from, scanning first (it covers every region)."""
    return [s_ for s_ in ('scan', 'seqlets') if len(V.pair_regression(an, s_))]


def regression_source() -> str:
    """The source the Pair effects page reads the pair regression from: its own choice, else the first the run has."""
    has = regression_sources()
    s = st.session_state.get('regression_source')
    return s if s in has else (has[0] if has else 'scan')


def regression_pairs(src: str) -> pd.DataFrame:
    """The rows of the pair-regression step that pass (q <= its alpha), in its order: the list the page shows."""
    d = V.pair_regression(an, src)
    return d[d['q'] <= float(d.attrs.get('alpha', 0.05))].reset_index(drop=True) if len(d) else d


def take_regression_pick():
    """
    A row of the pair regression's list (Pair effects page) opens the pair on the Co-occurrence page, at the subfamily
    level, the level the step names motifs at. Runs before the page picker is drawn, as it changes the page.
    """
    rows = st.session_state.get(regression_key(), {}).get('selection', {}).get('rows', [])
    if not rows:
        return
    t = regression_pairs(regression_source())
    if rows[0] < len(t):
        r = t.iloc[rows[0]]
        st.session_state['level'] = 'subfamily'
        apply_pair('subfamily', r['a'], r['b'], 'both')
        st.session_state['ov_rev'] = st.session_state.get('ov_rev', 0) + 1
        st.session_state['page'] = 'Co-occurrence'


def take_picks(level: str):
    """
    Apply a click on a chart or a row of a list of pairs: the pair opens in the panel below (apply_pair). The charts
    and lists are then renewed, so a pick is used once.
    """
    src = motif_source(level)
    picked = None
    for key, table, cls in ((differing_key(level), lambda: differing_pairs(level), lambda r: 'both'),
                            (passing_key(level), lambda: V.significant_pairs(an, level, src), lambda r: r['set_name'])):
        rows = st.session_state.get(key, {}).get('selection', {}).get('rows', [])
        if rows:
            t = table()
            if rows[0] < len(t):
                r = t.iloc[rows[0]]
                picked = (r['a'], r['b'], cls(r))
                break
    if picked is None:
        for key in chart_keys(level).values():
            sel = st.session_state.get(key, {}).get('selection', {}).get('pick', [])
            if sel and sel[0].get('a') and sel[0].get('b'):
                picked = (sel[0]['a'], sel[0]['b'], sel[0].get('set_name'))
                break
    if picked:
        apply_pair(level, *picked)
        st.session_state['ov_rev'] = st.session_state.get('ov_rev', 0) + 1
        labels = V.motif_labels(an, level).drop_duplicates('key').set_index('key')['label']
        st.toast(f'{pair_name(labels.get(picked[0], picked[0]), labels.get(picked[1], picked[1]))}: opened under '
                 '"One pair", below.')


def _tips(d_cols):
    return [alt.Tooltip('pair:N', title='pair'), alt.Tooltip('set:N', title='class'),
            alt.Tooltip('shared:Q', title='regions with both'),
            alt.Tooltip('expected:Q', title='expected by chance', format='.1f'),
            alt.Tooltip('log2_ratio:Q', title='log2 observed / expected', format='.2f'),
            alt.Tooltip('look:N', title='test'), alt.Tooltip('p:Q', title='p (permutation)', format='.2g'),
            alt.Tooltip('by_chance:Q', title='pairs as extreme by chance alone', format='.1f'),
            alt.Tooltip('q:Q', title='q (two stages)', format='.2g'),
            alt.Tooltip('median_gap:Q', title='median gap between the sites (bp)', format='.0f'),
            alt.Tooltip('repeat_share:Q', title='regions with both sites in repeats', format='.0%')]


def _labels_layer(rows: pd.DataFrame, x: str, y: str, X: dict, Y: dict, right_of: float):
    """Pair names next to their dots: to the right in the left part of the plot, to the left near its right edge."""
    left = rows[rows[x] <= right_of]
    right = rows[rows[x] > right_of]
    layers = []
    for part, align, dx in ((left, 'left', 7), (right, 'right', -7)):
        if len(part):
            layers.append(alt.Chart(part).mark_text(align=align, dx=dx, dy=-5, fontSize=11).encode(
                x=alt.X(f'{x}:Q', **X), y=alt.Y(f'{y}:Q', **Y), text='pair:N'))
    return layers


def obs_exp_chart(d: pd.DataFrame, s: str):
    """One class: every pair at its expected (x) against its observed (y) number of regions; the dashed line is chance."""
    top = max(float(d['expected'].max()), float(d['shared'].max()), 1.0) * 1.08
    sc = alt.Scale(type='symlog', domain=[0, top], nice=False)
    X = dict(scale=sc, title='Expected by chance (regions)')
    Y = dict(scale=sc, title='Regions with both')
    passes = d['status'] == 'passes'
    status = np.select([~d['tested'].astype(bool), passes & (d['shared'] > d['expected']), passes],
                       ['Not tested', 'More often than chance', 'Less often than chance'], 'As chance')
    rep = d['repeat_share'].fillna(0) >= 0.5
    d = d.assign(status=status, look=d['status'].map(COOC_LOOK),
                 pair=[pair_name(x, y) + (' (repeats)' if r else '') for x, y, r in zip(d['a_label'], d['b_label'], rep)],
                 set=lab(s), set_name=s, close=d['median_gap'] <= V.GAP_ADJACENT)
    domain = ['More often than chance', 'Less often than chance', 'As chance', 'Not tested']
    pick = alt.selection_point(fields=['a', 'b', 'set_name'], name='pick', on='click')
    diag = alt.Chart(pd.DataFrame({'v': [0.0, top]})).mark_line(color='#888888', strokeDash=[4, 3]).encode(
        x=alt.X('v:Q', **X), y=alt.Y('v:Q', **Y))
    pts = alt.Chart(d).mark_point(filled=True, stroke='black', strokeWidth=0.3).encode(
        x=alt.X('expected:Q', **X), y=alt.Y('shared:Q', **Y),
        color=alt.Color('status:N', title=None, scale=alt.Scale(domain=domain, range=[set_color(s), LESS_C, CHANCE_C, UNTESTED_C]),
                        legend=alt.Legend(orient='bottom')),
        shape=alt.Shape('close:N', scale=alt.Scale(domain=[True, False], range=['diamond', 'circle']), legend=None),
        size=alt.condition((alt.datum.status == 'As chance') | (alt.datum.status == 'Not tested'), alt.value(28), alt.value(80)),
        opacity=alt.condition(pick, alt.value(1.0), alt.value(0.8)), tooltip=_tips(d)).add_params(pick)
    rows = d[~d['status'].isin(['As chance', 'Not tested'])].assign(dev=lambda t: t['log2_ratio'].abs()).nlargest(6, 'dev')
    return (alt.layer(diag, pts, *_labels_layer(rows, 'expected', 'shared', X, Y, top / 4))
            .properties(title=lab(s), height=300).configure_axis(grid=False).configure_view(strokeWidth=0))


def more_in(s: str) -> str:
    return f'More together in {lab(s)}'


def differential_points(d: pd.DataFrame, A: str, B: str) -> pd.DataFrame:
    """The compared pairs of pair_differential under the short names the charts use; set_name 'both' for apply_pair."""
    t = d[d['tested']]
    return pd.DataFrame({
        'a': t['a'], 'b': t['b'], 'set_name': 'both', 'pair': [pair_name(x, y) for x, y in zip(t['a_label'], t['b_label'])],
        'category': np.where(t['prefers'] == B, more_in(B), np.where(t['prefers'] == A, more_in(A), 'No difference')),
        'diff': t['diff'], 'nlp': -np.log10(np.clip(t['p'].to_numpy(float), 1e-300, 1.0)), 'p': t['p'], 'q': t['q'],
        'pa': t[f'log2_or|{A}'], 'pb': t[f'log2_or|{B}'], 'sa': t[f'shared|{A}'], 'sb': t[f'shared|{B}'],
        'ra': t[f'n_regions|{A}'], 'rb': t[f'n_regions|{B}']}).reset_index(drop=True)


def _differential_tips(A: str, B: str) -> list:
    return [alt.Tooltip('pair:N', title='pair'),
            alt.Tooltip('sb:Q', title=f'{lab(B)}: regions with both'), alt.Tooltip('rb:Q', title=f'{lab(B)}: regions'),
            alt.Tooltip('sa:Q', title=f'{lab(A)}: regions with both'), alt.Tooltip('ra:Q', title=f'{lab(A)}: regions'),
            alt.Tooltip('pb:Q', title=f'{lab(B)}: log2 odds ratio', format='+.2f'),
            alt.Tooltip('pa:Q', title=f'{lab(A)}: log2 odds ratio', format='+.2f'),
            alt.Tooltip('diff:Q', title=f'difference, {lab(B)} − {lab(A)}', format='+.2f'),
            alt.Tooltip('p:Q', title='p (Woolf)', format='.2g'), alt.Tooltip('q:Q', title='q (BH)', format='.2g')]


def _spread_labels(rows: pd.DataFrame, x: str, y: str, X: dict, Y: dict, right_of: float, span: float, height: int):
    """
    Pair names next to their dots (to the right in the left part of the plot, to the left past `right_of`), each a
    line lower than the one above it where they would overlap, with a thin line back to a moved dot and a white halo
    over the other dots. span: the y axis range, height: its pixels.
    """
    if rows.empty:
        return []
    step = 15 / height * span
    rows = rows.sort_values(y, ascending=False).copy()
    at, last = [], None
    for v in rows[y]:
        last = v if last is None else min(v, last - step)
        at.append(last)
    rows['label_y'] = at
    layers = [alt.Chart(rows).mark_rule(color='#9e9e9e', strokeWidth=0.6).encode(
        x=alt.X(f'{x}:Q', **X), y=alt.Y(f'{y}:Q', **Y), y2='label_y:Q')]
    for part, align, dx in ((rows[rows[x] <= right_of], 'left', 7), (rows[rows[x] > right_of], 'right', -7)):
        if len(part):
            enc = dict(x=alt.X(f'{x}:Q', **X), y=alt.Y('label_y:Q', **Y), text='pair:N')
            layers += [alt.Chart(part).mark_text(align=align, baseline='middle', dx=dx, fontSize=11, stroke='white',
                                                 strokeWidth=3, strokeOpacity=0.9).encode(**enc),
                       alt.Chart(part).mark_text(align=align, baseline='middle', dx=dx, fontSize=11).encode(**enc)]
    return layers


def _differential_marks(pts: pd.DataFrame, A: str, B: str, x: str, y: str, X: dict, Y: dict):
    """The pairs as dots coloured by the class they are more together in (grey: no difference), the clicked one opened."""
    domain = [more_in(B), more_in(A), 'No difference']
    pick = alt.selection_point(fields=['a', 'b', 'set_name'], name='pick', on='click')
    return alt.Chart(pts).mark_circle(stroke='black', strokeWidth=0.3).encode(
        x=alt.X(f'{x}:Q', **X), y=alt.Y(f'{y}:Q', **Y),
        color=alt.Color('category:N', title=None, legend=alt.Legend(orient='bottom'),
                        scale=alt.Scale(domain=domain, range=[set_color(B), set_color(A), CHANCE_C])),
        size=alt.condition(alt.datum.category == 'No difference', alt.value(30), alt.value(90)),
        order=alt.Order('nlp:Q'), opacity=alt.condition(pick, alt.value(1.0), alt.value(0.85)),
        tooltip=_differential_tips(A, B)).add_params(pick)


def pairing_chart(pts: pd.DataFrame, A: str, B: str):
    """The compared pairs in each class against chance, A (x) against B (y); on the dashed diagonal, the same in both."""
    lim = max(1.0, float(np.nanmax(np.abs(pts[['pa', 'pb']].to_numpy(float))))) * 1.12
    sc = alt.Scale(domain=[-lim, lim], nice=False)
    X = dict(scale=sc, title=f'{lab(A)}: log2 odds ratio')
    Y = dict(scale=sc, title=f'{lab(B)}: log2 odds ratio')
    zero = pd.DataFrame({'v': [0.0]})
    layers = [alt.Chart(zero).mark_rule(color='#d9d9d9').encode(x=alt.X('v:Q', **X)),
              alt.Chart(zero).mark_rule(color='#d9d9d9').encode(y=alt.Y('v:Q', **Y)),
              alt.Chart(pd.DataFrame({'v': [-lim, lim]})).mark_line(color='#888888', strokeDash=[4, 3]).encode(
                  x=alt.X('v:Q', **X), y=alt.Y('v:Q', **Y)),
              _differential_marks(pts, A, B, 'pa', 'pb', X, Y)]
    named = pts[pts['category'] != 'No difference'].nlargest(8, 'nlp')
    return (alt.layer(*layers, *_spread_labels(named, 'pa', 'pb', X, Y, lim / 3, 2 * lim, 340))
            .properties(title='Each class against chance', height=340)
            .configure_axis(grid=False).configure_view(strokeWidth=0))


def contingency_view(level: str, x: str, y: str):
    """The picked pair's 2x2 table per class, read from motif x: of the regions with x and of those without it, the share carrying y."""
    ct = V.pair_contingency(an, level, x, y, motif_source(level))
    if ct.empty:
        return
    labels = V.motif_labels(an, level).drop_duplicates('key').set_index('key')['label']
    xl, yl = labels.get(x, x), labels.get(y, y)
    rows = []
    for r in ct.itertuples():
        for grp, k, n in ((f'with {xl}', r.both, r.both + r.x_only), (f'without {xl}', r.y_only, r.y_only + r.neither)):
            rows.append({'set': lab(r.set_name), 'set_name': r.set_name, 'row': f'{lab(r.set_name)}, {grp}', 'has_x': grp.startswith('with '),
                         'pct': 100 * k / n if n else np.nan, 'text': f'{int(k)} of {int(n)}'})
    d = pd.DataFrame(rows)
    order = d['row'].tolist()
    sets_ = [lab(s) for s in d['set_name'].unique()]
    yax = alt.Y('row:N', sort=order, title=None, axis=alt.Axis(labelLimit=260))
    xt = f'Regions also carrying {yl} (%)'
    tips = [alt.Tooltip('row:N', title='regions'), alt.Tooltip('text:N', title=f'carrying {yl}'), alt.Tooltip('pct:Q', title='%', format='.1f')]
    bars = alt.Chart(d).mark_bar().encode(
        y=yax, x=alt.X('pct:Q', title=xt),
        color=alt.Color('set:N', title=None, legend=None, scale=alt.Scale(domain=sets_, range=[set_color(s) for s in d['set_name'].unique()])),
        opacity=alt.condition(alt.datum.has_x, alt.value(0.95), alt.value(0.45)), tooltip=tips)
    text = alt.Chart(d).mark_text(align='left', dx=6, fontSize=10, color='#444444').encode(
        y=yax, x=alt.X('pct:Q', title=xt), text='text:N')
    left, right = st.columns([3, 2])
    with left:
        st.altair_chart((bars + text).properties(height=34 * len(d)), width='stretch')
        st.caption(f'Of the regions of each class with {xl}, and of those without it, the share that also carry {yl}. The odds '
                   'ratio compares the two bars of a class; the test above asks whether it is the same in both classes.')
    with right:
        st.dataframe(ct.assign(set_name=ct['set_name'].map(lab))[['set_name', 'both', 'x_only', 'y_only', 'neither', 'log2_or']],
                     hide_index=True, column_config={
                         'set_name': 'Class', 'both': 'Both', 'x_only': f'{xl} only', 'y_only': f'{yl} only', 'neither': 'Neither',
                         'log2_or': st.column_config.NumberColumn('log2 odds ratio', format='%+.2f')})


def differential_summary(d: pd.DataFrame, hits: pd.DataFrame, A: str, B: str) -> str:
    """What the comparison of the classes found, in words: how many pairs differ, the motifs they share, what was left out."""
    t = d[d['tested']]
    n_t = len(t)
    if hits.empty:
        text = (f'**No pair differs** between {lab(B)} and {lab(A)} at q ≤ {ALPHA:g}, of the {n_t} pairs compared. '
                f'{int((t["p"] < 0.05).sum())} have p < 0.05, where noise alone would give about {0.05 * n_t:.0f}.')
    else:
        n_b, n_a = int((hits['prefers'] == B).sum()), int((hits['prefers'] == A).sum())
        text = (f'**{len(hits)} of the {n_t} pairs compared differ** at q ≤ {ALPHA:g}: {n_b} more together in {lab(B)}, '
                f'{n_a} in {lab(A)}.')
        hubs = pd.Series(list(hits['a_label']) + list(hits['b_label'])).value_counts()
        hubs = hubs[hubs > 1]
        if len(hubs):
            text += (' Pairs that share a motif are not separate findings: ' +
                     ', '.join(f'{k} is in {v}' for k, v in hubs.items()) + '.')
    return text + (f' {len(d) - n_t} more pairs have both motifs in both classes but are too rare in one to compare '
                   f'(a cell of its 2×2 table expected below {d.attrs["min_expected"]:g} regions).')


def motifs_per_region(level: str, src: str) -> dict:
    """Per class, how many motifs a region of its 2x2 tables carries on average (a region with none counts as 0)."""
    sites, n = V.motif_sites(an, level, src), V.class_regions(an)
    if sites.empty or not n:
        return {}
    per = sites.groupby(['set_name', 'coord'])['key'].nunique().groupby('set_name').sum()
    return {s_: float(per.get(s_, 0)) / n[s_] for s_ in n if n[s_]}


def differential_section(level: str, keys_now: dict, src: str) -> bool:
    """
    For two classes, which pairs differ between them (pair_differential): in words, every compared pair as a volcano and
    in each class against chance, then the pairs that differ in one list; how it is tested folded away. A row or a click
    opens the pair below (take_picks). False when the run has no two classes to compare.
    """
    d = V.pair_differential(an, level, src)
    if d.empty:
        return False
    A, B = d.attrs['sets']
    t, hits = d[d['tested']], differing_pairs(level)
    st.markdown(f'#### Which pairs differ between {lab(B)} and {lab(A)}')
    st.markdown(differential_summary(d, hits, A, B))
    busy = motifs_per_region(level, src)
    if A in busy and B in busy:
        st.caption(f'A {lab(B)} region carries {busy[B]:.2f} motifs on average, a {lab(A)} region {busy[A]:.2f}. Odds ratios '
                   'grow with the motifs a region holds, so read a difference against that (How this is tested, below).')
    if t.empty:
        st.info('No pair has both motifs common enough in both classes to compare.')
        return True
    left, right = st.columns([3, 2])
    with left:
        show(figure('differential_volcano', config, level, (set_color(A), set_color(B)), src))
        st.caption(f'Each dot is one of the {len(t)} pairs compared: how much larger its odds ratio is in {lab(B)} than in '
                   f'{lab(A)} (x), and how surely (y).')
    with right:
        st.altair_chart(pairing_chart(differential_points(d, A, B), A, B), key=keys_now['pairing'], on_select='rerun',
                        selection_mode='pick', width='stretch')
        st.caption(f'The same pairs, each class against chance: on the dashed diagonal the odds ratio is the same in both, '
                   f'above it larger in {lab(B)}. Hover for the counts, click to open the pair below.')
    if len(hits):
        view = hits.assign(pair=[pair_name(x, y) for x, y in zip(hits['a_label'], hits['b_label'])],
                           more=hits['prefers'].map(lab))
        cols_ = ['pair', 'more', f'shared|{B}', f'n_regions|{B}', f'shared|{A}', f'n_regions|{A}', f'log2_or|{B}',
                 f'log2_or|{A}', 'diff', 'p', 'q']
        cfg = {'pair': 'Pair', 'more': 'More together in', 'diff': st.column_config.NumberColumn('Difference', format='%+.2f'),
               'p': st.column_config.NumberColumn('p (Woolf)', format='%.1e'), 'q': st.column_config.NumberColumn('q', format='%.2g')}
        for s_ in (B, A):
            cfg.update({f'shared|{s_}': f'{lab(s_)}: with both', f'n_regions|{s_}': f'{lab(s_)}: regions',
                        f'log2_or|{s_}': st.column_config.NumberColumn(f'{lab(s_)}: log2 odds ratio', format='%+.2f')})
        st.dataframe(view[cols_], key=differing_key(level), on_select='rerun', selection_mode='single-row', hide_index=True,
                     height=min(400, 38 + 35 * len(view)), column_config=cfg)
        st.caption(f'The pairs that differ, by p. Difference: {lab(B)} minus {lab(A)}, in log2 odds ratio. Select a row to '
                   'open the pair below.')
    with st.expander('How this is tested'):
        st.markdown("Each class's regions as a 2×2 table per pair of motifs: with both, with one only, with neither" +
                    (', where every attributed region counts, also one where no motif was found' if d.attrs.get('all_regions') else '') +
                    '. Its odds ratio is the odds that a region with one motif carries the other, over the odds for a region '
                    'without it (0.5 added to every cell). A pair differs when its odds ratio differs between the two tables: '
                    "Woolf's test, BH over the pairs compared, those whose every cell is expected to hold at least "
                    f"{d.attrs['min_expected']:g} regions in both classes.\n\n"
                    'Two limits. An odds ratio of regions also follows how many motifs a region holds: regions with more '
                    'motifs hold more pairs, so classes that differ in that differ in their odds ratios without any pairing '
                    '(on simulated runs without pairing, 42 to 56% of the pairs compared had p < 0.05 when the classes '
                    'differed in it, 4 to 5% when they matched). And the classes were chosen by the differential the motifs '
                    'drive, so two motifs that each already make a region one class cannot show more of it together. The '
                    'pair regression (Pair effects page) has neither limit.')
    return True


def within_section(level: str, ps: pd.DataFrame, sets: list, min_shared: int, keys_now: dict, src: str):
    """
    Each class on its own (pair_stats): what the test found, one line per class; every pair's observed against expected
    regions, one chart per class; the pairs that pass in one list; how it is tested, with the spread of its p-values
    against noise alone, folded away. A click or a row opens the pair below (take_picks).
    """
    st.markdown('#### Which motifs are used together, within each class')
    sm = V.cooc_summary(an, level, source=src).set_index('set_name')
    lines = [f'**{lab(s_)}**: ' + (f'{int(sm.loc[s_, "n_pass"])} pair passes' if int(sm.loc[s_, 'n_pass']) == 1 else
                                   f'{int(sm.loc[s_, "n_pass"])} pairs pass' if int(sm.loc[s_, 'n_pass']) else 'no pair passes') +
             f' of {int(sm.loc[s_, "n_tested"]):,} tested' for s_ in sets if s_ in sm.index]
    st.markdown('; '.join(lines) + f' (motifs from {SOURCE_NAMES[src].lower()}).')
    cols = st.columns(len(sets)) if len(sets) <= 3 else [st.container() for _ in sets]
    for col, s_ in zip(cols, sets):
        d = ps[(ps['set_name'] == s_) & ((ps['shared'] >= min_shared) | (ps['expected'] >= min_shared))]
        with col:
            if d.empty:
                st.caption(f'{lab(s_)}: no pair shares, or is expected to share, {min_shared} regions or more.')
            else:
                st.altair_chart(obs_exp_chart(d, s_), key=keys_now[f'obs|{s_}'], on_select='rerun',
                                selection_mode='pick', width='stretch')
    st.caption('Each dot is a pair of motifs in one class: above the dashed line, more regions carry both than chance '
               f'predicts. Click one to open it below. Shown: pairs sharing or expected to share at least {min_shared} '
               f'regions. Diamonds: in the median region the two sites are at most {V.GAP_ADJACENT} bp apart, which may '
               'be one composite or extended site split in two rather than two motifs.' +
               (" '(repeats)': in most regions with both, both sites lie in soft-masked repeats, so the pair may be one "
                'repeat element copied around the genome.' if ps['repeat_share'].notna().any() else ''))
    sig = V.significant_pairs(an, level, src)
    if len(sig):
        view = sig.assign(set=sig['set_name'].map(lab), pair=[pair_name(x, y) for x, y in zip(sig['a_label'], sig['b_label'])])
        st.dataframe(view[['set', 'pair', 'shared', 'expected', 'obs_exp', 'p', 'q', 'found_by', 'median_gap']],
                     key=passing_key(level), on_select='rerun', selection_mode='single-row', hide_index=True,
                     height=min(400, 38 + 35 * len(view)),
                     column_config={'set': 'Class', 'pair': 'Pair', 'shared': 'Regions with both',
                                    'expected': st.column_config.NumberColumn('Expected', format='%.1f'),
                                    'obs_exp': st.column_config.NumberColumn('Observed / expected', format='%.2f'),
                                    'p': st.column_config.NumberColumn('p (permutation)', format='%.1e'),
                                    'q': st.column_config.NumberColumn('q', format='%.2g'),
                                    'found_by': st.column_config.TextColumn('In the partners of',
                                                                            help='the motif, or both, whose list keeps the pair'),
                                    'median_gap': st.column_config.NumberColumn('Median gap (bp)', format='%.0f')})
        st.caption('The pairs that pass, by q, then by how far from chance. Select a row to open the pair below.')
    with st.expander('How this is tested'):
        st.markdown(cooc_method(src) + " 'As chance' can also mean too few regions to tell.")
        for s_ in sets:
            if s_ not in sm.index:
                continue
            r = sm.loc[s_]
            st.markdown(f'**{lab(s_)}**: {int(r["n_left_out"])} more pairs are expected in fewer than {r["min_expected"]:g} '
                        f'region(s) and are not tested. {int(r["n_p05"])} tested '
                        f'{"pair has" if int(r["n_p05"]) == 1 else "pairs have"} p < 0.05, where noise alone would give about '
                        f'{r["p05_by_chance"]:.0f}. {int(r["n_selected"])} of {int(r["n_motifs"])} motifs pass the first '
                        'stage.' + (f' p below {r["p_floor"]:.0e} cannot be told apart with {int(r["n_perm"]):,} shuffles '
                                    '([cooccurrence] max_permutations).' if r['n_perm'] < r['n_perm_needed'] else ''))
        shown = [s_ for s_ in sets if s_ in sm.index and sm.loc[s_, 'n_tested'] > 0]
        charts = []
        for s_ in shown:
            h = ps[(ps['set_name'] == s_) & ps['tested'].astype(bool)]
            bars = alt.Chart(h).mark_bar(color=set_color(s_), opacity=0.85).encode(
                x=alt.X('p:Q', bin=alt.Bin(extent=[0, 1], step=0.05), title='p of the tested pairs'),
                y=alt.Y('count():Q', title='Pairs'))
            even = alt.Chart(pd.DataFrame({'n': [len(h) / 20]})).mark_rule(
                color='#888888', strokeDash=[4, 3], strokeWidth=1.2).encode(y='n:Q')
            charts.append(alt.layer(bars, even).properties(title=lab(s_), height=110))
        for col, chart in zip(st.columns(max(len(charts), 1)), charts):
            col.altair_chart(chart, width='stretch')
        if charts:
            st.caption('Under noise alone the p-values spread evenly, at the dashed line; pairs that really co-occur more '
                       'or less often than chance pile up at the left. The permutation p is a little conservative, so bars '
                       'sit slightly below the line without signal.')


def regression_section() -> bool:
    """
    The pair-regression step, when the run has it: which pairs change the measured B - A differential over every region
    of its table, not only the attributed ones; in words, the list of pairs that pass and the volcano. A row opens the
    pair on the Co-occurrence page (take_regression_pick). False when the run has none.
    """
    has = regression_sources()
    if not has:
        return False
    A, B = an.label_a, an.label_b
    st.markdown(f'#### Which pairs change the measured {B} \u2212 {A} differential')
    if len(has) > 1:
        st.radio('Motifs from', has, horizontal=True, key='regression_source', format_func=SOURCE_NAMES.get,
                 help='Scanning covers every region of the step\'s table; seqlets only the attributed regions, which were '
                      'chosen by the differential.')
    src = regression_source()
    d = V.pair_regression(an, src)
    info = d.attrs
    alpha = float(info.get('alpha', 0.05))
    hits = regression_pairs(src)
    n_b, n_a = int((hits['pair'] > 0).sum()), int((hits['pair'] < 0).sum())
    n_c = int((d['q_cond'] <= alpha).sum()) if 'q_cond' in d else 0
    st.markdown(f'**{len(hits)} of {len(d):,} pairs change it** at q \u2264 {alpha:g}: {n_b} towards {B}, {n_a} towards '
                f'{A}; {n_c} still pass with the other pairs in the model.' if len(hits) else
                f'**No pair changes it** at q \u2264 {alpha:g}, of {len(d):,} pairs.')
    if len(hits):
        view = hits.assign(pair_name=[pair_name(x, y) for x, y in zip(hits['a_label'], hits['b_label'])],
                           towards=np.where(hits['pair'] > 0, B, A))
        cols_ = ['pair_name', 'towards', 'both', 'pair', 'q', 'pair_cond', 'q_cond', 'close', 'n_close', 'far', 'n_far']
        cfg = {'pair_name': 'Pair', 'towards': 'Towards', 'both': 'Regions with both',
               'pair': st.column_config.NumberColumn('Pair term', format='%+.3f'),
               'q': st.column_config.NumberColumn('q', format='%.2g'),
               'pair_cond': st.column_config.NumberColumn('Second pass', format='%+.3f'),
               'q_cond': st.column_config.NumberColumn('q, second pass', format='%.2g'),
               'close': st.column_config.NumberColumn('Close', format='%+.3f'), 'n_close': 'Close regions',
               'far': st.column_config.NumberColumn('Far', format='%+.3f'), 'n_far': 'Far regions'}
        st.dataframe(view[[c for c in cols_ if c in view]], hide_index=True, height=min(400, 38 + 35 * len(view)),
                     column_config=cfg)
        st.caption(f'By p. Terms in log2 fold change, {B} over {A}.')
    fig_col, _ = st.columns([5, 2])
    with fig_col:
        show(figure('pair_regression_volcano', config, (ca, cb), src))
    with st.expander('How this is computed'):
        where = (f"all {int(info.get('regions', 0)):,} regions of its table, differential or not, motifs by scanning with "
                 'JASPAR matrices' if src == 'scan' else
                 f"the {int(info.get('regions', 0)):,} attributed regions, motifs from their seqlets; those regions were "
                 'chosen by the differential, so set this beside the scan')
        st.markdown(f"From `diffgrammar pair-regression`, over {where}: the measured log2 fold change ({B} over {A}) on "
                    "every motif family's presence, the motif count and GC, plus one pair at a time. Pair term: what "
                    'carrying both adds beyond the two motifs and every other family. Weighted by the fold changes\' '
                    f"standard errors, errors clustered by {int(info.get('block', 1e6)):,} bp "
                    f"({int(info.get('blocks', 0)):,} blocks), BH over the pairs. Close and far: the two sites within "
                    f"{int(info.get('close', 16))} bp, or farther. Second pass: each pair refitted with the other pairs that "
                    'pass; it can also split one signal between two families whose matrices hit the same sites.')
    with st.expander('Every pair of the regression as a table'):
        st.dataframe(d.assign(pair_name=[pair_name(x, y) for x, y in zip(d['a_label'], d['b_label'])])
                     .drop(columns=['a', 'b', 'a_label', 'b_label']), hide_index=True, height=320)
    return True


def pair_effects_page():
    """
    Whether a pair changes the outcome: in the data (the pair regression, over every region with a measured fold
    change) and in the model (the marginalization). Shown when the run has either.
    """
    shown = regression_section()
    if V.coop_dir(an) is not None:
        if shown:
            st.divider()
        pairs_page()


def reset_pairs():
    for k in list(st.session_state):
        if k in ('x_key', 'examples_class', 'forced_partner', 'picked_pair') or str(k).startswith('partner_'):
            del st.session_state[k]


def partner_table(level, x, partners, classes, lo, hi):
    """pair_region_table rows of every (class, partner) with the partner name, the class label and the pair id."""
    labels = V.motif_labels(an, level).drop_duplicates('key').set_index('key')['label']
    frames = []
    for pkey in partners:
        for s in classes:
            t = V.pair_region_table(an, level, s, x, 'alone', None, hi) if pkey == 'alone' else \
                V.pair_region_table(an, level, s, x, pkey, lo, hi)
            if len(t):
                frames.append(t.assign(partner=pkey, partner_label='alone' if pkey == 'alone' else labels.get(pkey, pkey),
                                       set_label=lab(s)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# -- co-occurrence on one set of tables: counts and Fisher per class, Woolf between them ------------------------------
COUNT_SOURCES = {'seqlets': 'Seqlets, sign considered', 'scan': 'Scanning the sequence'}
STRIP = (-2.1, -1.1)           # the family strips sit left of the rows and above the columns, in cell units
SINGLE_FAMILY = 'one motif of its family here'


def _cell_px(n: int, panels: int) -> int:
    """Pixels per motif, so that the panels, the row names and the legends fit about 1,500 px."""
    return int(max(8, min(16, (1100 / panels) / (n + 1.8))))


def _axes(labels: list, cell: int, show_y: bool):
    """The x and y encodings every layer of a heatmap shares: motif i at i, its strip at STRIP, its name as the label."""
    n, size = len(labels), max(8, min(11, cell - 2))
    names = json.dumps(labels)
    dom = [STRIP[0] - 0.2, n - 0.5]
    x = alt.X('x0:Q', scale=alt.Scale(domain=dom, nice=False, zero=False), title=None,
              axis=alt.Axis(values=list(range(n)), labelExpr=f'{names}[datum.value]', labelAngle=-90, labelAlign='right',
                            labelBaseline='middle',
                            labelFontSize=size, labelLimit=260, grid=False, ticks=False, domain=False, labelOverlap=False))
    y = alt.Y('y0:Q', scale=alt.Scale(domain=dom, nice=False, zero=False, reverse=True), title=None,
              axis=alt.Axis(values=list(range(n)), labelExpr=f'{names}[datum.value]', labelFontSize=size, labelLimit=320,
                            grid=False, ticks=False, domain=False, labelOverlap=False) if show_y else None)
    return x, y, dom


def _strips(c: dict, x, y, legend: bool):
    """The motifs' families as colour strips left of the rows and above the columns; grey for a family with one motif."""
    fams = c['families']
    multi = [g for g in dict.fromkeys(fams) if fams.count(g) > 1]
    col = dict(zip(multi, family_colors(len(multi))))
    rows = []
    for i, (name, f) in enumerate(zip(c['labels'], fams)):
        cat = f if f in col else SINGLE_FAMILY
        rows += [{'x0': STRIP[0], 'x1': STRIP[1], 'y0': i - .5, 'y1': i + .5, 'motif': name, 'family': f, 'cat': cat},
                 {'x0': i - .5, 'x1': i + .5, 'y0': STRIP[0], 'y1': STRIP[1], 'motif': name, 'family': f, 'cat': cat}]
    domain = multi + ([SINGLE_FAMILY] if len(multi) < len(set(fams)) else [])
    return alt.Chart(pd.DataFrame(rows)).mark_rect(stroke='white', strokeWidth=0.5).encode(
        x=x, x2='x1', y=y, y2='y1',
        color=alt.Color('cat:N', scale=alt.Scale(domain=domain, range=[col.get(g, SINGLE_FAMILY_C) for g in domain]),
                        legend=alt.Legend(title='Family', orient='right', symbolType='square') if legend else None),
        tooltip=[alt.Tooltip('motif:N', title='motif'), alt.Tooltip('family:N', title='family')])


def _pair_rows(c: dict, k: int) -> pd.DataFrame:
    """Every cell of class k's heatmap: the pair's counts, its expectation under independence and its Fisher test."""
    p_, labels = c['panels'][k], c['labels']
    w, rows = p_['with'], []
    for i in range(len(labels)):
        for j in range(len(labels)):
            q_ = p_['q'][i, j]
            look = ('the motif itself' if i == j else 'not tested (absent from the class)' if not np.isfinite(q_) else
                    'more often together than independence' if p_['sig'][i, j] > 0 else
                    'less often together than independence' if p_['sig'][i, j] < 0 else 'as independence')
            rows.append({'x0': j - .5, 'x1': j + .5, 'y0': i - .5, 'y1': i + .5, 'xc': j, 'yc': i, 'diag': i == j,
                         'pair': labels[i] if i == j else f'{labels[i]} & {labels[j]}', 'both': int(p_['both'][i, j]),
                         'a': int(w[i]), 'b': int(w[j]), 'expected': p_['expected'][i, j], 'log2_or': p_['log2_or'][i, j],
                         'p': p_['p'][i, j], 'q': q_, 'sig': int(p_['sig'][i, j]), 'look': look})
    return pd.DataFrame(rows)


def counts_chart(c: dict):
    """
    One panel per class: each motif's regions as bars, the regions carrying both motifs as a heatmap on one scale for
    every class, dots where a pair is more often together than independence and rings where less (Fisher, q < alpha).
    """
    n, k_p = len(c['labels']), len(c['panels'])
    cell = _cell_px(n, k_p)
    vmax = max(1, max(int(np.max(p_['both'])) for p_ in c['panels']))
    width = int(cell * (n + 1.8))
    panels = []
    for k, p_ in enumerate(c['panels']):
        s_, color = p_['set_name'], set_color(p_['set_name'])
        x, y, dom = _axes(c['labels'], cell, show_y=k == 0)
        d = _pair_rows(c, k)
        tips = [alt.Tooltip('pair:N', title='pair'), alt.Tooltip('both:Q', title='regions carrying both'),
                alt.Tooltip('a:Q', title='regions carrying the first'), alt.Tooltip('b:Q', title='regions carrying the second'),
                alt.Tooltip('expected:Q', title='expected under independence', format='.1f'),
                alt.Tooltip('log2_or:Q', title='log2 odds ratio', format='+.2f'), alt.Tooltip('p:Q', title='p (Fisher)', format='.2g'),
                alt.Tooltip('q:Q', title='q (BH)', format='.2g'), alt.Tooltip('look:N', title='test')]
        cells = alt.Chart(d[~d['diag']]).mark_rect(stroke='white', strokeWidth=0.4).encode(
            x=x, x2='x1', y=y, y2='y1', tooltip=tips,
            color=alt.Color('both:Q', scale=alt.Scale(type='pow', exponent=0.45, domain=[0, vmax], scheme='yellowgreenblue'),
                            legend=alt.Legend(title='regions carrying both', orient='right', gradientLength=140)
                            if k == k_p - 1 else None))
        diag = alt.Chart(d[d['diag']]).mark_rect(color='#d8d8d8', stroke='white', strokeWidth=0.4).encode(
            x=x, x2='x1', y=y, y2='y1', tooltip=[alt.Tooltip('pair:N', title='motif'), alt.Tooltip('a:Q', title='regions carrying it')])
        dots = d.assign(x0=d['xc'], y0=d['yc'])               # at the cell centres, on the axes the cells use
        over = alt.Chart(dots[dots['sig'] > 0]).mark_circle(color='#16222B', size=max(10, cell * 1.4), opacity=1).encode(
            x=x, y=y, tooltip=tips)
        under = alt.Chart(dots[dots['sig'] < 0]).mark_point(color='#16222B', size=max(10, cell * 1.4), strokeWidth=1).encode(
            x=x, y=y, tooltip=tips)
        last = k == k_p - 1
        heat = alt.layer(_strips(c, x, y, legend=last), cells, diag, over, under).resolve_scale(color='independent')
        heat = heat.properties(width=width, height=width)
        b = pd.DataFrame({'x0': np.arange(n) - .36, 'x1': np.arange(n) + .36, 'xc': np.arange(n), 'n': p_['with'],
                          'motif': c['labels']})
        bx = alt.X('x0:Q', scale=alt.Scale(domain=dom, nice=False, zero=False), axis=None)
        bars = alt.Chart(b).mark_rect(color=color).encode(
            x=bx, x2='x1', y2=alt.datum(0),
            y=alt.Y('n:Q', title='regions with motif', axis=alt.Axis(titleColor=color, grid=False, tickCount=3)),
            tooltip=[alt.Tooltip('motif:N', title='motif'), alt.Tooltip('n:Q', title='regions carrying it')])
        nums = alt.Chart(b).mark_text(angle=270, align='left', baseline='middle', dx=3, fontSize=max(7, cell - 8),
                                      fontWeight='bold', color=color).encode(
            x=alt.X('xc:Q', scale=alt.Scale(domain=dom, nice=False, zero=False), axis=None), y='n:Q', text='n:Q')
        top = alt.layer(bars, nums).properties(width=width, height=90,
                                               title=alt.Title(f"{lab(s_)}   ({p_['regions']:,} regions)", color=color, fontSize=15))
        panels.append(alt.vconcat(top, heat, spacing=4, bounds='flush'))
    return (alt.hconcat(*panels, spacing=36).configure_view(strokeWidth=0)
            .properties(autosize=alt.AutoSizeParams(type='pad', contains='padding')))


def woolf_chart(c: dict):
    """
    Woolf's test on the tables of counts_chart: per pair, how much larger its odds ratio is in B than in A (log2), from
    A's colour to B's; outlined where the classes differ (q < alpha); grey where a table is too thin to compare.
    """
    w, n = c['woolf'], len(c['labels'])
    A, B = w['sets']
    k_a, k_b = (next(k for k, p_ in enumerate(c['panels']) if p_['set_name'] == s_) for s_ in (A, B))
    pa, pb = c['panels'][k_a], c['panels'][k_b]
    cell = _cell_px(n, 2)
    x, y, dom = _axes(c['labels'], cell, show_y=True)
    rows = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            q_ = w['q'][i, j]
            look = ('too thin to compare' if not w['compared'][i, j] else
                    f'more together in {lab(B)}' if q_ <= c['alpha'] and w['diff'][i, j] > 0 else
                    f'more together in {lab(A)}' if q_ <= c['alpha'] else 'no difference')
            rows.append({'x0': j - .5, 'x1': j + .5, 'y0': i - .5, 'y1': i + .5, 'pair': f"{c['labels'][i]} & {c['labels'][j]}",
                         'diff': w['diff'][i, j], 'compared': bool(w['compared'][i, j]), 'p': w['p'][i, j], 'q': q_,
                         'look': look, 'sig': bool(w['compared'][i, j] and q_ <= c['alpha']),
                         'or_b': pb['log2_or'][i, j], 'or_a': pa['log2_or'][i, j],
                         'both_b': int(pb['both'][i, j]), 'both_a': int(pa['both'][i, j])})
    d = pd.DataFrame(rows)
    on = d[d['compared']]
    lim = float(max(1.0, np.nanmax(np.abs(on['diff'])) if len(on) else 1.0))
    tips = [alt.Tooltip('pair:N', title='pair'), alt.Tooltip('both_b:Q', title=f'{lab(B)}: regions carrying both'),
            alt.Tooltip('both_a:Q', title=f'{lab(A)}: regions carrying both'),
            alt.Tooltip('or_b:Q', title=f'{lab(B)}: log2 odds ratio', format='+.2f'),
            alt.Tooltip('or_a:Q', title=f'{lab(A)}: log2 odds ratio', format='+.2f'),
            alt.Tooltip('diff:Q', title=f'difference, {lab(B)} − {lab(A)}', format='+.2f'),
            alt.Tooltip('p:Q', title='p (Woolf)', format='.2g'), alt.Tooltip('q:Q', title='q (BH)', format='.2g'),
            alt.Tooltip('look:N', title='test')]
    grey = alt.Chart(d[~d['compared']]).mark_rect(color='#ededed', stroke='white', strokeWidth=0.4).encode(
        x=x, x2='x1', y=y, y2='y1', tooltip=tips)
    diag = alt.Chart(pd.DataFrame({'x0': np.arange(n) - .5, 'x1': np.arange(n) + .5, 'y0': np.arange(n) - .5,
                                   'y1': np.arange(n) + .5})).mark_rect(color='#d8d8d8', stroke='white', strokeWidth=0.4).encode(
        x=x, x2='x1', y=y, y2='y1')
    cells = alt.Chart(on).mark_rect(stroke='white', strokeWidth=0.4).encode(
        x=x, x2='x1', y=y, y2='y1', tooltip=tips,
        color=alt.Color('diff:Q', scale=alt.Scale(domain=[-lim, 0, lim], range=[set_color(A), '#f7f7f7', set_color(B)]),
                        legend=alt.Legend(title=['log2 odds ratio', f'{lab(B)} − {lab(A)}'], orient='right',
                                          gradientLength=140)))
    ring = alt.Chart(d[d['sig']]).mark_rect(fill=None, stroke='#16222B', strokeWidth=1.6).encode(x=x, x2='x1', y=y, y2='y1', tooltip=tips)
    width = int(cell * (n + 1.8))
    return (alt.layer(_strips(c, x, y, legend=False), grey, diag, cells, ring).resolve_scale(color='independent')
            .properties(width=width, height=width, autosize=alt.AutoSizeParams(type='pad', contains='padding'))
            .configure_view(strokeWidth=0))


def counts_section(level: str):
    """How many regions carry each pair of motifs, before any test (figures.cooc_counts): from the seqlets, sign-matched."""
    st.markdown('#### How many regions carry both motifs')
    c = V.cooc_counts(an, level)
    got = rendered('cooc_counts', config, level, dpi=200, tight=True)
    if got is None:
        st.caption(f"Fewer than two motifs sit in more than {c['min_regions']:g} regions over the classes "
                   '([cooccurrence] counts_min_regions).')
        return
    st.image(got[0], width='stretch')
    signed = [p_ for p_ in c['panels'] if p_['sign']]
    how = ('; '.join(f"{lab(p_['set_name'])} counts the seqlets stronger in "
                     f"{an.label_b if p_['sign'] > 0 else an.label_a}" for p_ in signed) if signed else 'every seqlet counts')
    st.caption(f"From the seqlets, whatever “Motifs from” says: {how}, each genomic site once (a site that the inputs of "
               f"two neighbouring regions both saw counts for the nearer one). Motifs in more than {c['min_regions']:g} "
               'regions over the classes. Bars: regions carrying each motif; cells: regions carrying both. Dots: Fisher’s '
               f"test per class, BH over its pairs, q < {c['alpha']:g}, more often together than independence; it does "
               'not allow for regions that carry many motifs, as the test below does.')


def pair_spacing(level: str, x: str, y, classes: list, labels: pd.Series):
    """Where the partner sits around the motif, per class: one distance per region, from the seqlets."""
    if y is None:
        st.caption('Pick a partner to see where it sits.')
        return
    t = partner_table(level, x, [y], classes, None, None)
    if not len(t):
        st.caption('No region carries both as seqlets, so there are no distances to show.')
        return
    summ = (t.groupby('set_label')
            .agg(regions=('coord', 'size'), median_distance=('distance', lambda v: float(np.median(np.abs(v)))),
                 within_25bp=('distance', lambda v: float((v.abs() <= 25).mean())),
                 downstream=('distance', lambda v: float((v > 0).mean()))).reset_index())
    left, right = st.columns([3, 2])
    with left:
        st.altair_chart(alt.Chart(t).mark_bar(opacity=0.75).encode(
            x=alt.X('distance:Q', bin=alt.Bin(step=10), title=f'{labels.get(y, y)} site centre − {labels.get(x, x)} site centre (bp)'),
            y=alt.Y('count():Q', title='Regions', stack=None),
            color=alt.Color('set_label:N', title=None, scale=alt.Scale(domain=[lab(s) for s in an.sets], range=[set_color(s) for s in an.sets])),
            tooltip=['set_label', 'count()']).properties(height=200), width='stretch')
    with right:
        st.dataframe(summ, hide_index=True, column_config={
            'set_label': 'Class', 'regions': 'Regions',
            'median_distance': st.column_config.NumberColumn('Median |distance| (bp)', format='%.0f'),
            'within_25bp': st.column_config.ProgressColumn('Within 25 bp', min_value=0, max_value=1, format='percent'),
            'downstream': st.column_config.ProgressColumn('Partner downstream', min_value=0, max_value=1, format='percent')})
    st.caption('One distance per region: the partner site nearest to the strongest site of the motif. A peak means a '
               'preferred spacing; a side preference shows as an uneven split.')


def pair_examples(level: str, x: str, y, classes: list, labels: pd.Series):
    """Example regions of the pair as attribution logos aligned on the motif's site, with the motif alone beside them."""
    e1, e2, e3, e4 = st.columns([2, 3, 2, 1], vertical_alignment='bottom')
    if st.session_state.get('examples_class', 'both') not in ['both'] + classes:
        st.session_state['examples_class'] = 'both'
    cls = e1.radio('Class', ['both'] + classes, horizontal=True, key='examples_class', format_func=lambda s: s if s == 'both' else lab(s))
    lo, hi = e2.slider('Partner within this distance (bp)', 0, 200, (0, 60), 5, key='examples_distance')
    with_alone = e3.checkbox(f'Also {labels.get(x, x)} with no other motif within {hi} bp', True, key='examples_alone')
    with e4.popover('Window and count'):
        width = int(st.number_input('Example window (bp)', 60, 2000, 300, 20, key='align_width'))
        n_ex = int(st.number_input('Examples per group', 1, 8, 2, key='n_examples'))
        skip = int(st.number_input('Skip the strongest', 0, 500, 0, 1, key='skip_examples',
                                   help='Examples are the regions with the strongest site of the motif; skip some to see others.'))
    groups = ([y] if y is not None else []) + (['alone'] if with_alone or y is None else [])
    sel_classes = classes if cls == 'both' else [cls]
    table = partner_table(level, x, groups, sel_classes, lo, hi)
    if not len(table):
        st.caption('No region matches: widen the distance range or change the class.')
        return
    items, missing, picked = [], 0, []
    for g in groups:
        rows = table[table['partner'] == g].sort_values('x_strength', ascending=False).iloc[skip:skip + n_ex]
        picked.append((g, rows))
    exs = {}
    for g, rows in picked:
        for r in rows.itertuples():
            try:
                exs[r.coord] = V.region(an, r.coord)
            except (KeyError, FileNotFoundError, StopIteration):
                missing += 1
    ymax = max(float(np.abs(np.concatenate(list(ex.tracks.values()))).max()) for ex in exs.values()) if exs else None
    for g, rows in picked:
        name = f'with no other motif within {hi} bp' if g == 'alone' else \
            f'with {labels.get(g, g)}' + (' (a second site)' if g == x else '') + f' within {lo} to {hi} bp'
        items.append((f'{labels.get(x, x)} {name}: {len(table[table["partner"] == g])} regions' +
                      (f', showing {skip + 1} to {skip + len(rows)} by site strength' if len(rows) else ''), None, 0, 0))
        for r in rows.itertuples():
            if r.coord not in exs:
                continue
            start = int(round(r.x_centre - width / 2))
            hl = {int(r.x_cluster): X_COLOR}
            if g != 'alone':
                hl[int(r.p_cluster)] = P_COLOR if int(r.p_cluster) != int(r.x_cluster) else X_COLOR
            png, w, h = rendered('region_logo', config, r.coord, hl, None, True, (start, start + width), ymax)
            near = '' if np.isnan(r.nearest) else f', nearest other motif at {r.nearest:+.0f} bp'
            title = f'{r.coord} · {lab(r.set_name)}' + (f' · no other motif within {hi} bp{near}' if g == 'alone'
                                                        else f' · {labels.get(g, g)} at {r.distance:+.0f} bp')
            items.append((title, png, w, h))
    if missing:
        st.info(f'{missing} example regions have no attributions in this folder and were skipped.')
    st.caption(f'Windows of {width} bp centred on the strongest {labels.get(x, x)} site, one contribution scale; its site in '
               'yellow, the partner in blue. Scroll sideways; all rows move together. Use "Skip the strongest" under '
               '"Window and count" to see other regions.')
    stacked_logos(items)
    shown_rows = pd.concat([rows for _, rows in picked if len(rows)]) if any(len(r) for _, r in picked) else pd.DataFrame()
    coords = [c for c in dict.fromkeys(shown_rows['coord']) if c in exs] if len(shown_rows) else []
    if coords:
        full = st.selectbox('Open an example in full: its seqlets, their logos and the whole input', coords, index=None,
                            placeholder='choose a region', key=f'open_{x}')
        if full:
            x_cluster = dict(zip(shown_rows['coord'], shown_rows['x_cluster']))    # a region may sit in two groups
            st.divider()
            region_panel(full, highlight=int(x_cluster[full]))


def pair_section(level: str, min_shared: int, src: str):
    """
    One pair in detail: its motif (default the most used) and partner (default the one sharing most regions with it),
    opened by any click or row above or picked here; then its 2x2 table per class (from the page's source of motifs),
    where the partner sits and example regions (from the seqlets).
    """
    st.markdown('#### One pair')
    labels = V.motif_labels(an, level).drop_duplicates('key').set_index('key')['label']
    use = V.motif_usage(an, level)
    totals = use.groupby('key')['regions'].sum().sort_values(ascending=False)
    if totals.empty:
        st.caption('No motif to open.')
        return
    per_class = use.pivot_table(index='key', columns='set_name', values='regions', fill_value=0)
    c1, c2 = st.columns(2)
    x = c1.selectbox('Motif', totals.index.tolist(), key='x_key',
                     format_func=lambda k: f'{labels.get(k, k)}  ·  ' + ', '.join(
                         f'{int(per_class.loc[k, s])} {lab(s)}' for s in an.sets if s in per_class and per_class.loc[k, s] > 0))
    pt_all = V.partners_of(an, level, x)
    co = pt_all[(pt_all['partner'] != 'alone') & (pt_all['shared'] >= min_shared)]
    options = list(dict.fromkeys(co.sort_values('shared', ascending=False)['partner']))
    if len(V.pair_region_table(an, level, None, x, x)):
        options.append(x)
    forced = st.session_state.get('forced_partner')
    if forced and forced[0] == x and forced[1] not in options:
        options.append(forced[1])                                   # a pair opened from above that shares fewer regions
    pkey = partner_key(level, x)
    if pkey in st.session_state and st.session_state[pkey] not in options:
        del st.session_state[pkey]
    shared = co.pivot_table(index='partner', columns='set_name', values='shared', fill_value=0)
    y = c2.selectbox('Partner', options, key=pkey, index=0 if options else None,
                     placeholder=f'no motif shares {min_shared} regions or more with it',
                     format_func=lambda k: labels.get(k, k) + (' (a second site)' if k == x else '') + (
                         '  ·  ' + ', '.join(f'{int(shared.loc[k, s])} {lab(s)}' for s in an.sets
                                             if s in shared and shared.loc[k, s] > 0) if k in shared.index else ''))
    classes = [s for s in an.sets if s in set(pt_all['set_name'])]
    if src == 'scan':
        st.caption('The 2×2 tables count the scanned sites; where the partner sits and the examples come from the seqlets.')
    tables, spacing, examples = st.tabs(['2×2 tables', 'Spacing', 'Examples'])
    with tables:
        if y is None or y == x:
            st.caption('A 2×2 table needs two motifs: pick a partner other than the motif itself.')
        else:
            contingency_view(level, x, y)
    with spacing:
        pair_spacing(level, x, y, classes, labels)
    with examples:
        pair_examples(level, x, y, classes, labels)


def all_pairs_table(level: str, src: str):
    """
    Every pair in one table: per class its regions with both, the regions chance expects, their log2 ratio and q
    (pair_stats); with two classes also their comparison (pair_differential).
    """
    w = V.pair_wide(an, level, src)
    if w.empty:
        st.caption('No pair.')
        return
    sets = [s_ for s_ in an.sets if f'shared|{s_}' in w]
    cols_ = ['a_label', 'b_label', 'total_shared'] + [f'{c}|{s_}' for s_ in sets
                                                      for c in ('shared', 'expected', 'log2_ratio', 'q', 'median_gap')]
    cfg = {'a_label': 'Motif', 'b_label': 'Motif', 'total_shared': 'Regions with both'}
    for s_ in sets:
        cfg.update({f'shared|{s_}': f'{lab(s_)}: with both',
                    f'expected|{s_}': st.column_config.NumberColumn(f'{lab(s_)}: expected', format='%.1f'),
                    f'log2_ratio|{s_}': st.column_config.NumberColumn(f'{lab(s_)}: log2 observed / expected', format='%.2f'),
                    f'q|{s_}': st.column_config.NumberColumn(f'{lab(s_)}: q', format='%.2g'),
                    f'median_gap|{s_}': st.column_config.NumberColumn(f'{lab(s_)}: median gap (bp)', format='%.0f')})
    d = V.pair_differential(an, level, src)
    if len(d):
        A, B = d.attrs['sets']
        w = w.merge(d[['a', 'b', 'diff', 'p', 'q', 'prefers']].rename(
            columns={'diff': 'between', 'p': 'between_p', 'q': 'between_q', 'prefers': 'more_together'}), on=['a', 'b'], how='left')
        w['more_together'] = w['more_together'].map(lambda v: lab(v) if isinstance(v, str) and v else '')
        cols_ += ['between', 'between_p', 'between_q', 'more_together']
        cfg.update({'between': st.column_config.NumberColumn(f'{lab(B)} − {lab(A)}, log2 odds ratio', format='%+.2f'),
                    'between_p': st.column_config.NumberColumn('p (Woolf)', format='%.1e'),
                    'between_q': st.column_config.NumberColumn('q (Woolf)', format='%.2g'), 'more_together': 'More together in'})
    st.dataframe(w.sort_values('total_shared', ascending=False)[cols_], hide_index=True, column_config=cfg, height=360)


def fisher_section(c: dict):
    """Per class, how many regions carry each pair of motifs and whether more or less than independence (counts_chart)."""
    st.markdown('#### How many regions carry both motifs, in each class')
    lines = []
    for p_ in c['panels']:
        n_t = int(np.isfinite(p_['q']).sum() // 2)
        lines.append(f"**{lab(p_['set_name'])}**: {int((p_['sig'] > 0).sum() // 2)} pairs more often together than "
                     f"independence, {int((p_['sig'] < 0).sum() // 2)} less, of {n_t} pairs")
    st.markdown('; '.join(lines) + '.')
    st.altair_chart(counts_chart(c), width='content')
    signed = [p_ for p_ in c['panels'] if p_['sign']]
    how = ('; '.join(f"{lab(p_['set_name'])} counts the seqlets stronger in {an.label_b if p_['sign'] > 0 else an.label_a}"
                     for p_ in signed) + ', each genomic site once') if signed else (
        'every site a scan with JASPAR matrices finds in the region' if c['source'] == 'scan' else 'every seqlet')
    st.caption(f"{how}. Shown: the motifs in at least {c['min_regions']:g} regions of one class. Bars: regions carrying "
               "each motif; cells: regions carrying both. Dot: more often together than independence; ring: less "
               f"(Fisher's test per class, BH over its pairs, q < {c['alpha']:g}). Hover for the numbers.")


def woolf_section(c: dict):
    """Which pairs differ between the two classes, Woolf's test on the same tables (woolf_chart)."""
    w = c['woolf']
    if w is None:
        return
    A, B = w['sets']
    st.markdown(f'#### Which pairs differ between {lab(B)} and {lab(A)}')
    hit = w['compared'] & (np.nan_to_num(w['q'], nan=1.0) <= c['alpha'])
    n_c, n_h = int(w['compared'].sum() // 2), int(hit.sum() // 2)
    n_b = int((hit & (w['diff'] > 0)).sum() // 2)
    st.markdown(f"**{n_h} of the {n_c} pairs compared differ**: {n_b} more together in {lab(B)}, {n_h - n_b} in {lab(A)}. "
                f"{len(c['keys']) * (len(c['keys']) - 1) // 2 - n_c} more pairs are too thin to compare." if n_c else
                'No pair is common enough in both classes to compare.')
    if n_c:
        st.altair_chart(woolf_chart(c), width='content')
    st.caption(f"The same tables as above. Colour: how much larger the pair's odds ratio is in {lab(B)} than in {lab(A)}, "
               f"in log2; outlined: the classes differ (Woolf's test, BH over the pairs compared, q < {c['alpha']:g}); grey: "
               f"a cell of a table expected below {c['min_expected']:g} regions, so not compared. Neither test allows for "
               'regions that carry many motifs, which carry more pairs by chance.')


def cooccurrence_page():
    """
    Which motifs the model uses together, on one set of tables: per class, how many regions carry each pair and
    whether more than independence (Fisher), then which pairs differ between the classes (Woolf).
    """
    t1, t2, t3 = st.columns([2, 3, 2])
    level = t1.radio('Motif level', list(V.LEVELS), horizontal=True, key='level', on_change=reset_pairs,
                     help='Motifs named by the JASPAR subfamily of the best match, or by cluster.')
    t2.radio('Motifs from', list(COUNT_SOURCES), horizontal=True, key='motif_source', format_func=COUNT_SOURCES.get,
             on_change=reset_pairs,
             help='The seqlets of the attributions, each class counting those that push its way, or every site a scan '
                  'finds in the sequence: with the best JASPAR matrices of a subfamily, or at the cluster level with the '
                  'cluster\'s own matrix (its members\' bases and a few around them, over its informative columns).')
    n_min = int(t3.number_input('Motifs in at least this many regions of one class', 1, 100000,
                                int(V.cooc_settings(an)['counts_min_regions']), 5, key='cooc_min_regions'))
    src = motif_source(level)
    how = "each cluster's own matrix" if level == 'cluster' else 'the JASPAR matrices'
    with st.spinner(f'Scanning every region with {how} (slow the first time, then kept)…' if src == 'scan' else
                    'Counting the motif pairs of each class…', show_time=True):
        c = V.cooc_counts(an, level, src, n_min)
    if src == 'scan' and (left := V.unscannable(an, level)):
        thr = float(V.cooc_settings(an)['scan_threshold'])
        st.caption(f"Not scanned, no matrix of theirs can reach p < {thr:g} (fewer than 7 bp of information): {len(left)} "
                   f"{'clusters' if level == 'cluster' else 'subfamilies'}, " + ', '.join(left[:12]) +
                   (f' and {len(left) - 12} more' if len(left) > 12 else '') + '.')
    if len(c['keys']) < 2:
        st.info(f'Fewer than two motifs sit in {n_min} or more regions of one class: lower the number above.')
        return
    fisher_section(c)
    st.divider()
    woolf_section(c)


# -- pairs --------------------------------------------------------------------------------------
PAIR_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22',
               '#17becf']
DASH = {'-': [1, 0], '--': [5, 3], ':': [1, 2]}
TERM_STYLE = {lab: (col or SECOND_C, DASH[ls]) for _, lab, col, ls, _ in ABS_LINES}     # as the step's figures


def _domain(lo, hi, pad=0.04):
    lo, hi = float(lo.min()), float(hi.max())
    return [lo - pad * (hi - lo), hi + pad * (hi - lo)]


def _zero():
    return alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color='black', strokeDash=[2, 2], strokeWidth=0.6) \
        .encode(y='y:Q')


def spacing_view(a: str, p: str, pairs: list):
    """
    The line scan of the chosen pair: its cooperativity against the gap between the motifs, per condition, and the
    absolute signals it is built from (both motifs, the additive expectation, each motif alone, the background).
    """
    t = V.coop_table(an, 'line')
    t = t.assign(name=t['anchor'] + ' + ' + t['partner'], lo=t['cooperativity'] - t['cooperativity_sem'],
                 hi=t['cooperativity'] + t['cooperativity_sem'])
    shown = st.multiselect('Pairs to compare', pairs, default=[f'{a} + {p}'], key='compare')
    t = t[t['name'].isin(shown)]
    if t.empty:
        st.info('Choose at least one pair.')
        return
    conds = V.coop_conditions(an)
    color = alt.Color('name:N', title=None, scale=alt.Scale(domain=pairs, range=PAIR_COLORS),
                      legend=alt.Legend(orient='bottom'))
    tips = ['name:N', 'spacing:Q', alt.Tooltip('cooperativity:Q', format='.3f'),
            alt.Tooltip('cooperativity_sem:Q', title='SEM', format='.3f')]
    share = f'{conds[0]} and {conds[1]} share a scale. ' if len(conds) > 1 else ''
    st.markdown(f'**Cooperativity against spacing**{V.coop_space(an)}: mean over backgrounds, band ± SEM. '
                f'{share}Drag to pan, scroll to zoom.')
    for col, cs in zip(st.columns(len(conds)), conds):
        d = t[t['condition'] == cs]
        same = conds[:2] if cs in conds[:2] else [cs]
        y = alt.Scale(domain=_domain(*(t[t['condition'].isin(same)][k] for k in ('lo', 'hi'))))
        base = alt.Chart(d).encode(x=alt.X('spacing:Q', title='Motif spacing (bp)'))
        chart = alt.layer(
            base.mark_area(opacity=0.22).encode(y=alt.Y('lo:Q', scale=y, title='Cooperativity effect'), y2='hi:Q',
                                                color=color),
            base.mark_line(strokeWidth=1.4).encode(y=alt.Y('cooperativity:Q', scale=y), color=color),
            base.mark_point(opacity=0, size=60).encode(y=alt.Y('cooperativity:Q', scale=y), tooltip=tips),
            _zero()).properties(title=alt.Title(cs, anchor='start', offset=6), height=260,
                         padding={'top': 14, 'left': 4, 'right': 4, 'bottom': 4}).interactive(bind_y=False)
        col.altair_chart(chart, width='stretch')

    terms = V.spacing_terms(an, a, p)
    st.markdown(f'**Predicted signal, {a} + {p}**{V.coop_space(an)}: both motifs, the additive expectation, each '
                f'motif alone and the background without either.' +
                (f' {conds[0]} and {conds[1]} share a scale, the difference has its own.' if len(conds) > 1 else ''))
    names = list(TERM_STYLE)
    for col, cs in zip(st.columns(len(conds)), conds):
        same = conds[:2] if cs in conds[:2] else [cs]
        v = terms.loc[terms['condition'].isin(same), 'value']
        chart = alt.Chart(terms[terms['condition'] == cs]).mark_line(strokeWidth=1.2).encode(
            x=alt.X('spacing:Q', title='Motif spacing (bp)'),
            y=alt.Y('value:Q', scale=alt.Scale(domain=_domain(v, v)), title='Predicted signal'),
            color=alt.Color('term:N', title=None, scale=alt.Scale(domain=names, range=[TERM_STYLE[n][0] for n in names]),
                            legend=alt.Legend(orient='bottom', columns=3)),
            strokeDash=alt.StrokeDash('term:N', scale=alt.Scale(domain=names, range=[TERM_STYLE[n][1] for n in names]),
                                      legend=None),
            tooltip=['term:N', 'spacing:Q', alt.Tooltip('value:Q', format='.3f'), alt.Tooltip('sem:Q', title='SEM',
                                                                                           format='.3f')],
        ).properties(title=alt.Title(cs, anchor='start', offset=6), height=260,
                         padding={'top': 14, 'left': 4, 'right': 4, 'bottom': 4}).interactive(bind_y=False)
        col.altair_chart(chart, width='stretch')


def _heat(d: pd.DataFrame, limits, kind: str, title: str = '', size: int = 260, label: str = 'value'):
    """
    One offset grid: anchor offsets down, partner offsets across. kind: 'class' for a difference, in the two
    conditions' colours; 'diverging' for another quantity read around zero; 'sequential' for an absolute signal.
    """
    offs = sorted(d['partner_offset'].unique())
    ticks = [offs[0], offs[len(offs) // 2], offs[-1]]
    lo, hi = limits
    scale = alt.Scale(domain=[lo, 0.0, hi], range=[ca, '#ffffff', cb], clamp=True) if kind == 'class' else \
        alt.Scale(scheme='redblue', reverse=True, domain=[lo, hi], clamp=True) if kind == 'diverging' else \
        alt.Scale(scheme='viridis', domain=[lo, hi], clamp=True)
    return alt.Chart(d).mark_rect().encode(
        x=alt.X('partner_offset:O', title='Partner offset (bp)', axis=alt.Axis(values=ticks, labelAngle=0)),
        y=alt.Y('anchor_offset:O', title='Anchor offset (bp)', sort='descending', axis=alt.Axis(values=ticks)),
        color=alt.Color('value:Q', scale=scale, title=None,
                        legend=alt.Legend(orient='bottom', gradientLength=min(size, 200))),
        tooltip=['anchor:N', 'partner:N', 'anchor_offset:O', 'partner_offset:O',
                 alt.Tooltip('value:Q', title=label, format='.3f'),
                 alt.Tooltip('raw:Q', title='mean', format='.3f'), alt.Tooltip('sem:Q', title='SEM', format='.3f')],
    ).properties(title=title, height=size)


def offsets_view(a: str, p: str):
    """The heatmap scan of the chosen pair, for one quantity, per condition; then that quantity over every pair."""
    c1, c2 = st.columns([3, 2])
    value = c1.selectbox('Quantity', list(V.QUANTITIES), format_func=V.QUANTITIES.get, key='heat_value',
                         help='The cooperativity, or one of the absolute signals it is built from.')
    default = float(an.cfg.get('marginalize', {}).get('heatmap_sigma', 1.0))
    sigma = c2.number_input('Smoothing (Gaussian sigma, offset steps; 0 for none)', 0.0, 5.0, default, 0.5,
                            key='sigma')
    with st.spinner(f'Reading {V.QUANTITIES[value].lower()} over the offsets…', show_time=True):
        g, lim = V.offset_grids(an, sigma, value)
    conds = V.coop_conditions(an, 'heatmap')
    label = V.QUANTITIES[value]
    kind = lambda cs: ('class' if cs in conds[2:] else                       # noqa: E731
                       'diverging' if value == 'cooperativity' else 'sequential')
    st.markdown(f'**{label} over both offsets, {a} + {p}**{V.coop_space(an)}: ' +
                (f'{conds[0]} and {conds[1]} on one scale ({lim[conds[0]][0]:.2f} to {lim[conds[0]][1]:.2f}, the central '
                 f'96% over every pair), the difference on its own ({lim[conds[-1]][0]:.2f} to {lim[conds[-1]][1]:.2f}).'
                 if len(conds) > 1 else
                 f'{lim[conds[0]][0]:.2f} to {lim[conds[0]][1]:.2f}, the central 96% over every pair.'))
    pair = g[(g['anchor'] == a) & (g['partner'] == p)]
    for col, cs in zip(st.columns(len(conds)), conds):
        col.altair_chart(_heat(pair[pair['condition'] == cs], lim[cs], kind(cs), cs, label=label), width='stretch')

    st.markdown(f'**{label}, every pair**: anchors down, partners across.')
    cs = st.radio('Condition', conds, horizontal=True, key='overview_condition')
    ov = g[g['condition'] == cs]
    # Faceted on positions, labelled by name: Vega-Lite fills a grid with missing pairs with empty cells, which an
    # order given as a list of names sorts first, so every tile after them would sit under another pair's labels.
    rows, cols = list(dict.fromkeys(ov['anchor'])), list(dict.fromkeys(ov['partner']))
    ov = ov.assign(row=ov['anchor'].map({n: i for i, n in enumerate(rows)}),
                   col=ov['partner'].map({n: i for i, n in enumerate(cols)}))
    names = lambda ns: alt.Header(labelExpr=f'{json.dumps(ns)}[datum.value]')    # noqa: E731
    st.altair_chart(_heat(ov, lim[cs], kind(cs), size=110, label=label).properties(width=110)
                    .facet(row=alt.Row('row:O', title=None, header=names(rows)),
                           column=alt.Column('col:O', title=None, header=names(cols))),
                    width='content')


def pairs_page():
    """
    The marginalization: a pair chosen by its two motifs, then its line scan against spacing and its heatmap scan
    over both offsets, each quantity and each condition.
    """
    pt = V.pair_table(an)
    anchors, partners = list(dict.fromkeys(pt['anchor'])), list(dict.fromkeys(pt['partner']))
    st.subheader('Marginalized pairs')
    st.caption('Both motifs inserted into shuffled backgrounds at a grid of distances, read back as the model\'s '
               'response; the anchor sits left of the centre, the partner right.')
    c1, c2 = st.columns(2)
    a = c1.pills('Anchor', anchors, default=anchors[0], key='pair_anchor') or anchors[0]
    p = c2.pills('Partner', partners, default=partners[0], key='pair_partner') or partners[0]
    row = pt[(pt['anchor'] == a) & (pt['partner'] == p)]
    if row.empty:
        st.info(f'{a} + {p} is not one of this design\'s pairs.')
        return
    conds = [c.split('|', 1)[1] for c in pt if c.startswith('peak|')]
    peaks = '; '.join(f"{c} {row[f'peak|{c}'].iat[0]:+.2f} at {row[f'at|{c}'].iat[0]} bp" for c in conds
                      if pd.notna(row[f'peak|{c}'].iat[0]))
    st.markdown(f"**{a}** `{row['anchor_seq'].iat[0]}` **+ {p}** `{row['partner_seq'].iat[0]}`")
    if peaks:
        st.caption(f'Largest cooperativity in magnitude{V.coop_space(an)}, and the spacing it is at: {peaks}.')
    scans = [s for s in ('line', 'heatmap') if (V.coop_dir(an) / f'cooperativity_{s}.csv').exists()]
    tabs = st.tabs([{'line': 'Spacing', 'heatmap': 'Offsets (2D)'}[s] for s in scans] + ['Step figures'])
    for tab, scan in zip(tabs, scans):
        with tab:
            if scan == 'line':
                spacing_view(a, p, (pt['anchor'] + ' + ' + pt['partner']).tolist())
            else:
                offsets_view(a, p)
    with tabs[-1]:
        figs = sorted(f.name for f in V.coop_dir(an).glob('*.png'))
        if figs:
            f = st.selectbox('Figure', figs)
            st.image(str(V.coop_dir(an) / f))
        else:
            st.info('This run has no figures from the marginalize step, only its tables.')


with bar:
    pages = ['Summary', 'Families', 'Co-occurrence'] + \
        (['Pair effects'] if V.coop_dir(an) is not None or regression_sources() else []) + ['Effects']
    page = st.segmented_control('Page', pages, default='Summary', required=True, key='page', bind='query-params',
                                label_visibility='collapsed')
with st.spinner(f'Loading {page}…', show_time=True):          # the page draws below it; it goes when the page is done
    {'Summary': lambda: PG.summary_page(an, config, rendered), 'Families': families_page,
     'Co-occurrence': cooccurrence_page, 'Pair effects': pair_effects_page,
     'Effects': lambda: PG.effects_page(an, config, load, rendered, region_panel)}[page]()
