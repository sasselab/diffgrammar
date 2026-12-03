"""
The viewer's first page, which motifs mark each class and how the run chose its regions and seqlets, and its Effects page,
one motif against another. Every number comes from diffgrammar.selection, diffgrammar.effects and the report's tables; these
functions only lay them out. Both work on any run: a panel whose data the run does not have says so.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from .. import effects as E
from .. import expression as X
from .. import plotting as P
from . import data as V
from . import figures as F


def _picture(rendered, name: str, config: str, *args, width='stretch', dpi: int = 130) -> bool:
    got = rendered(name, config, *args, dpi=dpi)
    if got is None:
        return False
    st.image(got[0], width=width)
    return True


# -- summary ----------------------------------------------------------------------------------------------------------
REPORT_DPI = 300         # the Summary's report figures: sharp when the browser shrinks them into a column or zooms in


def summary_page(an, config: str, rendered):
    meta, thr = V.seqlet_meta(an), an.thresholds
    thr = thr[thr['contrast'] == an.contrast.name]
    rows = ['| | Regions | With a seqlet | Seqlets |', '|---|---:|---:|---:|']
    for s in an.sets:
        n = thr.loc[thr['set_name'] == s, 'coord'].nunique()
        m = meta[meta['set_name'] == s]
        w = m['coord'].nunique()
        rows.append(f"| {an.set_labels.get(s, s)} | {n:,} | {w:,} ({100 * w / max(n, 1):.0f}%) | {len(m):,} |")
    st.markdown('\n'.join(rows))
    fams = f" in {meta['subfamily'].nunique()} motif families" if 'subfamily' in meta else ''
    st.caption(f"{meta['cluster'].nunique()} motif clusters{fams}.")

    st.markdown('#### Which motifs mark each class')
    r = an.cfg['report']
    level = r['level']
    with st.spinner('Drawing the cluster figure and the bubble plot…', show_time=True):
        got = {name: rendered(name, config, dpi=REPORT_DPI, tight=True) for name in ('cluster_report', 'motif_bubbles')}
    got = {name: g for name, g in got.items() if g is not None}
    if 'cluster_report' not in got:
        st.caption("The cluster figure needs each condition's contribution at the seqlets: rerun `seqlets`.")
    neg, pos = an.directions
    if not got:
        st.info('Needs the `families` step.')
    else:
        la, lb = an.label_a, an.label_b
        pair = V.differential_sets(an)
        text = {
            'cluster_report': (("**Each cluster's seqlets**" if an.single else "**Each cluster's seqlets in the two sets**"),
                               f"The {r['n_clusters']} largest clusters of at least {r['min_cluster_size']} seqlets, " +
                               (f"those that raise {lb} on average above the dotted line, similar motifs together. Bars count "
                                f"the seqlets that lower and raise it; boxes are their contribution." if an.single else
                                f"stronger in {lb} on average above the dotted line and in {la} below it, similar motifs "
                                f"together. Bars count the seqlets {neg} and {pos}; boxes are each condition's contribution "
                                f"at them.")),
            'motif_bubbles': (f"**Each {level}'s share of regions**",
                              f"By {level}, the {r['top_n']} in most regions of each set. Bubbles: the share of the set's "
                              "regions carrying it" + (f"; squares: log2 of the share in {an.set_labels.get(pair[1], pair[1])} "
                                                             f"over {an.set_labels.get(pair[0], pair[0])}" if pair else '') +
                              (f"; dots left of the bubbles: RNA-seq log2FC {an.label_b} / {an.label_a} of its candidate TFs, named and "
                               f"coloured by direction where padj < 0.05" if an.expression_table is not None else '') + '.'),
        }
        # columns as wide as the figures, so both are drawn at one scale
        for col, (name, g) in zip(st.columns([g[1] for g in got.values()]), got.items()):
            with col:
                st.markdown(text[name][0])
                st.image(g[0], width='stretch')
                st.caption(text[name][1])
        with st.expander('How this is computed'):
            st.markdown(f"These are the report's figures (report/cluster_report, report/motif_bubbles). A condition's "
                        f"contribution at a seqlet is its own attribution at its strongest position, so the boxes show "
                        f"which condition the site acts in, not only which way the difference goes. A region carries a "
                        f"{level} when one of its seqlets falls in a cluster of at least {r['min_cluster_size']} seqlets whose "
                        f"best JASPAR match is in it; shares are over the {r['denominator']} regions of each set, and the "
                        "ratio adds one pseudo-region to each so that a motif missing from one stays finite. A motif's "
                        "candidate TFs are the TFs of its JASPAR matrices and the best matches of its largest cluster, as "
                        "the report takes them.")

    with st.expander('How the regions and seqlets were chosen'):
        t = an.region_table
        left, right = st.columns(2)
        with left:
            st.markdown('**Regions kept at each filter**')
            if _picture(rendered, 'selection_funnel', config):
                st.caption('Each region counted at the first filter it fails; kept means it reached seqlet calling.')
            else:
                st.caption('No record of the region selection (no candidates.csv, no regions.parquet).')
        with right:
            st.markdown('**Measured against predicted**' if an.single else '**Predicted signal of the kept regions**')
            if an.single:
                if _picture(rendered, 'selection_scatter', config):
                    st.caption(f"Every candidate's measured against its predicted {an.label_b} (predicted alone without "
                               f"measured values), the kept regions coloured.")
            elif _picture(rendered, 'predicted_signal', config):
                null = 'shuffled sequences' if (an.out / 'selection_null.parquet').exists() else 'every candidate'
                st.caption(f'Against {null}; each histogram a fraction of its own group.')
            else:
                st.caption('No predicted signal per region.')
        left, right = st.columns(2)
        with left:
            st.markdown('**Seqlet threshold**')
            _picture(rendered, 'seqlet_threshold', config)
            st.caption(f"The cut is {an.pct:g} of each region's budget; a seqlet also needs a run of "
                       f"{an.cfg['seqlets']['min_size']} bp.")
        with right:
            if an.single:
                return
            st.markdown('**Measured against predicted**')
            if _picture(rendered, 'measured_predicted', config):
                st.caption('Each region coloured by the filter that removed it; dotted, predicted equals measured.')
            else:
                st.caption('Regions chosen on predictions alone: nothing measured to compare.' if t is not None
                           else 'No measured and predicted values per region.')


def _motif_options(an, level: str) -> list:
    """The names of a level, with most seqlets first under this contrast."""
    meta = V.seqlet_meta(an)
    col = {'Subfamily': 'subfamily', 'Family': 'group', 'Best JASPAR match': 'tf'}.get(level)
    if col is None:
        return [int(c) for c in meta['cluster'].value_counts().index]
    return list(meta[col].dropna().value_counts().index) if col in meta else []


def _pick_motif(an, axis: str, default_rank: int) -> E.Motif:
    st.markdown(f'**{axis}**')
    kind = st.radio('Sites from', ['Seqlets', 'Sequence patterns'], horizontal=True, key=f'eff_kind_{axis}')
    if kind == 'Sequence patterns':
        text = st.text_area('name = pattern (IUPAC; several with |), one per line', 'strong = GTAAACA\nweak = GTAAATA|GTAAGCA', height=90, key=f'eff_pat_{axis}')
        pats = {a.strip(): b.strip() for a, _, b in (ln.partition('=') for ln in text.splitlines()) if b.strip()}
        label = st.text_input('Name on the axis', 'Pattern', key=f'eff_label_{axis}')
        return E.Motif(label, patterns=pats)
    level = st.radio('By', ['Subfamily', 'Family', 'Best JASPAR match', 'Cluster'], horizontal=True, key=f'eff_level_{axis}')
    opts = _motif_options(an, level)
    picked = st.multiselect('Motifs', opts, default=opts[default_rank:default_rank + 1], key=f'eff_motif_{axis}_{level}')
    label = ' / '.join(str(p) for p in picked[:2]) + (' …' if len(picked) > 2 else '') or axis
    if level == 'Cluster':
        return E.Motif(f"cl{label.replace(' / ', ', cl')}", clusters=tuple(picked))
    return E.Motif(label, **{{'Subfamily': 'subfamilies', 'Family': 'families', 'Best JASPAR match': 'tfs'}[level]: tuple(picked)})


def _scatter(table: pd.DataFrame, s: str, title: str, color: str, label: str, lim: float, scale: dict, colors: dict, x_title: str, y_title: str,
             line: str, key: str, on_pick):
    g = table[table['set_name'] == s].copy()
    if colors:
        g[color] = g[color].astype(str)
        enc = alt.Color(f'{color}:N', title=label, scale=alt.Scale(domain=list(colors), range=list(colors.values())), legend=alt.Legend(orient='bottom', columns=2, labelLimit=240))
    else:
        g = g.dropna(subset=[color])
        s_ = alt.Scale(scheme='redblue', reverse=True, domain=[scale['vmin'], scale['vmax']], clamp=True) if scale['diverging'] else \
            alt.Scale(scheme='viridis', domain=[scale['vmin'], scale['vmax']], clamp=True)
        enc = alt.Color(f'{color}:Q', title=label, scale=s_, legend=alt.Legend(orient='bottom', gradientLength=220))
        g = g.reindex(g[color].abs().sort_values().index if scale['diverging'] else g[color].sort_values().index)
    pick = alt.selection_point(fields=['coord'], name='pick')
    tips = [alt.Tooltip('coord:N', title='Region'), alt.Tooltip('x:Q', title=x_title, format='.3f'), alt.Tooltip('y:Q', title=y_title, format='.3f'),
            alt.Tooltip('x_variant:N', title='x variant'), alt.Tooltip('y_variant:N', title='y variant'), alt.Tooltip('x_seq:N', title='x site'),
            alt.Tooltip('y_seq:N', title='y site'), alt.Tooltip('dist:Q', title='Distance (bp)', format='.0f')]
    if 'genes' in g:
        tips.append(alt.Tooltip('genes:N', title='Assigned genes'))
    if color not in ('x_variant', 'y_variant'):
        tips.append(alt.Tooltip(f'{color}:{"N" if colors else "Q"}', title=label, format='' if colors else '.3f'))
    dom = alt.Scale(domain=[-lim, lim], nice=False)
    pts = alt.Chart(g).mark_circle(size=34, opacity=0.75).encode(
        x=alt.X('x:Q', title=x_title, scale=dom), y=alt.Y('y:Q', title=y_title, scale=dom), color=enc, tooltip=tips).add_params(pick)
    guide = pd.DataFrame({'a': [-lim, lim], 'b': [lim, -lim] if line == 'sum' else [-lim, lim]})
    red = alt.Chart(guide).mark_line(color='#B2182B', strokeWidth=1.1).encode(x=alt.X('a:Q', scale=dom), y=alt.Y('b:Q', scale=dom))
    zx = alt.Chart(pd.DataFrame({'v': [0]})).mark_rule(color='#999999', strokeDash=[3, 3], strokeWidth=0.6).encode(x=alt.X('v:Q', scale=dom))
    zy = alt.Chart(pd.DataFrame({'v': [0]})).mark_rule(color='#999999', strokeDash=[3, 3], strokeWidth=0.6).encode(y=alt.Y('v:Q', scale=dom))
    chart = alt.layer(zx, zy, red, pts).properties(title=title, height=430).configure_axis(grid=False)
    st.altair_chart(chart, key=key, on_select=on_pick, selection_mode='pick', width='stretch')


def effects_page(an, config: str, load, rendered, region_panel):
    st.subheader('One motif against another')
    st.caption('One point per region: the effect of a site of each motif in it. Choose how the sites are found, and what colours them. '
               'Click a point to open its region.')
    pairs = E.configured_pairs(an.cfg)
    names = list(pairs) + ['Choose motifs']
    preset = st.selectbox('Pair', names, key='eff_pair')
    if preset in pairs:
        p = pairs[preset]
        an_p = load(config, p['contrast']) if p.get('contrast') else an
        with st.spinner('Reading the regions'):
            t, x, y, sets0, value = E.stored_pair(an_p, preset)
        missing = t.attrs.get('missing', 0)
        an = an_p
        st.caption(f"{p['y'].get('label', 'y')} against {p['x'].get('label', 'x')} in the contrast {an.contrast.name}, from [report] effect_pairs.")
    else:
        left, right = st.columns(2)
        with right:
            y = _pick_motif(an, 'Y', 0)
        with left:
            x = _pick_motif(an, 'X', 1)
        c1, c2, c3 = st.columns([3, 3, 2])
        all_sets = list(dict.fromkeys(list(an.sets) + list(V.seqlet_meta(an)['set_name'])))
        sets0 = c1.multiselect('Region sets', all_sets, default=[s for s in an.sets if s in all_sets], format_func=lambda s: an.set_labels.get(s, s), key='eff_sets')
        value = c2.radio('Effect', ['diff'] if an.single else ['diff', 'a', 'b'], horizontal=True, key='eff_value',
                         format_func={'diff': an.label_b if an.single else f'{an.label_b} − {an.label_a}',
                                      'a': an.label_a, 'b': an.label_b}.get)
        near = c3.number_input('Sites within (bp, 0 = any distance)', 0, 100000, 0, 10, key='eff_dist')
        if not sets0 or not (x.patterns or x.cluster_ids(an)) or not (y.patterns or y.cluster_ids(an)):
            st.info('Choose a motif for each axis and at least one region set.')
            return
        key = ('effects', repr(x), repr(y), tuple(sets0), value, near)
        with st.spinner('Reading the regions'):
            t = an._get(key, lambda: an.pair_effects(x, y, sets0, near or None, value))
        missing = t.attrs.get('missing', 0)
    if missing:
        st.warning(f'{missing:,} regions could not be read for the sequence patterns, because their attributions are not in this folder.')
    if t.empty:
        st.info('No region of these sets has a site of both motifs.')
        return

    options = E.color_options(an, t, x, y)
    c1, c2 = st.columns([3, 3])
    color = c1.selectbox('Colour by', list(options), format_func=options.get, key='eff_color')
    panels = [s for s in (sets0 or an.sets) if s in set(t['set_name'])]
    shown = c2.multiselect('Panels', panels, default=panels, format_func=lambda s: an.set_labels.get(s, s), key=f'eff_panels_{preset}')
    numeric = pd.api.types.is_numeric_dtype(t[color]) and color != 'set_name'
    fixed = {'x_variant': x.colors, 'y_variant': y.colors, 'set_name': {s: c for s, c in an.set_colors.items() if str(c).startswith('#')}}.get(color, {})
    colors = {} if numeric else P.category_colors(t[color].dropna().astype(str), fixed)
    scale = P.effect_scale(t[color]) if numeric else {}
    xy = t[['x', 'y']].to_numpy(float)
    lim = float(np.abs(np.nanpercentile(xy, [1, 99], axis=0)).max()) * 1.1 or 1.0
    what = {'diff': an.label_b if an.single else f'{an.label_b} − {an.label_a}', 'a': an.label_a, 'b': an.label_b}[value]

    def on_pick(key):
        def pick():
            pts = st.session_state[key].get('selection', {}).get('pick', [])
            if pts:
                st.session_state['eff_coord'] = pts[0]['coord']
        return pick
    for col, s in zip(st.columns(max(len(shown), 1)), shown):
        with col:
            key = f'eff_chart_{preset}_{s}_{color}'
            _scatter(t, s, f"{an.set_labels.get(s, s)} (n = {(t['set_name'] == s).sum():,})", color, options[color], lim, scale, colors,
                     f'{x.label} effect ({what})', f'{y.label} effect ({what})', 'sum' if value == 'diff' else 'equal', key, on_pick(key))
    st.caption(('Red line: the two effects cancel (x + y = 0). ' if value == 'diff' else 'Red line: the two effects are equal. ') +
               "Each region takes the strongest site of each motif" + ('.' if preset in pairs and not pairs[preset].get('max_dist') else ', or the strongest pair in the distance chosen.'))
    with st.expander('The table'):
        st.dataframe(t, hide_index=True, height=300)
        st.download_button('Download as CSV', t.to_csv(index=False), file_name=f'effects_{preset}.csv', mime='text/csv', key='eff_csv')
    coord = st.session_state.get('eff_coord')
    if coord is not None and coord in set(t['coord']):
        st.divider()
        region_panel(coord)
