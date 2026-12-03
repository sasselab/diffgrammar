"""The viewer's tables and figures on the toy pipeline run, and the app rendered headless (streamlit AppTest)."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from test_pipeline import run  # noqa: F401  (the toy pipeline run, a module fixture)


@pytest.fixture(scope='module')
def an(run):  # noqa: F811
    from diffgrammar import Analysis
    cfg, out = run
    return Analysis(out.parent / 'config.toml')


def test_motif_table_counts_regions_per_set(an):
    from diffgrammar.view import data as V
    t = V.motif_table(an).set_index('cluster')
    meta = an.seqlets.meta
    for s in an.sets:
        n = meta[meta['set_name'] == s].groupby('cluster')['coord'].nunique().reindex(t.index, fill_value=0)
        assert (t[f'n_{s}'] == n).all()
    assert t['seqlets'].sum() == len(meta)
    assert t['q'].between(0, 1).all() and (t['q'] >= t['p'] - 1e-12).all()


def test_region_reads_the_store_and_keeps_the_stored_seqlets(an):
    from diffgrammar.view import data as V
    meta = an.seqlets.meta
    coord = meta['coord'].iat[0]
    ex = V.region(an, coord)
    tr = list(ex.tracks.values())
    assert np.allclose(np.abs(tr[1] - tr[0]), np.abs(tr[2]))                          # the difference by size
    assert np.allclose(tr[2], np.where(tr[0] + tr[1] < 0, tr[0] - tr[1], tr[1] - tr[0]))
    assert np.allclose(ex.record['contributions'], tr[1] - tr[0])                     # the record keeps B − A
    assert len(ex.seqlets) == (meta['coord'] == coord).sum()
    assert all('cluster' in s for s in ex.seqlets)


def test_region_scan_matches_the_cooccurrence_scan(an):
    from diffgrammar.view import data as V
    coord = an.seqlets.meta['coord'].iat[0]
    t = V.region_scan(an, coord)
    lo, hi = t.attrs['window']
    assert 0 <= lo < hi
    assert set(t['key']) <= set(V.motif_labels(an, 'subfamily')['key'])
    if len(t):
        assert (t['start'] >= lo).all() and (t['end'] <= hi).all()
        assert (t['p'] < float(V.cooc_settings(an)['scan_threshold'])).all()
        fam = an.families.dropna(subset=['subfamily']).drop_duplicates('subfamily').set_index('subfamily')['group']
        got = t[t['key'].isin(fam.index)]
        assert (got['family'] == got['key'].map(fam)).all()
    full = V.motif_sites(an, 'subfamily', 'scan')
    mine = full[full['coord'] == coord]
    cols = ['key', 'matrix', 'start', 'end', 'strand']
    assert set(map(tuple, t[cols].itertuples(index=False))) == set(map(tuple, mine[cols].itertuples(index=False)))


def test_aligned_logos_share_one_frame(an):
    from diffgrammar.view import data as V
    c = int(an.clusters['cluster'].iat[0])
    logo, jas = V.aligned_logos(an, c, an.hits[c][0]['id'])
    assert logo.shape == jas.shape and logo.shape[0] >= len(an.logos[c])
    assert np.isclose(np.abs(logo).sum(), np.abs(an.logos[c]).sum())


def test_figures_draw(an):
    from diffgrammar.view import data as V
    from diffgrammar.view import figures as F
    c = int(an.clusters['cluster'].iat[0])
    ex = V.region(an, V.motif_regions(an, c)['coord'].iat[0])
    for fig in (F.motif_logos(an, c), F.cluster_row(an, c), F.region_tracks(an, ex),
                F.region_logo(an, ex, highlight=c), F.region_logos(an, ex)):
        assert fig is not None and fig.axes


def test_region_logo_draws_every_base_at_its_contribution(an):
    from diffgrammar.view import data as V
    from diffgrammar.view import figures as F
    c = int(an.clusters['cluster'].iat[0])
    ex = V.region(an, V.motif_regions(an, c)['coord'].iat[0])
    fig = F.region_logo(an, ex, highlight=c)
    assert len(fig.axes) == 3
    present = ex.onehot.sum(1) > 0
    for ax, track in zip(fig.axes, ex.tracks.values()):
        heights = sorted(p.get_extents().height for p in ax.collections[0].get_paths())
        assert np.allclose(heights, np.sort(np.abs(track[present & (track != 0)])), atol=1e-6)
    assert fig.axes[0].get_ylim() == fig.axes[-1].get_ylim()                       # one scale for all rows
    assert fig.axes[-1].get_xlabel().startswith('chr') or 'position' in fig.axes[-1].get_xlabel()
    assert len(fig.axes[0].texts) == len(ex.seqlets)                                # a name per seqlet
    assert an.genomic_offset(ex.record['coord'], len(ex.onehot)) == (ex.record['genomic_chrom'], ex.record['genomic_start'])
    own = F.region_logo(an, ex, share_y=False)
    for ax, track in zip(own.axes, ex.tracks.values()):
        assert np.isclose(ax.get_ylim()[1], 1.08 * np.abs(track).max())             # each row its own scale


def test_app_renders_every_page(an, monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    import diffgrammar.view
    monkeypatch.setenv('DIFFGRAMMAR_CONFIG', str(an.out.parent / 'config.toml'))
    at = testing.AppTest.from_file(str(Path(diffgrammar.view.__file__).parent / 'app.py'), default_timeout=120)
    at.run()
    assert not at.exception
    assert at.button_group(key='page').value == 'Summary'
    assert 'Motifs' not in [o.content for o in at.button_group(key='page').proto.options]
    from diffgrammar.view import data as V
    t = V.group_table(an, 'subfamily')
    key, c = t['key'].iat[0], int(t['clusters'].iat[0][0])
    at.button_group(key='page').set_value('Families')
    at.run()
    at.button_group(key=f'fam_cluster_subfamily_{key}').set_value(c)           # one of its clusters
    at.run()
    assert not at.exception and any(e.proto.id.endswith(f'-map_{c}') for e in at.get('vega_lite_chart'))  # its regions
    coord = V.motif_regions(an, c)['coord'].iat[0]
    at.session_state[f'map_{c}'] = {'selection': {'pick': [{'coord': coord}]}}
    at.run()                                                                     # a click on one opens it below
    assert not at.exception and any(m.value.startswith(f'#### {coord}') for m in at.markdown)
    assert any('Bottom rows' in m.value or 'Motifs by scanning' in m.value for m in at.caption)  # the sequence scan as rows in the tracks
    assert not at.dataframe                                                      # its seqlet table on request
    at.toggle(key=f'seqlet_table_{coord}').set_value(True)
    at.run()
    assert not at.exception and 'motif' in at.dataframe[0].value
    for page in [o.content for o in at.button_group(key='page').proto.options]:      # the bar's pages
        at.button_group(key='page').set_value(page)
        at.run()
        assert not at.exception, page
    at.button_group(key='page').set_value('Co-occurrence')
    at.run()
    assert not at.exception
    from diffgrammar.view import data as V
    at.number_input(key='cooc_min_regions').set_value(1)
    at.run()                                                   # every motif: the Fisher panels and Woolf's matrix
    assert not at.exception
    c = V.cooc_counts(an, 'subfamily', 'seqlets', 1)
    if len(c['keys']) >= 2:
        assert len(at.get('vega_lite_chart')) >= 1 and any('pairs more often together' in m.value for m in at.markdown)
    for key, value in (('motif_source', 'scan'), ('level', 'cluster'), ('motif_source', 'seqlets')):
        (at.radio(key=key)).set_value(value)
        at.run()
        assert not at.exception, (key, value)
    at.radio(key='motif_source').set_value('scan')
    at.run()                                                   # a scan at the cluster level: each cluster's own matrix
    assert not at.exception and (at.radio(key='level').value, at.radio(key='motif_source').value) == ('cluster', 'scan')


def _one_passing_pair(an, real):
    """The run's co-occurrence tables with one passing pair of its two motifs, in its first class (the toy has none)."""
    from diffgrammar.view import data as V

    def fake(an_, level, max_stratum, source='seqlets', test=True):
        out = real(an_, level, max_stratum, source, test)
        keys = V.motif_labels(an_, level).drop_duplicates('key')
        (a, la), (b, lb) = sorted(zip(keys['key'], keys['label']))[:2]
        s = an_.sets[0]
        pairs = pd.DataFrame([{'set_name': s, 'a': a, 'b': b, 'a_label': la, 'b_label': lb, 'shared': 5, 'expected': 1.5,
                               'log2_ratio': np.log2(5.5 / 2.0), 'pct': 10.0, 'a_regions': 6, 'b_regions': 7, 'n_regions': 50,
                               'median_gap': 12.0, 'repeat_share': np.nan, 'tested': True, 'p': 1e-3, 'n_perm': 999,
                               'by_chance': 1e-3, 'q_a': 0.01, 'q_b': np.nan, 'q': 0.01, 'status': 'passes'}])
        motifs = pd.DataFrame([{'set_name': s, 'key': k, 'label': x, 'n_tested': 1, 'p': 1e-3, 'q': 0.002, 'selected': True}
                               for k, x in ((a, la), (b, lb))])
        summary = pd.DataFrame([{'set_name': s, 'n_pairs': 1, 'n_tested': 1, 'n_left_out': 0, 'n_pass': 1, 'n_p05': 1,
                                 'p05_by_chance': 0.05, 'n_motifs': 2, 'n_selected': 2, 'n_perm': 999, 'n_perm_needed': 80,
                                 'p_floor': 2e-3, 'min_expected': 1.0, 'alpha': 0.05}])
        return {**out, 'pairs': pairs, 'motifs': motifs, 'summary': summary}
    return fake


def test_every_passing_pair_in_one_list_with_its_tables(an, monkeypatch):
    from diffgrammar.view import data as V
    monkeypatch.setattr(V, '_cooc', _one_passing_pair(an, V._cooc))
    sig = V.significant_pairs(an, 'subfamily')
    assert len(sig) == 1
    tot = V.motif_usage(an).groupby('key')['regions'].sum()
    r = sig.iloc[0]
    x, partner = (r['a'], r['b']) if tot[r['a']] >= tot[r['b']] else (r['b'], r['a'])
    ct = V.pair_contingency(an, 'subfamily', x, partner)                   # the pair's 2x2 table, read from x
    assert len(ct) == 1 and ct[['both', 'x_only', 'y_only', 'neither']].sum(axis=1).iat[0] == 50


def test_offset_grids_are_the_step_heatmaps(an):
    from scipy.ndimage import gaussian_filter
    from diffgrammar.marginalize.cooperativity import _readout, conditions, pair_terms, settings_of
    from diffgrammar.view import data as V
    g, lim = V.offset_grids(an, sigma=1.0)
    m = settings_of(an.cfg)
    a, p = an.design.pairs('pair_offset_matrix')[0]
    grid, tm, cols = pair_terms(an.store, a, p, conditions(an.cfg, an.store.meta.get('tracks')), 'heatmap', **_readout(m))
    for ci, (_, label) in enumerate(cols):
        ref = gaussian_filter(np.nanmean(tm['cooperativity'][..., ci], axis=2), 1.0)
        mine = (g[(g['anchor'] == a) & (g['partner'] == p) & (g['condition'] == label)]
                .pivot(index='anchor_offset', columns='partner_offset', values='value')
                .reindex(index=grid, columns=grid).to_numpy())
        assert np.array_equal(np.isfinite(ref), np.isfinite(mine))
        assert np.nanmax(np.abs(ref - mine)) < 1e-4 * max(1.0, np.nanmax(np.abs(ref)))
    conds = V.coop_conditions(an, 'heatmap')
    lo, hi = lim[conds[0]]
    assert lim[conds[0]] == lim[conds[1]] and lo == -hi and hi > 0
    abs_g, abs_lim = V.offset_grids(an, sigma=0.0, value='pair')              # an absolute signal, its own scale
    ref = np.nanmean(tm['pair'][..., 0], axis=2)                             # the table is written to 6 digits
    mine = (abs_g[(abs_g['anchor'] == a) & (abs_g['partner'] == p) & (abs_g['condition'] == cols[0][1])]
            .pivot(index='anchor_offset', columns='partner_offset', values='value')
            .reindex(index=grid, columns=grid).to_numpy())
    assert np.nanmax(np.abs(ref - mine)) < 1e-4 * max(1.0, np.nanmax(np.abs(ref)))
    assert abs_lim[conds[0]][0] < abs_lim[conds[0]][1] and abs_lim[conds[0]][0] > 0   # not around zero


def test_every_pair_grid_puts_each_tile_under_its_own_labels_when_pairs_are_missing(an, monkeypatch):
    import json
    testing = pytest.importorskip('streamlit.testing.v1')
    from streamlit import dataframe_util
    from diffgrammar.view import data as V
    real = V.offset_grids

    def incomplete(an, sigma=None, value='cooperativity', **kw):   # one more anchor, with only the last partner:
        g, lim = real(an, sigma, value, **kw)                      # its first cell is empty
        last = list(dict.fromkeys(g['partner']))[-1]
        extra = g[g['partner'] == last].drop_duplicates(['condition', 'anchor_offset', 'partner_offset']).assign(anchor='NEW')
        return pd.concat([g, extra], ignore_index=True), lim
    monkeypatch.setattr(V, 'offset_grids', incomplete)
    g, _ = incomplete(an, 1.0)
    pairs = set(zip(g['anchor'], g['partner']))
    rows, cols = list(dict.fromkeys(g['anchor'])), list(dict.fromkeys(g['partner']))
    assert len(rows) * len(cols) > len(pairs) and (rows[-1], cols[0]) not in pairs

    monkeypatch.setenv('DIFFGRAMMAR_CONFIG', str(an.out.parent / 'config.toml'))
    at = testing.AppTest.from_file(str(Path(V.__file__).parent / 'app.py'), default_timeout=120)
    at.run()
    at.button_group(key='page').set_value('Pair effects')
    at.run()
    assert not at.exception
    grid = [c.proto for c in at.get('vega_lite_chart') if 'facet' in json.loads(c.proto.spec)]
    assert len(grid) == 1
    spec = json.loads(grid[0].spec)
    data = pd.concat([dataframe_util.convert_arrow_bytes_to_pandas_df(d.data.data) for d in grid[0].datasets])
    names = {}
    for channel, field in (('row', 'anchor'), ('column', 'partner')):
        f = spec['facet'][channel]
        assert 'sort' not in f and data[f['field']].dtype.kind == 'i'      # every cell, filled or not, carries its place
        names[field] = json.loads(f['header']['labelExpr'].removesuffix('[datum.value]'))
        assert (np.array(names[field])[data[f['field']]] == data[field]).all()
    assert names == {'anchor': rows, 'partner': cols}
    assert set(zip(data['anchor'], data['partner'])) == pairs


def test_pair_table_has_every_pair(an):
    from diffgrammar.view import data as V
    t = V.pair_table(an)
    assert set(zip(t['anchor'], t['partner'])) == set(an.design.pairs('pair_spacing'))
    assert t['anchor_seq'].notna().all()


def test_long_inputs_are_drawn_per_bin_one_locus_at_a_time(an):
    from dataclasses import replace
    from diffgrammar.view import data as V
    from diffgrammar.view import figures as F
    c = int(an.clusters['cluster'].iat[0])
    ex = V.region(an, V.motif_regions(an, c)['coord'].iat[0])
    L, n = 20000, len(ex.record['contributions'])
    rec = {**ex.record, **{k: np.tile(ex.record[k], L // n + 1)[:L] for k in ('contributions', 'polarity')}}
    far = [{**s, 'start': s['start'] + 15000, 'end': s['end'] + 15000, 'mot_max': 2 * abs(s['mot_max'])} for s in ex.seqlets]
    long = replace(ex, record=rec, seqlets=list(ex.seqlets) + far, onehot=np.tile(ex.onehot, (L // n + 1, 1))[:L])
    assert F.is_long(long)
    loci = V.seqlet_loci(long)
    assert [len(x) for x in loci] == [len(ex.seqlets), len(far)]
    assert V.strongest_locus(loci) == 1

    fig = F.region_tracks(an, long, highlight=c)
    assert all(not ax.patches for ax in fig.axes)                 # no bars
    top = fig.axes[0].collections[0].get_paths()[0].vertices[:, 1].max()
    assert np.isclose(top, np.max(np.maximum(list(long.tracks.values())[0], 0)))      # the extreme survives the binning

    fig = F.region_logo(an, long, highlight=c, locus=1)
    lo, hi = fig.axes[0].get_xlim()
    assert lo >= far[0]['start'] - 42 and hi <= far[-1]['end'] + 42 and hi - lo <= F.LOGO_BP + 1
    assert 'of' in fig.axes[0].get_title(loc='left')
    assert len(fig.axes[0].texts) == len(far)                                          # only this locus is named


def test_view_without_streamlit_says_what_is_missing(monkeypatch):
    import importlib.util
    from diffgrammar import cli
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: None)
    with pytest.raises(SystemExit, match='no streamlit'):
        cli.view('config.toml')


def test_view_with_a_missing_config_says_so(tmp_path, monkeypatch):
    pytest.importorskip('streamlit')
    from diffgrammar import cli
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match='no config at'):
        cli.main(['view'])


def test_view_of_an_unfinished_run_names_the_steps(tmp_path, monkeypatch):
    pytest.importorskip('streamlit')
    from diffgrammar import cli
    (tmp_path / 'config.toml').write_text('[run]\nout_dir = "results"\n')
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match='no output of: seqlets, cluster, families'):
        cli.main(['view'])


def test_view_reads_the_config_of_this_folder_on_a_free_port(run, monkeypatch):  # noqa: F811
    import os
    import socket
    pytest.importorskip('streamlit')
    from diffgrammar import cli
    _, out = run
    calls = []
    monkeypatch.setattr(os, 'execve', lambda exe, args, env: calls.append((args, env)))
    monkeypatch.chdir(out.parent)
    with socket.socket() as busy:                       # the first free port must not be one in use
        busy.bind(('localhost', 0))
        busy.listen()
        taken = busy.getsockname()[1]
        assert cli._free_port(taken) != taken
        cli.main(['view'])
    args, env = calls[0]
    assert args[args.index('--') + 1] == str((out.parent / 'config.toml').resolve())
    assert args[args.index('--server.address') + 1] == 'localhost'
    assert env['PYTHONPATH'].split(os.pathsep)[0] == str(Path(cli.__file__).resolve().parents[1])
    cli.main(['view', '--port', '9123'])
    assert calls[1][0][calls[1][0].index('--server.port') + 1] == '9123'


def test_export_opens_with_the_viewer_elsewhere(run, tmp_path, monkeypatch):  # noqa: F811
    import os
    from diffgrammar import config as C
    from diffgrammar import export
    from diffgrammar.analysis import Analysis
    from diffgrammar.view import data as V
    cfg, out = run
    dst = export.run(cfg, str(tmp_path / 'share'), n_regions=2, n_motifs=1, log=lambda *a: None)
    picked = pd.read_csv(dst / 'attributions_kept.csv')
    an0 = Analysis(out.parent / 'config.toml')
    assert set(picked['set_name']) == set(an0.sets) and picked.groupby(['set_name', 'cluster']).size().max() <= 2
    mt = V.motif_table(an0).set_index('cluster')
    for s, g in picked.groupby('set_name'):
        assert g['cluster'].iat[0] == mt[f'n_{s}'].idxmax()                    # the motif in most regions of the set
        thr = an0.thresholds.set_index('coord')
        assert g['budget'].is_monotonic_decreasing and np.allclose(thr.loc[g['coord'], 'budget'], g['budget'])
    assert (dst / 'jaspar.txt').exists() and (dst / 'design.json').exists() and (dst / 'README.txt').exists()
    assert not list((dst / 'results').rglob('*.pdf')) and not (dst / 'results' / 'marginalize' / 'store' / 'backgrounds').exists()
    cfg2 = C.load(dst / 'config.toml')
    assert '/' not in (dst / 'config.toml').read_text().split('[run]')[1].split('[')[0]
    assert all(str(v).startswith(str(dst)) for v in (cfg2['attributions']['root'], cfg2['jaspar']['meme'], cfg2['marginalize']['store']))

    moved = tmp_path / 'elsewhere'
    (dst).rename(moved)                                                      # the folder is self-contained
    an = Analysis(moved / 'config.toml')
    assert V.motif_table(an).shape == mt.reset_index().shape
    avail = V.available_regions(an)
    assert avail == set(picked['coord']) and len(avail) == cfg2['export']['n_regions_with_attributions']
    assert V.region(an, picked['coord'].iat[0]).seqlets
    assert V.pair_table(an).shape[0] == len(an.design.pairs('pair_spacing'))
    with pytest.raises(KeyError):
        V.region(an, next(c for c in V.regions_with_seqlets(an)['coord'] if c not in avail))

    testing = pytest.importorskip('streamlit.testing.v1')
    monkeypatch.setenv('DIFFGRAMMAR_CONFIG', str(moved / 'config.toml'))
    at = testing.AppTest.from_file(str(Path(V.__file__).parent / 'app.py'), default_timeout=120)
    at.run()
    c = int(picked['cluster'].iat[0])                                        # a motif the export kept regions of
    key = V.group_table(an, 'subfamily').pipe(lambda t: t.loc[t['clusters'].map(lambda cl: c in cl), 'key'].iat[0])
    at.session_state['groups_subfamily'] = {'selection': {'row': [{'key': key}]}}
    at.button_group(key='page').set_value('Families')
    at.run()
    at.button_group(key=f'fam_cluster_subfamily_{key}').set_value(c)
    at.run()
    assert not at.exception and any('have their attributions in this folder' in x.value for x in at.caption)
    regs = V.motif_regions(an, c)
    kept = V.has_tracks(an, regs['coord']).to_numpy()
    for coord, has in ((regs['coord'][kept].iat[0], True), *([(regs['coord'][~kept].iat[0], False)] if (~kept).any() else [])):
        at.session_state[f'map_{c}'] = {'selection': {'pick': [{'coord': coord}]}}
        at.run()
        assert not at.exception
        assert any(m.value.startswith(f'#### {coord}') for m in at.markdown) if has else \
            any('not in this folder' in i.value for i in at.info)
    for page in ('Summary', 'Co-occurrence', 'Effects', 'Pair effects'):
        at.button_group(key='page').set_value(page)
        at.run()
        assert not at.exception, page


def test_region_browser_tables(an):
    from diffgrammar.view import data as V
    reg = V.region_table(an)
    meta = V.seqlet_meta(an)
    assert len(reg) == meta['coord'].nunique() and reg['coord'].is_unique
    strongest = meta.loc[meta['mot_max'].abs().groupby(meta['coord']).idxmax()].set_index('coord')
    r = reg.set_index('coord')
    assert (r['cluster'] == strongest['cluster'].reindex(r.index)).all()                  # dominant = strongest seqlet
    labels = V.motif_labels(an).set_index('cluster')
    assert set(V.motif_labels(an, 'cluster')['key']) == {f'cl{c}' for c in an.clusters['cluster']}
    pos = V.similarity_positions(an)
    assert set(pos['key']) == set(labels['key']) and pos['pos'].between(0, 1).all()


def test_explorer_graph_and_counts(an):
    import json
    from diffgrammar.view import data as V
    g = V.network_graph(an, min_regions=1, min_shared=1)
    json.dumps(g)                                                                 # what the component receives
    ids = {n['id'] for n in g['nodes']}
    assert {f'c:{s}' for s in g['sets']} <= ids and set(g['start']) <= ids
    assert all(e['from'] in ids and e['to'] in ids for e in g['edges'])
    rk = V.region_keys(an).set_index('coord')
    assert sum(n['kind'] == 'region' for n in g['nodes']) == len(rk)
    pc = V.pair_counts(an)
    assert (pc['shared'] <= pc[['a_regions', 'b_regions']].min(axis=1)).all()
    use = V.motif_usage(an)
    assert use['share'].between(0, 1).all()
    for n in g['nodes']:
        if n['kind'] == 'motif':
            assert all(n['key'] in rk.loc[c, 'keys'] for s, coords in n['regions'].items() for c in coords)
    co = [e for e in g['edges'] if e['kind'] == 'co']
    assert len(co) == len(pc)                                   # with min_shared=1 every counted pair is an edge
    for e in co:
        row = pc[(pc['set_name'] == e['set']) & (pc['a'] == e['a']) & (pc['b'] == e['b'])].iloc[0]
        assert e['shared'] == row['shared'] and e['dashes'] == bool(row['shared'] < row['expected'])
        assert set(e['regions']) <= set(V.pair_regions(an, 'subfamily', e['set'], e['a'], e['b'])['coord'])
        assert len(V.site_distances(an, 'subfamily', e['set'], e['a'], e['b'])) >= e['shared']
    m = next(n for n in g['nodes'] if n['kind'] == 'motif')
    coord = next(v for v in m['regions'].values() if v)[0]
    site = V.anchor_site(an, coord, m['key'])
    assert site is not None and site['coord'] == coord and site['start'] <= site['centre'] <= site['end']
    assert V.anchor_site(an, coord, 'no such key') is None
    assert isinstance(V.marginalized_pairs_for(an, m['key'], m['key']), list)


def test_partners_and_pair_regions(an):
    from diffgrammar.view import data as V
    use = V.motif_usage(an)
    x = use.groupby('key')['regions'].sum().idxmax()
    pt = V.partners_of(an, 'subfamily', x)
    assert (pt['shared'] <= pt['x_regions']).all() and set(pt['set_name']) <= set(an.sets)
    alone = pt[pt['partner'] == 'alone']
    rk = V.region_keys(an).set_index('coord')
    for r in alone.itertuples():
        assert r.shared == int((rk[rk['set_name'] == r.set_name]['keys'].map(lambda ks: set(ks) == {x})).sum())
    t = V.pair_region_table(an, 'subfamily', None, x, 'alone')
    assert len(t) == alone['shared'].sum() and 'distance' not in t and (t['x_end'] > t['x_start']).all()
    assert (t['x_strength'].diff().dropna() <= 0).all() and t['nearest'].isna().all()   # strongest first, nothing else
    iso = V.pair_region_table(an, 'subfamily', None, x, 'alone', max_dist=20)
    assert set(t['coord']) <= set(iso['coord'])                                        # alone in the region: alone within 20 bp
    assert (iso['nearest'].isna() | (iso['nearest'].abs() > 20)).all()
    for r in pt[pt['partner'] != 'alone'].itertuples():
        full = V.pair_region_table(an, 'subfamily', r.set_name, x, r.partner)
        assert len(full) == r.shared and np.isclose(full['distance'], full['p_centre'] - full['x_centre']).all()
        near = V.pair_region_table(an, 'subfamily', r.set_name, x, r.partner, max_dist=20)
        assert set(near['coord']) <= set(full['coord']) and (near['distance'].abs() <= 20).all()


def test_pair_stats_shuffle_null(an):
    import itertools
    from diffgrammar.view import data as V
    ps = V.pair_stats(an)
    assert {'shared', 'expected', 'log2_ratio', 'p', 'q', 'pct', 'n_regions'} <= set(ps.columns)
    rk = V.region_keys(an)
    for s, mine in ps.groupby('set_name'):                                  # the toy has one motif per class: no pairs
        g = rk[rk['set_name'] == s]
        obs = pd.Series([pr for ks in g['keys'] for pr in itertools.combinations(sorted(set(ks)), 2)]).value_counts()
        assert mine['n_regions'].iat[0] == len(g)
        assert all(r.shared == obs.get((r.a, r.b), 0) for r in mine.itertuples())
    assert len(V.pair_counts(an)) == int((ps['shared'] > 0).sum())


def test_pair_stats_finds_a_planted_pair(monkeypatch):
    import itertools
    from diffgrammar.view import data as V
    rng = np.random.default_rng(0)
    rows = []

    def region(set_name, i, sites):
        rows.extend({'set_name': set_name, 'coord': f'{set_name}:{i}', 'cluster': int(c), 'mot_max': 1.0,
                     'start': int(x), 'end': int(x) + 6} for c, x in sites)
    for i in range(60):
        region('planted', i, [(0, 10), (1, 20)])                           # A and B always together, 4 bp apart
    for i in range(60, 160):
        region('planted', i, zip(rng.integers(2, 4, 2), rng.integers(0, 180, 2)))      # C and D at random
    for i in range(160, 300):
        region('planted', i, [(rng.integers(0, 4), 50)])                   # single sites of any motif
    for i in range(300):
        k = int(rng.integers(1, 4))
        region('random', i, zip(rng.integers(0, 4, k), rng.integers(0, 180, k)))       # no structure at all
    for i in range(50):
        region('ignored', i, [(0, 10), (2, 40)])                           # a class outside the report
    meta = pd.DataFrame(rows)
    meta['idx'] = np.arange(len(meta))
    labels = pd.DataFrame({'cluster': [0, 1, 2, 3], 'key': list('ABCD'), 'label': list('ABCD'), 'full': list('ABCD'),
                           'n_seqlets': [1, 1, 1, 1]})

    class Run:                                                             # what pair_stats reads from an Analysis
        sets = ['planted', 'random']
        _cache: dict = {}

        def _get(self, key, load, static=False):
            if key not in self._cache:
                self._cache[key] = load()
            return self._cache[key]
    monkeypatch.setattr(V, 'motif_labels', lambda an, level='subfamily': labels)
    monkeypatch.setattr(V, 'seqlet_meta', lambda an: meta)
    in_repeat = pd.Series(np.where(meta['cluster'] <= 1, 1.0, 0.0), index=meta['idx'])    # A and B sites sit in repeats
    monkeypatch.setattr(V, 'seqlet_repeat_fraction', lambda an: in_repeat)
    run = Run()
    ps = V.pair_stats(run)
    assert set(ps['set_name']) == {'planted', 'random'}                    # the report's classes only
    t = ps.set_index(['set_name', 'a', 'b'])
    ab = t.loc[('planted', 'A', 'B')]
    assert ab['shared'] == 60 and ab['log2_ratio'] > 1 and ab['status'] == 'passes' and ab['median_gap'] == 4
    assert ab['n_perm'] == V.cooc_summary(run).set_index('set_name').loc['planted', 'n_perm']   # never as extreme by chance
    assert np.isclose(ab['p'], 2 / (ab['n_perm'] + 1)) and ab['q'] <= 0.05
    assert ab['repeat_share'] == 1.0 and t.loc[('planted', 'C', 'D'), 'repeat_share'] == 0.0
    assert t.loc[('planted', 'A', 'C'), 'shared'] == 0 and t.loc[('planted', 'A', 'C'), 'log2_ratio'] < 0
    assert (t.loc['random', 'status'] != 'passes').all()                   # nothing where there is nothing
    mot = V.cooc_motifs(run).set_index(['set_name', 'key'])
    assert mot.loc[('planted', 'A'), 'selected'] and not mot.loc['random', 'selected'].any()
    # the exact chance equals the mean of an independent shuffle within regions of equal seqlet count
    for cls in ('planted', 'random'):
        g = meta[meta['set_name'] == cls].reset_index(drop=True)
        n_r = g.groupby('coord')['cluster'].transform('size').clip(upper=4).to_numpy()
        blocks = [np.flatnonzero(n_r == v) for v in np.unique(n_r)]
        labs, acc, R = g['cluster'].to_numpy(), {}, 1000
        for _ in range(R):
            kk = labs.copy()
            for b in blocks:
                kk[b] = labs[b][rng.permutation(len(b))]
            per = pd.Series(kk).groupby(g['coord'].to_numpy()).agg(lambda v: tuple(sorted(set(v))))
            for pr in itertools.chain.from_iterable(itertools.combinations(x, 2) for x in per):
                acc[pr] = acc.get(pr, 0) + 1
        for (a, b), c in acc.items():
            assert abs(t.loc[(cls, 'ABCD'[a], 'ABCD'[b]), 'expected'] - c / R) < 4 * np.sqrt(max(c / R, 0.01) / R) + 0.02
    w = V.pair_wide(run)
    assert w.set_index(['a', 'b']).loc[('A', 'B'), 'more_in'] == ('planted',)
    d = V.pair_differential(run).set_index(['a', 'b'])
    assert d.loc[('A', 'B'), 'prefers'] == 'planted'                       # more together where it was planted
    assert d.loc[('A', 'C'), 'prefers'] == 'random'                        # A and C are kept apart in the planted class


def _fake_run(monkeypatch, meta, n_keys, sets=('S',), cfg=None, out=None):
    """What pair_stats reads from an Analysis, for a seqlet table with motifs (clusters) 0..n_keys-1."""
    from diffgrammar.view import data as V
    keys = [f'k{i}' for i in range(n_keys)]
    labels = pd.DataFrame({'cluster': range(n_keys), 'key': keys, 'label': keys, 'full': keys, 'n_seqlets': 1})

    class Run:
        def __init__(self):
            self.sets, self.cfg, self._cache = list(sets), cfg or {}, {}
            if out is not None:
                self.out = out

        def _get(self, key, load, static=False):
            if key not in self._cache:
                self._cache[key] = load()
            return self._cache[key]
    monkeypatch.setattr(V, 'motif_labels', lambda an, level='subfamily': labels)
    monkeypatch.setattr(V, 'seqlet_meta', lambda an: meta)
    monkeypatch.setattr(V, 'seqlet_repeat_fraction', lambda an: None)
    return Run


def _null_meta(rng, n_keys=8, n_regions=400, set_name='S'):
    """Regions of 1 to 5 seqlets whose motifs are drawn independently, at unequal frequencies: no pair beyond chance."""
    freq = rng.dirichlet(np.full(n_keys, 0.7))
    rows = [{'set_name': set_name, 'coord': f'r{r}', 'cluster': int(c), 'mot_max': 1.0, 'start': 20 * j, 'end': 20 * j + 6}
            for r in range(n_regions) for j, c in enumerate(rng.choice(n_keys, int(rng.choice([1, 2, 2, 3, 3, 4, 5])), p=freq))]
    return pd.DataFrame(rows).assign(idx=lambda d: np.arange(len(d)))


def test_cooccurrence_p_values_are_calibrated_without_signal(monkeypatch):
    from diffgrammar.view import data as V
    rng = np.random.default_rng(7)
    ps, any_pass = [], 0
    for _ in range(30):
        Run = _fake_run(monkeypatch, _null_meta(rng), 8)
        t = V.pair_stats(Run(), 'cluster')
        ps.append(t.loc[t['tested'], 'p'].to_numpy())
        any_pass += int((t['status'] == 'passes').any())
    p = np.concatenate(ps)
    assert len(p) > 500 and np.isfinite(p).all()
    for c in (0.01, 0.05, 0.2, 0.5):
        assert np.mean(p <= c) <= c + 0.02                                 # uniform or conservative
    assert np.mean(p <= 0.5) > 0.3                                         # but not degenerate
    assert any_pass <= 3                                                   # global null: FDR is the share of sets with a pass


def test_cooccurrence_left_out_pairs_are_not_tested_and_cost_no_correction(monkeypatch):
    from diffgrammar.view import data as V
    meta = _null_meta(np.random.default_rng(3), n_keys=10)
    for e_min in (1.0, 6.0):
        Run = _fake_run(monkeypatch, meta, 10, cfg={'cooccurrence': {'min_expected': e_min}})
        run = Run()
        ps = V.pair_stats(run, 'cluster')
        low = ps['expected'] < e_min
        assert (ps['tested'] == ~low).all() and (ps.loc[low, 'status'] == 'not tested').all()
        assert ps.loc[low, ['p', 'q', 'q_a', 'q_b']].isna().all().all() and ps.loc[~low, 'p'].notna().all()
        sm = V.cooc_summary(run, 'cluster').iloc[0]
        assert sm['n_tested'] == (~low).sum() and sm['n_left_out'] == low.sum() and sm['p05_by_chance'] == 0.05 * sm['n_tested']
        assert np.allclose(ps.loc[~low, 'by_chance'], ps.loc[~low, 'p'] * sm['n_tested'])


def test_stagewise_tests_partners_only_within_motifs_that_pass():
    from diffgrammar.view import data as V
    a = np.array(['A', 'A', 'A', 'B', 'B', 'C'])
    b = np.array(['B', 'C', 'D', 'C', 'D', 'D'])
    p = np.array([1e-5, 0.6, 0.7, 0.04, 0.5, 0.9])                        # one strong pair, A-B
    q_a, q_b, mot = V._stagewise(a, b, p, 0.05)
    mot = mot.set_index('key')
    assert mot.loc['A', 'selected'] and mot.loc['B', 'selected'] and not mot.loc[['C', 'D'], 'selected'].any()
    assert np.isclose(mot.loc['A', 'p'], 3 * 1e-5)                         # Simes over A's three pairs
    R, K = 2, 4
    assert np.isclose(q_a[0], min(1, 3 * 1e-5 * K / R)) and np.isclose(q_b[0], min(1, 3 * 1e-5 * K / R))
    assert np.isnan(q_a[5]) and np.isnan(q_b[5])                           # C-D: neither motif selected
    assert np.isclose(q_a[3], 0.12) and np.isnan(q_b[3])                   # B-C: in B's list BH 0.06 x K / R; C not selected


def test_cooccurrence_p_values_are_saved_and_read_back(monkeypatch, tmp_path):
    from diffgrammar.view import data as V
    meta = _null_meta(np.random.default_rng(5))
    Run = _fake_run(monkeypatch, meta, 8, out=tmp_path)
    first = V.pair_stats(Run(), 'cluster')
    assert (tmp_path / V.COOC_CACHE / 'cooccurrence_cluster.parquet').exists()

    def no_shuffles(*a, **k):
        raise AssertionError('recomputed although the cache matches')
    real = V._perm_tails
    monkeypatch.setattr(V, '_perm_tails', no_shuffles)
    again = V.pair_stats(Run(), 'cluster')                                 # a new session: read from the run directory
    pd.testing.assert_frame_equal(first, again)
    monkeypatch.setattr(V, '_perm_tails', real)
    Run = _fake_run(monkeypatch, meta.assign(cluster=meta['cluster'][::-1].to_numpy()), 8, out=tmp_path)
    changed = V.pair_stats(Run(), 'cluster')                               # other seqlets: the fingerprint differs
    assert not np.allclose(changed['expected'], first['expected'])
    Run = _fake_run(monkeypatch, meta, 8, out=tmp_path, cfg={'cooccurrence': {'seed': 0}})
    pd.testing.assert_frame_equal(V.pair_stats(Run(), 'cluster'), first)   # same seed, same numbers


def test_significant_pairs_one_list_across_classes(monkeypatch):
    from diffgrammar.view import data as V
    rng = np.random.default_rng(11)
    planted = _null_meta(rng, set_name='P')
    extra = [{'set_name': 'P', 'coord': f'x{i}', 'cluster': c, 'mot_max': 1.0, 'start': 30 * j, 'end': 30 * j + 6}
             for i in range(50) for j, c in enumerate((0, 1))]                # k0 and k1 together in 50 more regions
    meta = pd.concat([planted, pd.DataFrame(extra), _null_meta(rng, set_name='N')], ignore_index=True)
    meta['idx'] = np.arange(len(meta))
    Run = _fake_run(monkeypatch, meta, 8, sets=('P', 'N'))
    run = Run()
    sig = V.significant_pairs(run, 'cluster')
    ps = V.pair_stats(run, 'cluster')
    assert len(sig) == (ps['status'] == 'passes').sum() and ((sig['set_name'] == 'P') & (sig['a'] == 'k0') & (sig['b'] == 'k1')).any()
    assert (sig['q'].diff().dropna() >= 0).all() and sig['found_by'].str.len().gt(0).all()
    w = V.pair_wide(run, 'cluster').set_index(['a', 'b'])
    assert 'P' in w.loc[('k0', 'k1'), 'more_in']


def _complexity_meta(rng, set_name, sizes, size_p, freq, n_regions=700, plant=0):
    """Regions of `sizes` seqlets drawn with `size_p`, motifs drawn independently with `freq`; in the first `plant`
    regions of two seqlets or more, the first two become k0 and k1."""
    rows = []
    for r in range(n_regions):
        ks = rng.choice(len(freq), int(rng.choice(sizes, p=size_p)), p=freq)
        if plant and len(ks) >= 2:
            ks[:2], plant = (0, 1), plant - 1
        rows += [{'set_name': set_name, 'coord': f'{set_name}{r}', 'cluster': int(c), 'mot_max': 1.0, 'start': 20 * j,
                  'end': 20 * j + 6} for j, c in enumerate(ks)]
    return pd.DataFrame(rows)


SIMPLE, BUSY = ([1, 2, 3], [0.55, 0.3, 0.15]), ([1, 2, 3, 4, 6, 8], [0.1, 0.15, 0.25, 0.2, 0.18, 0.12])


def test_pair_differential_is_woolf_on_the_two_tables(monkeypatch):
    from scipy.stats import norm
    from diffgrammar.view import data as V
    rng = np.random.default_rng(21)
    freq = rng.dirichlet(np.full(8, 2.0))
    meta = pd.concat([_complexity_meta(rng, 'A', *SIMPLE, freq), _complexity_meta(rng, 'B', *BUSY, freq)], ignore_index=True)
    Run = _fake_run(monkeypatch, meta.assign(idx=np.arange(len(meta))), 8, sets=('A', 'B'),
                    cfg={'cooccurrence': {'max_permutations': 500}})
    run = Run()
    d = V.pair_differential(run, 'cluster')
    ps = V.pair_stats(run, 'cluster').set_index(['set_name', 'a', 'b'])
    assert d.attrs['sets'] == ['A', 'B'] and d['tested'].any() and not d['tested'].all()
    for _, r in d.iterrows():                                              # by hand, in natural logs
        lor, var, smallest = [], [], []
        for s in 'AB':
            x = ps.loc[(s, r['a'], r['b'])]
            n, na, nb, k = x['n_regions'], x['a_regions'], x['b_regions'], x['shared']
            cells = np.array([k, na - k, nb - k, n - na - nb + k], float)
            assert (cells == [r[f'shared|{s}'], r[f'a_only|{s}'], r[f'b_only|{s}'], r[f'neither|{s}']]).all()
            c = cells + 0.5
            lor.append(np.log(c[0] * c[3] / (c[1] * c[2])))
            var.append((1 / c).sum())
            smallest.append(min(na * nb, na * (n - nb), (n - na) * nb, (n - na) * (n - nb)) / n)
        assert np.isclose(r['diff'], (lor[1] - lor[0]) / np.log(2))
        assert r['tested'] == (min(smallest) >= 5)                         # every cell expected under independence >= 5
        if r['tested']:
            assert np.isclose(r['p'], 2 * norm.sf(abs(lor[1] - lor[0]) / np.sqrt(sum(var))))
    t = d[d['tested']]
    assert np.allclose(t['q'], V._bh(t['p'].to_numpy())) and (t['p'].diff().dropna() >= 0).all()


def test_pair_differential_holds_its_level_when_the_classes_match(monkeypatch):
    from diffgrammar.view import data as V
    rng = np.random.default_rng(3)
    p = []
    for _ in range(12):                    # no pairing; both classes drawn the same way
        freq = rng.dirichlet(np.full(8, 2.0))
        meta = pd.concat([_complexity_meta(rng, 'A', *BUSY, freq), _complexity_meta(rng, 'B', *BUSY, freq)], ignore_index=True)
        Run = _fake_run(monkeypatch, meta.assign(idx=np.arange(len(meta))), 8, sets=('A', 'B'),
                        cfg={'cooccurrence': {'max_permutations': 200}})
        d = V.pair_differential(Run(), 'cluster')
        p.append(d.loc[d['tested'], 'p'].to_numpy())
    p = np.concatenate(p)
    assert len(p) > 150 and np.mean(p <= 0.05) <= 0.07 and np.mean(p <= 0.5) > 0.3


def test_pair_differential_finds_a_pair_planted_in_one_class(monkeypatch):
    from diffgrammar.view import data as V
    rng = np.random.default_rng(4)
    freq = np.full(10, 0.1)
    meta = pd.concat([_complexity_meta(rng, 'A', *BUSY, freq), _complexity_meta(rng, 'B', *BUSY, freq, plant=120)],
                     ignore_index=True).assign(idx=lambda t: np.arange(len(t)))
    Run = _fake_run(monkeypatch, meta, 10, sets=('A', 'B'), cfg={'cooccurrence': {'max_permutations': 500}})
    d = V.pair_differential(Run(), 'cluster').set_index(['a', 'b'])
    ab = d.loc[('k0', 'k1')]
    assert ab['tested'] and ab['prefers'] == 'B' and ab['q'] <= 0.05 and ab['diff'] > 1
    others = d[[('k0' not in i) and ('k1' not in i) for i in d.index]]
    assert len(others) > 20 and (others['prefers'] == '').all()            # pairs the plant does not touch: no difference


def test_pair_contingency_reads_the_pair_from_either_motif(monkeypatch):
    from diffgrammar.view import data as V
    rng = np.random.default_rng(8)
    meta = pd.concat([_complexity_meta(rng, 'A', *SIMPLE, np.full(4, 0.25), 200),
                      _complexity_meta(rng, 'B', *BUSY, np.full(4, 0.25), 200)], ignore_index=True)
    Run = _fake_run(monkeypatch, meta.assign(idx=np.arange(len(meta))), 4, sets=('A', 'B'),
                    cfg={'cooccurrence': {'max_permutations': 500}})
    run = Run()
    one, other = V.pair_contingency(run, 'cluster', 'k0', 'k2'), V.pair_contingency(run, 'cluster', 'k2', 'k0')
    assert list(one['set_name']) == ['A', 'B'] and V.pair_contingency(run, 'cluster', 'k1', 'k1').empty
    assert (one[['both', 'x_only', 'y_only', 'neither']].sum(axis=1) == one['n_regions']).all()
    assert (one['x_only'] == other['y_only']).all() and (one['both'] == other['both']).all()
    assert np.allclose(one['log2_or'], other['log2_or'])                   # an odds ratio reads the same from either side
    d = V.pair_differential(run, 'cluster').set_index(['a', 'b']).loc[('k0', 'k2')]
    assert np.allclose(one['log2_or'], [d['log2_or|A'], d['log2_or|B']])


def test_pair_differential_counts_every_region_of_the_report(monkeypatch):
    from types import SimpleNamespace
    from diffgrammar.view import data as V
    rng = np.random.default_rng(6)
    meta = pd.concat([_complexity_meta(rng, 'A', *BUSY, np.full(6, 1 / 6), 400),
                      _complexity_meta(rng, 'B', *BUSY, np.full(6, 1 / 6), 400)], ignore_index=True)
    Run = _fake_run(monkeypatch, meta.assign(idx=np.arange(len(meta))), 6, sets=('A', 'B'),
                    cfg={'cooccurrence': {'max_permutations': 200}, 'report': {'denominator': 'attributed'}})
    plain = V.pair_differential(Run(), 'cluster')                          # no threshold table: regions with a seqlet
    assert not plain.attrs['all_regions']
    run = Run()
    empty = {'A': 150, 'B': 50}                                            # attributed regions where nothing was called
    rows = [(s, c) for s in 'AB' for c in meta.loc[meta['set_name'] == s, 'coord'].unique()]
    rows += [(s, f'{s}empty{i}') for s, n in empty.items() for i in range(n)]
    run.thresholds = pd.DataFrame(rows, columns=['set_name', 'coord']).assign(contrast='c')
    run.contrast = SimpleNamespace(name='c')
    assert V.class_regions(run) == {'A': 550, 'B': 450}
    d = V.pair_differential(run, 'cluster')
    assert d.attrs['all_regions']
    d, plain = d.set_index(['a', 'b']), plain.set_index(['a', 'b']).reindex(d.set_index(['a', 'b']).index)
    for s in 'AB':
        assert (d[f'neither|{s}'] - plain[f'neither|{s}'] == empty[s]).all() and (d[f'shared|{s}'] == plain[f'shared|{s}']).all()
        assert (d[f'n_regions|{s}'] == 400 + empty[s]).all()
    ct = V.pair_contingency(run, 'cluster', 'k0', 'k1')
    assert list(ct['n_regions']) == [550, 450] and list(ct['neither']) == [d.loc[('k0', 'k1'), f'neither|{s}'] for s in 'AB']


def test_differential_volcano_splits_each_marker_between_its_motifs(monkeypatch):
    from diffgrammar.view import data as V
    from diffgrammar.view import figures as F
    rng = np.random.default_rng(4)
    freq = np.full(10, 0.1)
    meta = pd.concat([_complexity_meta(rng, 'A', *BUSY, freq), _complexity_meta(rng, 'B', *BUSY, freq, plant=120)],
                     ignore_index=True).assign(idx=lambda t: np.arange(len(t)))
    run = _fake_run(monkeypatch, meta, 10, sets=('A', 'B'), cfg={'cooccurrence': {'max_permutations': 200}})()
    d = V.pair_differential(run, 'cluster')
    n_hits = int((d['q'] <= 0.05).sum())
    ax = F.differential_volcano(run, 'cluster', ('#1f77b4', '#d62728')).axes[0]
    halves = [line for line in ax.lines if line.get_fillstyle() in ('left', 'right')]
    assert n_hits >= 1 and len(halves) == 2 * n_hits                       # one half per motif of each pair that differs
    assert f'{n_hits} of {int(d["tested"].sum())} compared pairs' in ax.get_title()


MOTIFS = {'kA': 'GATTACAGCT', 'kB': 'CCGTAGGTAC', 'kC': 'TTGCAAGCGA'}


def _pwm(consensus: str) -> np.ndarray:
    """A probability matrix (length, 4) that all but spells `consensus`."""
    return np.array([[0.94 if b == base else 0.02 for b in 'ACGT'] for base in consensus])


def test_scan_leaves_out_matrices_too_short_to_reach_the_threshold():
    from diffgrammar.sequence import one_hot
    from diffgrammar import scan as SC
    rng = np.random.default_rng(3)
    seqs = [''.join(rng.choice(list('ACGT'), 250)) for _ in range(20)]
    seqs = [s[:100] + 'TTCC' + s[104:] for s in seqs]
    short = np.array([[0.964 if b == base else 0.0119 for b in 'ACGT'] for base in 'TTCC'])
    short /= short.sum(1, keepdims=True)                     # memelite gives its exact matches p = 0, yet 4^-4 > 1e-4
    assert SC.reachable({'s': short.T, 'l': _pwm(MOTIFS['kA']).T}, 1e-4).keys() == {'l'}
    assert SC.scan(np.stack([one_hot(s).T for s in seqs]), {'s': short.T}, 1e-4).empty


def test_cluster_matrix_keeps_its_informative_columns():
    from diffgrammar import scan as SC
    flat, gap = np.full((2, 4), 0.25), np.array([[0.3, 0.3, 0.2, 0.2]])
    core = np.eye(4)[[0, 1, 2]]
    pfm = np.vstack([flat * 0.3, flat, core, gap, core, flat])            # an edge few members reach, flanks, a gap
    m = SC.cluster_pwm(pfm)
    assert m.shape == (4, 7) and np.allclose(m.sum(0), 1)                  # core, gap, core: the gap stays
    assert (m.argmax(0) == [0, 1, 2, 0, 0, 1, 2]).all() and m.max() < 1     # the prior keeps every base possible
    assert SC.cluster_pwm(np.vstack([flat, flat])) is None


def test_cluster_frequencies_read_the_bases_around_the_seqlets(an):
    from diffgrammar import cli
    from diffgrammar.cluster import member_consensus
    from diffgrammar.seqlets import SeqletCollection
    from diffgrammar.sequence import one_hot
    pfms = an.pfms
    ids = an.clusters['cluster'].astype(int).tolist()
    assert set(pfms) == set(ids) and (an.out / 'cluster_consensus' / f'sequence_cl{ids[0]:03d}.npy').exists()
    for c in ids:
        assert pfms[c].shape == (len(an.consensus[c]) + 2 * cli.PFM_FLANK, 4) and pfms[c].sum(1).max() <= 1 + 1e-6
    clustered = cli._with_sequences(an.cfg, SeqletCollection.load(cli._clustered(an.cfg, an.out)))
    aligned = clustered.contributions() if cli._run_cwm(an.out) == 'contribution' else clustered
    bases = SeqletCollection(meta=clustered.meta, cwm_offsets=clustered.cwm_offsets,
                             cwm_buffer=one_hot(''.join(clustered.meta['seq'])).astype(np.float32))
    inside = member_consensus(aligned, bases, clustered.meta['cluster'], ids, [an.consensus[c] for c in ids], device='cpu')
    f = cli.PFM_FLANK
    for c, own in zip(ids, inside):                         # the seqlets' own bases, and more around them
        assert (pfms[c][f:f + len(own)] >= own - 1e-6).all()


def test_scan_finds_the_sites_of_a_matrix_on_both_strands():
    from diffgrammar.sequence import one_hot
    from diffgrammar import scan as SC
    rng = np.random.default_rng(2)
    seqs = [''.join(rng.choice(list('ACGT'), 120)) for _ in range(6)]
    rc = MOTIFS['kA'][::-1].translate(str.maketrans('ACGT', 'TGCA'))
    seqs[1] = seqs[1][:30] + MOTIFS['kA'] + seqs[1][40:]                  # forward at 30
    seqs[4] = seqs[4][:70] + rc + seqs[4][80:]                            # reverse at 70
    hits = SC.scan(np.stack([one_hot(s).T for s in seqs]), {'A': _pwm(MOTIFS['kA']).T}, 1e-4)
    got = {(r.seq, r.start, r.strand) for r in hits.itertuples()}
    assert {(1, 30, '+'), (4, 70, '-')} <= got and len(got) <= 4
    assert SC.central('chr1:100-350', 2048) == slice(0, 2048)             # no window: the whole input
    assert SC.central('chr1:100-350', 2048, 250) == slice(899, 1149)      # the called interval alone
    assert SC.central('peak_7', 300, 100) == slice(100, 200)


def _scan_run(monkeypatch, rng):
    """A two-class run whose regions carry kA and kB in their sequence: together in class B, apart in class A."""
    from types import SimpleNamespace
    from diffgrammar.view import data as V
    seqs, rows = {}, []

    def region(set_name, i, motifs, flank=None):
        s = list(''.join(rng.choice(list('ACGT'), 300)))
        for j, k in enumerate(motifs):                                    # inside the central 100 bp (100-200)
            s[110 + 40 * j:120 + 40 * j] = MOTIFS[k]
        if flank:
            s[10:20] = MOTIFS[flank]                                      # outside it: scanned only by default
        coord = f'chr1:{1000 * len(rows) + 100}-{1000 * len(rows) + 200}'
        seqs[coord] = ''.join(s)
        rows.append((set_name, coord))
    for set_name, plan in (('A_high', {('kA',): 30, ('kB',): 30, ('kA', 'kB'): 5, (): 85}),
                           ('B_high', {('kA',): 10, ('kB',): 10, ('kA', 'kB'): 40, (): 90})):
        for motifs, n in plan.items():
            for i in range(n):
                region(set_name, i, motifs, flank='kB' if not motifs else None)
    labels = pd.DataFrame({'cluster': [0, 1, 2], 'key': list(MOTIFS), 'label': list(MOTIFS), 'full': list(MOTIFS),
                           'n_seqlets': 1})
    monkeypatch.setattr(V, 'motif_labels', lambda an, level='subfamily': labels)
    monkeypatch.setattr(V, '_sequence_reader', lambda an: seqs.__getitem__)

    class Run:
        sets, contrast = ['A_high', 'B_high'], SimpleNamespace(name='c')
        cfg = {'cooccurrence': {'max_permutations': 200}, 'report': {'denominator': 'attributed'}}
        thresholds = pd.DataFrame(rows, columns=['set_name', 'coord']).assign(contrast='c')
        jaspar = (['MA1', 'MA2', 'MA3'], ['A', 'B', 'C'], [_pwm(MOTIFS[k]) for k in MOTIFS])
        families = pd.DataFrame({'cluster': [0, 1, 2], 'matrix_id': ['MA1', 'MA2', 'MA3']})

        def __init__(self):
            self._cache = {}

        def _get(self, key, load, static=False):
            if key not in self._cache:
                self._cache[key] = load()
            return self._cache[key]
    return Run()


def test_scanned_motifs_feed_the_same_tables(monkeypatch):
    from diffgrammar.view import data as V
    run = _scan_run(monkeypatch, np.random.default_rng(9))
    sites = V.motif_sites(run, 'subfamily', 'scan')
    assert {'set_name', 'coord', 'key', 'start', 'end', 'idx'} <= set(sites.columns)
    assert sites['start'].between(0, 300).all()                           # the whole input, in input coordinates
    assert (sites['start'] < 100).any()                                   # the flank sites, scanned by default
    found = sites.drop_duplicates(['coord', 'key']).groupby(['set_name', 'key']).size()
    assert found[('B_high', 'kA')] >= 50 and found[('A_high', 'kB')] >= 35   # the planted sites (plus a few by chance)
    run.cfg['cooccurrence']['scan_window'] = 100                           # the rest: the called interval alone, so
    narrow = V.motif_sites(run, 'subfamily', 'scan')                       # the flank decoys stay out of the tables
    assert narrow['start'].between(100, 200).all() and len(narrow) < len(sites)
    flat = np.full((3, 4), 0.25)                                          # a cluster's frequencies: its motif in flanks
    run.pfms = {c: np.vstack([flat, _pwm(MOTIFS[k]), flat]) for c, k in enumerate(MOTIFS)}
    by_cluster = V.motif_sites(run, 'cluster', 'scan')                    # each cluster scanned with its own matrix
    assert set(by_cluster['matrix']) <= {'cl0', 'cl1', 'cl2'} and set(by_cluster['key']) <= set(MOTIFS)
    found_cl = by_cluster.drop_duplicates(['coord', 'key']).groupby(['set_name', 'key']).size()
    assert found_cl[('B_high', 'kA')] >= 50 and found_cl[('A_high', 'kB')] >= 35
    assert (by_cluster['end'] - by_cluster['start'] == 10).all()           # the flat flanks are not part of it
    d = V.pair_differential(run, 'subfamily', 'scan').set_index(['a', 'b'])
    ab = d.loc[('kA', 'kB')]
    assert d.attrs['source'] == 'scan' and ab['tested'] and ab['prefers'] == 'B_high' and ab['diff'] > 3
    assert ab['shared|B_high'] >= 40 and ab['shared|A_high'] >= 5
    ct = V.pair_contingency(run, 'subfamily', 'kA', 'kB', 'scan')
    assert list(ct['both']) == [ab['shared|A_high'], ab['shared|B_high']]


def test_pair_regression_is_read_from_the_run_and_drawn(tmp_path):
    import json
    from diffgrammar.view import data as V
    from diffgrammar.view import figures as F

    class Run:
        out, label_a, label_b = tmp_path, 'A', 'B'

        def __init__(self):
            self._cache = {}

        def _get(self, key, load, static=False):
            return self._cache.setdefault(key, load())
    assert V.pair_regression(Run()).empty                                  # no step, no section
    d = tmp_path / 'pair_regression' / 'scan'
    d.mkdir(parents=True)
    pd.DataFrame({'a': ['k0', 'k0', 'k1'], 'b': ['k1', 'k2', 'k2'], 'a_label': ['X', 'X', 'Y'], 'b_label': ['Y', 'Z', 'Z'],
                  'both': [500, 300, 200], 'pair': [-0.2, 0.05, 0.01], 'se': [0.02, 0.03, 0.03], 'p': [1e-20, 0.1, 0.7],
                  'q': [3e-20, 0.15, 0.7], 'pair_cond': [-0.19, 0.04, 0.0], 'q_cond': [1e-18, 0.3, 0.9]}).to_csv(d / 'pairs.csv', index=False)
    (d / 'settings.json').write_text(json.dumps({'regions': 5000, 'alpha': 0.05, 'blocks': 250}))
    t = V.pair_regression(Run())
    assert len(t) == 3 and t.attrs['regions'] == 5000 and V.pair_regression(Run(), 'seqlets').empty
    ax = F.pair_regression_volcano(Run(), ('#1f77b4', '#d62728')).axes[0]
    assert len([x for x in ax.lines if x.get_fillstyle() in ('left', 'right')]) == 2 and '1 of 3 pairs' in ax.get_title()


def test_the_pair_effects_page_shows_the_pair_regression(an, monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    from diffgrammar.view import data as V
    keys = sorted(V.motif_labels(an, 'subfamily').drop_duplicates('key')['key'])[:2]
    fake = pd.DataFrame({'a': [keys[0]], 'b': [keys[1]], 'a_label': ['X'], 'b_label': ['Y'], 'both': [40], 'pair': [-0.3],
                         'se': [0.05], 'p': [1e-8], 'q': [1e-8], 'pair_cond': [-0.3], 'q_cond': [1e-8], 'close': [-0.4],
                         'n_close': [10], 'far': [-0.2], 'n_far': [30]})
    fake.attrs.update(regions=900, alpha=0.05, blocks=40, close=16, block=1000000)
    monkeypatch.setattr(V, 'pair_regression', lambda an_, source='scan': fake)
    monkeypatch.setenv('DIFFGRAMMAR_CONFIG', str(an.out.parent / 'config.toml'))
    at = testing.AppTest.from_file(str(Path(V.__file__).parent / 'app.py'), default_timeout=120)
    at.run()
    at.button_group(key='page').set_value('Pair effects')
    at.run()
    assert not at.exception and any('1 of 1 pairs change it' in m.value for m in at.markdown)


def test_differential_sets_put_the_contrast_side_second():
    from diffgrammar.view import data as V

    class Run:
        sets, label_b = ['Treg_high', 'Tconv_high'], 'Treg'
    assert V.differential_sets(Run()) == ['Tconv_high', 'Treg_high']
    Run.label_b = 'T'                                                       # both names start with it: the report's order
    assert V.differential_sets(Run()) == ['Treg_high', 'Tconv_high']
    Run.sets = ['a', 'b', 'c']
    assert V.differential_sets(Run()) == []


def test_the_prevalence_ratio_is_b_over_a_whatever_the_report_order():
    from diffgrammar.view import data as V

    class Run:
        label_a, label_b = 'Tconv', 'Treg'
    for Run.sets in (['Treg_high', 'Tconv_high'], ['Tconv_high', 'Treg_high']):
        assert V.ratio_sets(Run()) == ['Treg_high', 'Tconv_high']
        assert V.differential_sets(Run()) == ['Tconv_high', 'Treg_high']


def test_group_table_puts_every_cluster_under_one_name(an):
    from diffgrammar.view import data as V
    meta = V.seqlet_meta(an)
    meta = meta[meta['set_name'].isin(an.sets)]
    for level in V.GROUP_LEVELS:
        t = V.group_table(an, level)
        assert len(t) and t['regions'].is_monotonic_decreasing
        ids = [c for cl in t['clusters'] for c in cl]
        assert len(ids) == len(set(ids)) == meta['cluster'].nunique()          # every cluster, under one name
        assert t['seqlets'].sum() == len(meta) and (t['n_clusters'] == t['clusters'].map(len)).all()
        for s_ in an.sets:
            assert (t[f'regions|{s_}'] <= t['regions']).all()


def test_families_page_opens_the_name_with_most_regions_then_the_picked_one(an, monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    from diffgrammar.view import data as V
    monkeypatch.setenv('DIFFGRAMMAR_CONFIG', str(an.out.parent / 'config.toml'))
    at = testing.AppTest.from_file(str(Path(V.__file__).parent / 'app.py'), default_timeout=120)
    at.run()
    at.button_group(key='page').set_value('Families')
    at.run()
    assert not at.exception
    import json
    t = V.group_table(an, 'subfamily')
    assert any(m.value == f"#### {t['key'].iat[0]}" for m in at.markdown)
    chart = next(c for c in at.get('vega_lite_chart') if 'groups_subfamily' in c.proto.id)
    spec = json.dumps(json.loads(chart.proto.spec))
    assert '"row"' in spec and 'logo' in spec                              # one click selection, a logo per name
    assert 'M-0.8,0.05L-0.25,0.6L0.85,-0.55' in spec                       # a box per row, ticked on the selected one
    assert not at.toggle(key='fam_col_Clusters').value and not at.toggle(key='fam_col_Regions').value
    assert '"Regions"' not in spec                                          # off until turned on under Columns
    at.toggle(key='fam_col_Regions').set_value(True)
    at.run()
    chart = next(c for c in at.get('vega_lite_chart') if 'groups_subfamily' in c.proto.id)
    assert not at.exception and '"Regions"' in chart.proto.spec
    figure = next(c for c in at.get('vega_lite_chart') if f"-group_subfamily_{t['key'].iat[0]}" in c.proto.id)
    assert '"cl"' in figure.proto.spec                                     # its clusters, a click opening one below
    import pyarrow as pa
    import pyarrow.ipc
    shown = pa.ipc.open_stream(pa.py_buffer(chart.proto.datasets[0].data.data)).read_all().to_pandas()
    assert shown['Subfamily'].tolist() == t['key'].tolist()               # Show data: the list as a table, no logos
    assert shown['Regions'].tolist() == t['regions'].tolist() and not any('logo' in c for c in shown)
    if len(t) > 1:
        at.session_state['groups_subfamily'] = {'selection': {'row': [{'key': t['key'].iat[1]}]}}
        at.run()                                                           # a click on a row opens it on the right
        assert not at.exception and any(m.value == f"#### {t['key'].iat[1]}" for m in at.markdown)
    for level in V.GROUP_LEVELS:
        at.radio(key='group_level').set_value(level)
        at.run()
        assert not at.exception, level


def test_group_report_table_has_the_figures_numbers(an):
    from diffgrammar.view import data as V
    t = V.group_table(an, 'subfamily')
    g = V.group_report_table(an, 'subfamily', t['key'].iat[0])
    sets, split = g.attrs['sets'], g.attrs['split']
    order = list(dict.fromkeys(g['cluster']))
    assert set(order) == set(t['clusters'].iat[0]) and len(g) == len(order) * len(sets)
    mean = an.seqlets.meta[an.seqlets.meta['set_name'].isin(sets)].groupby('cluster')['mot_max'].mean()
    assert all(mean[c] >= 0 for c in order[:split]) and all(not mean[c] >= 0 for c in order[split:])   # B first
    m = an.seqlets.meta[an.seqlets.meta['contrast'] == an.contrast.name]
    for r in g.itertuples():
        x = m[(m['cluster'] == r.cluster) & (m['set_name'] == r.set_name)]
        assert (r.n_a, r.n_eq, r.n_b) == (int((x['sign'] < 0).sum()), int((x['sign'] == 0).sum()), int((x['sign'] > 0).sum()))
        v = x['mot_max_a'].to_numpy(float)
        v = v[np.isfinite(v)]                                           # a site found on B alone has no A contribution
        if len(v):
            assert np.isclose(r.a_med, np.median(v)) and v.min() - 1e-9 <= r.a_whislo <= r.a_q1 <= r.a_q3 <= r.a_whishi <= v.max() + 1e-9


def test_track_view_carries_every_base_value_and_seqlet(an):
    import base64
    from diffgrammar.view import data as V
    from diffgrammar.view import tracks as T
    ex = V.region(an, V.regions_with_seqlets(an)['coord'].iat[0])
    hl = int(ex.seqlets[-1]['cluster'])
    d = T.track_data(an, ex, highlight=hl)
    L = len(ex.record['contributions'])
    assert d['length'] == L == len(d['seq']) and set(d['seq']) <= set('ACGTN')
    assert all(d['seq'][i] == 'ACGT'[int(np.argmax(row))] for i, row in enumerate(ex.onehot) if row.max() > 0)
    for t, (name, v) in zip(d['tracks'], ex.tracks.items()):                  # A mean, B mean, B − A, exactly
        assert t['name'] == name and np.allclose(np.frombuffer(base64.b64decode(t['values']), '<f4'), v, atol=1e-6)
    assert [(s['start'], s['end']) for s in d['seqlets']] == [(s['start'], s['end']) for s in ex.seqlets]
    mine = [s for s in d['seqlets'] if s['hl']]
    assert mine and all(s['cluster'] == hl for s in mine) and d['seqlets'][d['focus']]['hl']   # opens on that cluster
    assert d['tracks'][2]['cut'] == pytest.approx(an.cfg['seqlets']['pct'] * ex.record['pred'])
    page, height = T.track_view(an, ex)
    assert '/*DATA*/' not in page and page.count('<script') == 2 and height > 300


def test_track_colors_name_every_level_and_agree_between_regions(an):
    from diffgrammar.view import data as V
    from diffgrammar.view import tracks as T
    full = T.seqlet_colors(an)
    assert 'cluster' in full and all(len(set(m.values())) == len(m) for m in full.values())
    coords = V.regions_with_seqlets(an)['coord']
    for coord in coords.iloc[:2]:
        d = T.track_data(an, V.region(an, coord))
        assert d['color_by'] in d['colors'] and set(d['colors']) == set(full)
        for q in d['seqlets']:
            for lvl in full:
                k = str(q['cluster']) if lvl == 'cluster' else q[lvl]
                if k is not None:
                    assert d['colors'][lvl][k] == full[lvl][k]


def test_unique_sites_keeps_a_site_two_regions_saw_with_the_nearer_one(monkeypatch):
    import types
    from diffgrammar.view import data as V
    # inputs of 2,000 bp: A covers chr1 125-2125, B 225-2225, so a site at chr1 1225 is 100 bp from A's centre
    # (1125) and at B's centre; C is on another chromosome
    meta = pd.DataFrame({'coord': ['A', 'A', 'B', 'C'], 'start': [1100, 1105, 1000, 900], 'end': [1110, 1115, 1010, 910],
                         'set_name': 's', 'cluster': 1, 'sign': 1, 'idx': [0, 1, 2, 3]})

    class Run:
        source = types.SimpleNamespace(regions=lambda: iter([types.SimpleNamespace(onehot=np.zeros((2000, 4)))]))

        def _get(self, key, load):
            return load()
    monkeypatch.setattr(V, 'seqlet_meta', lambda an_: meta)
    monkeypatch.setattr(V, '_region_offsets', lambda an_, coords: {'A': ('chr1', 125), 'B': ('chr1', 225), 'C': ('chr2', 0)})
    u = V.unique_sites(Run())
    assert u['idx'].tolist() == [2, 3]                       # the shared site stays once, with B; C is untouched
    assert u.set_index('idx').loc[2, 'n_windows'] == 2 and u.set_index('idx').loc[3, 'n_windows'] == 1


def test_cooc_counts_are_symmetric_region_counts_within_each_motif(an, monkeypatch):
    from diffgrammar.view import data as V
    real = V.cooc_settings
    monkeypatch.setattr(V, 'cooc_settings', lambda an_: {**real(an_), 'counts_min_regions': 0})
    c = V.cooc_counts(an, 'subfamily', 'seqlets', 0)
    n = len(c['keys'])
    assert n == len(c['labels']) == len(c['families']) and c['panels']
    for p_ in c['panels']:
        both, sig, w = np.asarray(p_['both']), np.asarray(p_['sig']), np.asarray(p_['with'])
        assert (both == both.T).all() and (np.diag(both) == 0).all() and set(np.unique(sig)) <= {-1, 0, 1}
        assert (both <= np.minimum.outer(w, w)).all() and (w <= p_['regions']).all()
    fams = c['families']                                           # each family's motifs side by side
    assert all(fams.index(f) + fams.count(f) - 1 == len(fams) - 1 - fams[::-1].index(f) for f in set(fams))


def test_cooc_counts_fisher_and_woolf_read_the_same_sign_matched_tables(monkeypatch):
    from scipy.stats import fisher_exact, norm
    from diffgrammar.view import data as V
    rng = np.random.default_rng(0)
    rows = []
    for s_, sign, p_y in (('A_high', -1, 0.3), ('B_high', 1, 0.5)):
        for r in range(300):
            for cl, p_ in ((1, 0.5), (2, p_y)):
                if rng.random() < p_:
                    rows.append({'set_name': s_, 'coord': f'{s_}{r}', 'cluster': cl, 'sign': sign})
            rows.append({'set_name': s_, 'coord': f'{s_}{r}', 'cluster': 3, 'sign': -sign})   # pushes the other way
    sites = pd.DataFrame(rows).assign(idx=lambda d: np.arange(len(d)))

    class Run:
        sets, label_a, label_b, cfg = ['A_high', 'B_high'], 'A', 'B', {}
        families = pd.DataFrame({'cluster': [1, 2, 3], 'subfamily': ['X.1', 'Y.1', 'Z.1'], 'group': ['X', 'Y', 'Z']})
        annotations = pd.DataFrame({'subfamily': ['X.1', 'Y.1', 'Z.1'], 'group': ['X', 'Y', 'Z'],
                                    'class': ['CX', 'CY', 'CZ']})

        def _get(self, key, load):
            return load()
    monkeypatch.setattr(V, 'unique_sites', lambda an_: sites)
    monkeypatch.setattr(V, 'motif_labels', lambda an_, level: pd.DataFrame(
        {'cluster': [1, 2, 3], 'key': ['X.1', 'Y.1', 'Z.1'], 'label': ['X', 'Y', 'Z']}))
    c = V.cooc_counts(Run(), 'subfamily', 'seqlets', 1)
    assert c['keys'] == ['X.1', 'Y.1']                     # Z only pushes against its class: not counted
    lor, ses = {}, {}
    for p_ in c['panels']:
        g = sites[(sites['set_name'] == p_['set_name']) & (sites['sign'] == p_['sign'])]
        x, y = set(g.loc[g['cluster'] == 1, 'coord']), set(g.loc[g['cluster'] == 2, 'coord'])
        R = sites.loc[sites['set_name'] == p_['set_name'], 'coord'].nunique()
        t = np.array([[len(x & y), len(x - y)], [len(y - x), R - len(x | y)]])
        assert p_['regions'] == R and p_['both'][0, 1] == len(x & y) and p_['with'] == [len(x), len(y)]
        assert np.isclose(p_['p'][0, 1], fisher_exact(t, alternative='two-sided')[1])
        lor[p_['set_name']] = np.log2((t[0, 0] + .5) * (t[1, 1] + .5) / ((t[0, 1] + .5) * (t[1, 0] + .5)))
        ses[p_['set_name']] = np.sqrt((1 / (t + .5)).sum()) / np.log(2)
    w = c['woolf']
    diff, se = lor['B_high'] - lor['A_high'], np.hypot(ses['A_high'], ses['B_high'])
    assert w['sets'] == ['A_high', 'B_high'] and np.isclose(w['diff'][0, 1], diff) and np.isclose(w['diff'][1, 0], diff)
    assert w['compared'][0, 1] and np.isclose(w['p'][0, 1], 2 * norm.sf(abs(diff / se))) and np.isclose(w['q'][0, 1], w['p'][0, 1])


def test_repeat_fraction_reads_the_genome(an):
    from diffgrammar.view import data as V
    rf = V.seqlet_repeat_fraction(an)
    if rf is None:                                           # a run without its genome: nothing to read
        return
    meta = V.seqlet_meta(an)
    multi = meta[meta.groupby('coord')['coord'].transform('size') >= 2]
    assert set(rf.index) == set(multi['idx']) and rf.dropna().between(0, 1).all()
