"""Region selection, seqlet thresholds and motif-against-motif effects on the toy pipeline run."""
import json
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from test_pipeline import run  # noqa: F401  (the toy pipeline run, a module fixture)

from diffgrammar import selection as SEL
from diffgrammar.effects import Motif, add_region_values, color_options, core_sequence, pair_effects, pattern_regex


@pytest.fixture(scope='module')
def an(run):  # noqa: F811
    from diffgrammar import Analysis
    _, out = run
    return Analysis(out.parent / 'config.toml')


def together(an):
    """The cluster with most regions holding two of its seqlets, and a second cluster sharing a region with another, if any."""
    meta = an.seqlets.meta
    per = meta.groupby(['set_name', 'coord', 'cluster']).size()
    twice = per[per >= 2].groupby('cluster').size()
    return int(twice.idxmax())


def test_every_kept_region_is_what_reached_seqlet_calling(an):
    t = an.region_table
    thr = an.thresholds
    kept = t[t['stage'] == SEL.INCLUDED]
    assert set(zip(kept['set_name'], kept['coord'])) == set(zip(thr['set_name'], thr['coord']))
    assert t['stage'].notna().all() and 'pred_diff' in t
    cnt = SEL.stage_counts(t)
    assert cnt['regions'].sum() == len(t)
    order = SEL.stage_order(cnt)
    assert order[-1] == SEL.INCLUDED and len(order) == cnt['stage'].nunique()


def test_stages_follow_the_settings_in_order():
    c = pd.DataFrame({'chrom': 'chr1', 'start': range(5), 'end': range(1, 6), 'class': 'B_high', 'meas_a': [0.1, 9, 9, 9, 9],
                      'meas_b': [0.1, 9.1, 1, 1, 1], 'pred_a': [1, 1, 1, 9, 2.0], 'pred_b': [1, 1, 9, 1, 1.0], 'log2fc': [0, 0.1, 2, 2, 2]})
    from diffgrammar.contrast import Contrast
    kept = pd.DataFrame({'set_name': ['B_high'], 'coord': ['chr1:3-4']})
    out = SEL.from_candidates(c, Contrast('x', ['A'], ['B']), {'lfc': 1, 'min_signal': 0.5, 'min_pred_frac': 0.4}, kept)
    assert out['stage'].tolist() == ['Below the fold-change cut', 'Below the fold-change cut', 'Opposite direction',
                                     SEL.INCLUDED, 'Insufficient magnitude']


def test_condition_names_are_read_from_a_candidates_table():
    from diffgrammar.contrast import Contrast
    c = pd.DataFrame({'chrom': ['chr1'], 'start': [0], 'end': [1], 'class': ['B_high'], 'meas_t': [1.0], 'meas_b': [3.0], 'pred_t': [1.0],
                      'pred_b': [2.0], 'log2fc_t_over_b': [-1.5], 'passes': [True]})
    out = SEL.from_candidates(c, Contrast('x', ['T1'], ['B1'], 'T', 'B'), {}, pd.DataFrame({'set_name': [], 'coord': []}))
    assert out[['meas_diff', 'pred_diff', 'log2fc']].iloc[0].tolist() == [2.0, 1.0, 1.5] and out['stage'].iat[0] == SEL.OTHER


def test_seqlet_outcomes_partition_the_records(an):
    thr = an.thresholds
    o = SEL.seqlet_outcomes(thr)
    assert ((o == SEL.OUTCOMES[0]) == (thr['n_seqlets'] > 0)).all()
    assert (thr.loc[o == SEL.OUTCOMES[2], 'n_above_cut'] == 0).all()


def test_iupac_patterns():
    rx = pattern_regex('CAYRTG|gatta')
    assert rx.fullmatch('CACATG') and rx.fullmatch('CATGTG') and rx.fullmatch('GATTA') and not rx.fullmatch('CAGCTG')


def test_core_sequence_trims_weak_flanks():
    m = np.zeros((6, 4))
    m[1, 2], m[2, 0], m[4, 3] = 1.0, 0.8, 0.5      # G A . T, weak ends cut; the gap below the cut is n
    assert core_sequence(m) == 'GAnT'


def test_strongest_seqlet_of_each_motif_per_region(an):
    meta = an.seqlets.meta
    c = together(an)
    t = pair_effects(an, Motif('P', patterns={'any': 'N'}), Motif('B', clusters=[c]))
    with_effect = meta[(meta['cluster'] == c) & meta['mot_max'].notna()]           # a site equal in both has no differential
    assert len(t) == with_effect.drop_duplicates(['set_name', 'coord']).shape[0]
    for r in t.head(25).itertuples():
        g = with_effect[(with_effect['coord'] == r.coord) & (with_effect['set_name'] == r.set_name)]
        assert np.isclose(r.y, g['mot_max'].iloc[g['mot_max'].abs().argmax()])


def test_a_pattern_reads_the_contribution_at_every_match(an):
    from diffgrammar.view import data as V
    meta = an.seqlets.meta
    c = int(meta['cluster'].value_counts().index[0])
    t = pair_effects(an, Motif('P', patterns={'gat': 'GATA', 'tga': 'TGAC'}), Motif('S', clusters=[c]))
    assert t.attrs['missing'] == 0 and len(t) and set(t['x_variant']) <= {'gat', 'tga'}
    r = t.iloc[0]
    ex = V.region(an, r['coord'], r['set_name'])
    con = ex.record['contributions']
    seq = ''.join('ACGT'[i] for i in np.asarray(ex.onehot).argmax(1))
    assert seq[r['x_start']:r['x_end']] == r['x_seq']
    best = 0.0
    for rx in ('GATA', 'TGAC'):
        s = seq.find(rx)
        while s >= 0:
            span = con[s:s + 4]
            v = span[np.abs(span).argmax()]
            best = v if abs(v) > abs(best) else best
            s = seq.find(rx, s + 4)
    assert np.isclose(r['x'], best)


def test_one_condition_and_the_distance_rule(an):
    meta = an.seqlets.meta
    c = together(an)
    x, y = Motif('A', clusters=[c]), Motif('B', clusters=[c])
    t = pair_effects(an, x, y, value='b')
    assert len(t) and set(t['x']) <= set(meta['mot_max_b'])
    near = pair_effects(an, x, y, max_dist=1000)
    assert len(near) and ((near['x_end'] <= near['y_start']) | (near['x_start'] >= near['y_end'])).all()
    assert not len(pair_effects(an, x, y, max_dist=0))      # sites of one motif never sit at the same centre without overlapping
    with pytest.raises(ValueError):
        pair_effects(an, x, y, value='nope')


def test_one_motif_against_itself_never_pairs_a_seqlet_with_itself(an):
    c = together(an)
    t = pair_effects(an, Motif('A', clusters=[c]), Motif('A2', clusters=[c]))
    assert len(t) and ((t['x_start'] != t['y_start']) | (t['x_end'] != t['y_end'])).all()


def test_colour_options_cover_any_run(an):
    c = together(an)
    x, y = Motif('A', clusters=[c]), Motif('B', clusters=[c])
    t = add_region_values(pair_effects(an, x, y), an)
    opts = color_options(an, t, x, y)
    assert len(t) and {'x_variant', 'y_variant', 'set_name', 'budget', 'sum', 'dist'} <= set(opts)
    assert {f'{v}|{an.contrast.name}' for v in ('pred_diff', 'pred_a', 'pred_b')} <= set(opts)
    thr = an.thresholds.drop_duplicates(['set_name', 'coord']).set_index(['set_name', 'coord'])['signed_budget']
    assert np.allclose(t['budget'], thr.reindex(pd.MultiIndex.from_frame(t[['set_name', 'coord']])).to_numpy())


def test_a_region_in_two_sets_keeps_its_seqlets_apart_and_reads_its_own_file(an, tmp_path):
    from diffgrammar.adapters.peak_npz import PeakNpzSource
    from diffgrammar.view import data as V
    src = an.source
    f = src.files()[0]
    d = dict(np.load(f, allow_pickle=True))
    m = json.loads(str(d['metadata']))
    coord = f"{m['chrom']}:{m['start']}-{m['end']}"
    mid = (m['start'] + m['end']) // 2
    near = dict(d)
    near['metadata'] = np.array(json.dumps({**m, 'start': m['start'] + 2, 'end': m['end'] + 2}))     # a neighbour's summit inside this window
    other = dict(d)
    other['metadata'] = np.array(json.dumps({**m, 'class': 'elsewhere'}))
    for name, arrays, summit in (('a', d, mid), ('b', other, mid), ('n', near, mid + 1)):
        (tmp_path / name / 'peaks').mkdir(parents=True)
        np.savez(tmp_path / name / 'peaks' / f"{m['chrom']}_{summit}.npz", **arrays)
    s = PeakNpzSource(str(tmp_path))
    assert {p.parent.parent.name for p in s.paths_for(coord)} == {'a', 'b'}
    assert s.path_for(coord).parent.parent.name in {'a', 'b'}
    assert s.paths_for('chr99:1-2') == []
    ex = V.region(an, coord)
    assert all(r['set_name'] == ex.record['set_name'] for r in ex.seqlets) and ex.record['coord'] == coord


def test_figures_and_the_report_step_outputs(an, run):  # noqa: F811
    for plot in (an.plot_selection_funnel, an.plot_predicted_signal, an.plot_seqlet_threshold):
        assert plot() is not None
    assert an.plot_measured_predicted() is None     # this run chose its regions on predictions alone
    cl = an.clusters['cluster'].astype(int)
    fig = an.plot_effect_scatter(Motif('A', clusters=[cl.iat[0]]), Motif('P', patterns={'gata': 'GATA'}), color_by=('x_variant', 'y_variant', 'budget'))
    assert fig.axes
    _, out = run
    for f in ('selection_funnel', 'predicted_signal', 'seqlet_threshold'):
        assert (out / 'report' / f'{f}.png').exists(), f


def test_configured_pairs_are_written_and_reread(an, run, tmp_path):  # noqa: F811
    from diffgrammar import cli, effects as E
    from diffgrammar import config as C
    cfg, out = run
    root = out.parent
    text = (root / 'config.toml').read_text() + f'''
[[report.effect_pairs]]
name = "one pair"
x = {{ label = "Site", patterns = {{ gata = "GATA" }} }}
y = {{ label = "Top", clusters = [{int(an.clusters['cluster'].iat[0])}] }}
color_by = ["x_variant", "budget"]
'''
    conf = root / 'config_pairs.toml'
    conf.write_text(text)
    cli.step_report(C.load(conf))
    assert (out / 'report' / 'effects_one_pair.csv').exists() and (out / 'report' / 'effects_one_pair.png').exists()
    from diffgrammar import Analysis
    an2 = Analysis(conf)
    assert list(E.configured_pairs(an2.cfg)) == ['one pair']
    table, x, y, sets, value = E.stored_pair(an2, 'one pair')
    assert len(table) and 'budget' in table and x.patterns == {'gata': 'GATA'} and value == 'diff'
