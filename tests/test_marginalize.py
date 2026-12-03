"""Pair marginalization end to end on a small input with fake models: no project files, no GPU."""
import json

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from diffgrammar import Contrast
from diffgrammar.marginalize import Design, Store
from diffgrammar.marginalize import cooperativity as CO
from diffgrammar.marginalize import plots as MP
from diffgrammar.marginalize import run as R
from diffgrammar.marginalize.design import Geometry
from diffgrammar.marginalize.readout import by_condition, contrast_tracks

L, NB = 256, 4
TRACKS = ['a1', 'b1', 'b2']


class Linear:
    """y = per-bin linear read of the one-hot input: any two motifs that do not overlap add exactly."""
    tracks, members = TRACKS, ['m0', 'm1']

    def __init__(self, seed=0):
        self.w = np.random.default_rng(seed).normal(size=(2, len(TRACKS), 4, NB, L // NB))

    def predict(self, x):
        return np.einsum('nkbl,mtkbl->mntb', np.asarray(x, np.float64).reshape(len(x), 4, NB, L // NB), self.w)


class Pairwise(Linear):
    """Linear, plus a planted interaction on track b1 only: +1 when an E-box and an AP-1 site are both present."""

    def predict(self, x):
        y = super().predict(x)
        s = [''.join('ACGT'[i] for i in r.argmax(0)) for r in np.asarray(x)]
        both = np.array([('CACGTG' in q) and ('TGACTCA' in q or 'TGAGTCA' in q) for q in s], float)
        y[:, :, 1, :] += both[None, :, None]
        return y


def _design():
    geo = Geometry(seq_len=L, window=128, spacings=list(range(0, 41)), offsets=list(range(0, 41, 8)))
    return Design(anchors={'A': 'CACGTG'}, partners={'P': 'TTGGCNNNGCC', 'Q': 'TGASTCA'}, geometry=geo, seed=1,
                  groups=[{'name': 's', 'geometry': 'pair_spacing', 'anchors': ['A'], 'partners': ['P', 'Q']},
                          {'name': 'm', 'geometry': 'pair_offset_matrix', 'anchors': ['A'], 'partners': ['P']}])


def _backgrounds(n=4, seed=2, bases=(0, 1, 2, 3)):
    rng = np.random.default_rng(seed)
    bg = np.zeros((n, 4, L), np.float32)
    bg[np.arange(n)[:, None], rng.choice(bases, (n, L)), np.arange(L)[None]] = 1
    return bg


def _store(root, design, model, bg):
    (root / 'store.json').write_text(json.dumps({'tracks': TRACKS, 'members': model.members,
                                                 'prediction_space': 'identity', 'background_rows': list(range(len(bg))),
                                                 'design': design.to_dict()}))
    (root / 'pair_spacing').mkdir()
    np.savez_compressed(root / 'pair_spacing' / 'background.npz', **R.compute_background(model, bg))
    store = Store(root)
    todo = R.plan(store, design)
    costs = {}
    for k, a, p, _ in todo:
        arrays = R.compute(design, k, a, p, model, bg)
        R.write(store, k, a, p, arrays)
        costs[(k, a, p)] = (R.passes(design, k, a, p, len(bg), 2), int(arrays['valid'].sum()) * 2)
    return Store(root), todo, costs


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    design = _design()
    assert design.check() == []
    store, todo, costs = _store(tmp_path_factory.mktemp('store'), design, Linear(), _backgrounds())
    return design, store, todo, costs


def test_every_experiment_is_planned_computed_and_then_complete(built):
    design, store, todo, _ = built
    assert {R.SUBDIR[k] for k, *_ in todo} == {'pair_spacing', 'pair_offset_matrix'}
    assert len(todo) == len(R.wanted(design)) == 3 * 2 + 3
    assert R.plan(store, design) == []
    assert store.has_terms('A', 'P') and store.has_terms('A', 'Q') and store.has_matrix('A', 'P')


def test_cost_estimate_matches_what_was_computed(built):
    for (k, a, p), (est, done) in built[3].items():
        assert est == done, (k, a, p)


@pytest.mark.parametrize('read', ['pair', 'matrix'])
def test_a_linear_model_is_exactly_additive(built, read):
    store = built[1]
    _, tm = store.terms('A', 'P') if read == 'pair' else store.matrix_terms('A', 'P')
    assert np.isfinite(tm['cooperativity']).any()
    assert np.allclose(tm['cooperativity'], 0, atol=1e-5, equal_nan=True)
    assert np.allclose(tm['additive'], tm['first'] + tm['second'] - tm['baseline'], equal_nan=True)


def test_a_changed_motif_makes_its_files_stale(built):
    design, store = built[0], built[1]
    d = Design.from_dict(design.to_dict())
    d.partners['Q'] = 'TGACTCA'
    stale = {(k, a, p) for k, a, p, st in R.plan(store, d) if st == 'stale'}
    assert stale == {('pairwise', 'A', 'Q'), ('partner_single', 'len6', 'Q')}


def test_design_from_pairs_and_its_checks():
    geo = Geometry.for_input(200)
    assert geo.window == 200 and geo.spacings[-1] == 100 and geo.offsets[-1] == 50
    assert Geometry.for_input(2048).window == 512
    d = Design.from_pairs([['E', 'AP1'], ['E', 'E']], {'E': 'cacgtg', 'AP1': 'TGASTCA'}, geo, scans=['line', 'heatmap'])
    assert d.anchors == {'E': 'CACGTG'} and d.partners == {'AP1': 'TGASTCA', 'E': 'CACGTG'}
    assert d.pairs('pair_spacing') == d.pairs('pair_offset_matrix') == [('E', 'AP1'), ('E', 'E')]
    assert d.check() == []
    with pytest.raises(ValueError, match='without a sequence'):
        Design.from_pairs([['E', 'X']], {'E': 'CACGTG'}, geo)
    with pytest.raises(ValueError, match='unknown scan'):
        Design.from_pairs([['E', 'E']], {'E': 'CACGTG'}, geo, scans=['spiral'])
    wide = Design.from_pairs([['E', 'E']], {'E': 'CACGTG'}, Geometry(seq_len=200, window=200, offsets=[0, 99]),
                             scans=['heatmap'])
    assert 'outside the 200 bp window' in ' | '.join(wide.check())


def test_by_condition_averages_groups_and_pairs_the_difference():
    c = [Contrast('x', ['a1'], ['b1', 'b2'], 'A', 'B')]
    x = np.random.default_rng(0).normal(size=(5, 7, 3))
    r, cols = by_condition({'v': x}, contrast_tracks(c), c)
    assert cols == [('x', 'A'), ('x', 'B')] and np.allclose(r['v'][..., 1], x[..., 1:].mean(-1))
    d, cols = by_condition({'v': x}, TRACKS, c, diff=True)
    assert cols == [('x', 'B − A')] and np.allclose(d['v'][..., 0], x[..., 1:].mean(-1) - x[..., 0])


def test_cooperativity_tables_recover_a_planted_interaction(tmp_path):
    design = _design()
    store, _, _ = _store(tmp_path, design, Pairwise(), _backgrounds(6, bases=(0, 3)))   # A / T: no chance sites
    cond = Contrast('', ['a1'], ['b1'], 'T', 'B')
    tabs = CO.tables(store, design, cond)
    line = tabs['line'].set_index(['anchor', 'partner', 'condition'])
    q = line.loc[('A', 'Q')]
    assert np.allclose(q.loc['T', 'cooperativity'], 0, atol=1e-5)
    assert np.allclose(q.loc['B', 'cooperativity'], NB) and np.allclose(q.loc['B − T', 'cooperativity'], NB)   # bins summed
    assert np.allclose(q.loc['B', 'cooperativity_sem'], 0, atol=1e-5)           # in every background
    assert np.allclose(line.loc[('A', 'P'), 'cooperativity'], 0, atol=1e-5)     # no AP-1 site in P
    for c in ('pair', 'anchor_alone', 'partner_alone', 'additive', 'baseline'):
        assert c in q and f'{c}_sem' in q
    assert set(tabs['heatmap'].columns) >= {'anchor_offset', 'partner_offset', 'cooperativity'}
    assert len(tabs['heatmap']) == len(design.geometry.offsets) ** 2 * 3
    s = CO.summary(tabs).set_index(['anchor', 'partner', 'scan', 'condition'])
    assert np.isclose(s.loc[('A', 'Q', 'line', 'B'), 'peak_cooperativity'], NB)


def test_cooperativity_figures_draw(built):
    design, store = built[0], built[1]
    figs = CO.figures(store, design, Contrast('', ['a1'], ['b1', 'b2'], 'T', 'B'))
    assert set(figs) == {'lines_cooperativity', 'lines_predictions', 'heatmap_T', 'heatmap_B', 'heatmap_B_minus_T'}
    assert all(f.axes for f in figs.values())


def test_marginalization_figures_draw(built):
    store = built[1]
    c = [Contrast('x', ['a1'], ['b1', 'b2'], 'A', 'B')]
    x, tm = store.terms('A', 'P')
    r, cols = by_condition(tm, TRACKS, c)
    off, mt = store.matrix_terms('A', 'P')
    m, _ = by_condition(mt, TRACKS, c)
    figs = [MP.plot_terms_lines([('P', r)], x, [('A', 0), ('B', 1)]),
            MP.plot_terms_heatmap([('P', r), ('Q', r)], x, 1),
            MP.plot_terms_matrix([('P', m)], off, 0),
            MP.plot_row_lines([('P', 'TTGGCNNNGCC', x, r), ('Q', [('A', 'CACGTG'), ('Q', 'TGASTCA')], x, r)], cols,
                              quantity='absolute', header=('CACGTG', 'A')),
            MP.plot_row_matrices([('P', [('A', 'CACGTG'), ('P', 'TTGGCNNNGCC')],
                                   np.nanmean(m['cooperativity'], axis=2))], off, cols)]
    assert all(f.axes for f in figs)


def test_settings_default_to_the_attribute_section():
    cfg = {'run': {'out_dir': '/x'}, 'attribute': {'predictor': 'p.py:f', 'genome': 'g.fa', 'seq_len': 200,
                                                     'a': ['K'], 'b': ['H'], 'label_a': 'K562', 'label_b': 'HepG2'},
           'marginalize': {'pairs': [['E', 'E']], 'motifs': {'E': 'CACGTG'}}}
    m = CO.settings_of(cfg)
    assert m['predictor'] == 'p.py:f' and m['seq_len'] == 200 and m['backgrounds']['genome'] == 'g.fa'
    assert m['store'] == '/x/marginalize/store' and m['scans'] == ['line']
    c = CO.conditions(cfg)
    assert (c.a, c.b, c.label_a, c.label_b) == (['K'], ['H'], 'K562', 'HepG2')
    assert CO.design_of(cfg).geometry.seq_len == 200
