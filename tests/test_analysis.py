"""Analysis object and walkthrough figures, on synthetic data: no project files, no GPU."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from diffgrammar import plotting as P
from diffgrammar.analysis import Analysis, Example
from diffgrammar.contrast import Contrast, RegionAttributions, contrast_record
from diffgrammar.jaspar import information_content
from diffgrammar.seqlets import contributions_from_attributions
from diffgrammar.sequence import one_hot

CONFIG = """
[run]
name = "toy"
out_dir = "results"
device = "cpu"

[attributions]
adapter = "peak_npz"
root = "data"

[contrasts.x]
a = ["a1", "a2"]
b = ["b1"]
label_a = "T"
label_b = "B"
"""


@pytest.fixture
def config(tmp_path):
    f = tmp_path / 'config.toml'
    f.write_text(CONFIG)
    return f


def test_overrides_update_sections_and_resolve_paths_from_the_working_directory(config, tmp_path, monkeypatch):
    work = tmp_path / 'work'
    work.mkdir()
    monkeypatch.chdir(work)
    an = Analysis(config, seqlets={'pct': 0.07}, run={'out_dir': 'other'})
    assert an.cfg['seqlets']['pct'] == 0.07 and an.cfg['seqlets']['max_gap'] == 1      # the default stays
    assert an.out == work / 'other' and an.out.is_dir()
    assert an.cfg['attributions']['root'] == str(tmp_path / 'data')                   # config paths stay put
    assert (an.label_a, an.label_b) == ('T', 'B') and an.contrast.b == ['b1']


def test_example_tracks_recover_the_condition_means():
    rng = np.random.default_rng(0)
    L = 40
    oh = one_hot(''.join(rng.choice(list('ACGT'), L)))
    hyp = {t: rng.normal(size=(L, 4)) for t in ('a1', 'a2', 'b1')}
    rec = contrast_record(RegionAttributions('r', 's', oh, hyp), Contrast('x', ['a1', 'a2'], ['b1'], 'T', 'B'))
    tr = Example(rec, oh, [], [], labels=('T', 'B')).tracks
    mean_a = contributions_from_attributions((hyp['a1'] + hyp['a2']) / 2, oh)
    assert np.allclose(tr['T mean'], mean_a)
    assert np.allclose(tr['B mean'], contributions_from_attributions(hyp['b1'], oh))
    ex = Example(rec, oh, [], [], labels=('T', 'B'))
    diff = tr['B mean'] - tr['T mean']
    assert ex.diff_name == 'B ↑ T ↓' and np.allclose(rec['contributions'], diff)
    assert np.allclose(tr[ex.diff_name], np.where(tr['B mean'] + tr['T mean'] < 0, -diff, diff))   # by size


def test_information_content_is_two_bits_for_a_certain_base_and_zero_for_uniform():
    ic = information_content(np.array([[1.0, 0, 0, 0], [0.25, 0.25, 0.25, 0.25]]))
    assert np.allclose(ic[0], [2, 0, 0, 0]) and np.allclose(ic[1], 0)


def test_walkthrough_figures_draw_on_synthetic_tables():
    rng = np.random.default_rng(1)
    meta = pd.DataFrame({'set_name': rng.choice(['T_high', 'B_high'], 50), 'sign': rng.choice([-1, 1], 50),
                         'start': 0, 'end': rng.integers(4, 20, 50), 'mot_max': rng.normal(size=50)})
    summary = pd.DataFrame({'cluster': [3, 1], 'n_pos': [5, 1], 'n_neg': [1, 7]})
    figs = [P.plot_tracks({'x': rng.normal(size=100), 'y': rng.normal(size=100)}),
            P.plot_logo_grid([[(rng.normal(size=(6, 4)), 'a'), (rng.normal(size=(5, 4)), 'b')], [(rng.normal(size=(4, 4)), 'c')]]),
            P.plot_threshold_sweep(pd.DataFrame({'pct': [0.01, 0.05], 'Seqlets': [3, 1]}), current=0.03),
            P.plot_seqlet_overview(meta, ['T_high', 'B_high']),
            P.plot_cluster_sizes(summary),
            P.plot_tracks_logos(one_hot('ACGT' * 25), {'x': rng.normal(size=100), 'y': rng.normal(size=100)},
                                [{'start': 3, 'end': 9, 'cluster': 1}], cut=0.5, names=['m'], highlight=1,
                                genomic=('chr1', 1000), title='t')]
    assert all(f.axes for f in figs)
    logo = figs[-1]
    assert logo.get_size_inches()[0] >= 7 and len(logo.axes[0].collections[0].get_paths()) == 100
    assert logo.axes[-1].get_xlabel() == 'chr1 (bp)' and logo.axes[-1].get_xticks().min() >= -0.5


def test_cluster_report_draws_one_row_per_cluster():
    rng = np.random.default_rng(0)
    meta = pd.DataFrame({'cluster': np.repeat([1, 2], 30), 'set_name': np.tile(['s1', 's2'], 30), 'contrast': 'x',
                         'coord': [f'r{i}' for i in range(60)], 'sign': rng.choice([-1, 1], 60),
                         'mot_max_a': rng.normal(size=60), 'mot_max_b': rng.normal(size=60)})
    logos = {1: one_hot('GGAAGT') * 0.8, 2: one_hot('CACGTG') * 0.8}
    fig = P.plot_cluster_report(meta, [1, 2], logos, {1: 'cl1\nSPIB', 2: 'cl2\nMAX'}, ['s1', 's2'], ['x'],
                                {('s1', 'x'): 100, ('s2', 'x'): 120}, label_a='T', label_b='B', split=1)
    assert len(fig.axes) == 5 and len(fig.axes[0].child_axes) == 2 and len(fig.axes[0].get_yticklabels()) == 2


def test_cluster_report_adds_a_genes_panel_per_set_with_targets():
    rng = np.random.default_rng(1)
    meta = pd.DataFrame({'cluster': np.repeat([1, 2], 30), 'set_name': np.tile(['s1', 's2'], 30), 'contrast': 'x',
                         'coord': [f'r{i}' for i in range(60)], 'sign': rng.choice([-1, 1], 60),
                         'mot_max_a': rng.normal(size=60), 'mot_max_b': rng.normal(size=60)})
    logos = {1: one_hot('GGAAGT') * 0.8, 2: one_hot('CACGTG') * 0.8}
    targets = {(c, s): rng.normal(size=12) for c in (1, 2) for s in ('s1', 's2')}
    targets[(2, 's2')] = np.linspace(-9, 9, 15)                              # its whiskers set the shared limit
    fig = P.plot_cluster_report(meta, [1, 2], logos, {1: 'cl1', 2: 'cl2'}, ['s1', 's2'], ['x'], {}, targets=targets,
                                target_ref={'s1': 0.2, 's2': -0.1})
    assert len(fig.axes) == 7                                                # logos, then 3 panels per set
    for ax in (fig.axes[3], fig.axes[6]):
        lo, hi = ax.get_xlim()
        assert lo <= -9 and hi >= 9 and any(line.get_linestyle() == '--' for line in ax.lines)


def test_box_axes_show_every_whisker_and_flier_whole():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    spread = np.linspace(-3, 40, 30)                                         # no outlier: the whisker runs to 40
    assert np.isclose(P._box_limit([ax.boxplot([spread], orientation='horizontal', showfliers=False)]), 40 * (1 + P.BOX_MARGIN))
    flier = np.r_[np.zeros(20), 1.0, -100.0]                                 # shown, the flier at -100 sets the limit
    assert np.isclose(P._box_limit([ax.boxplot([flier], orientation='horizontal')]), 100 * (1 + P.BOX_MARGIN))
    plt.close(fig)
    rng = np.random.default_rng(0)                                           # one box's whisker past the 98th percentile
    meta = pd.DataFrame({'cluster': np.repeat([1, 2], 30), 'set_name': np.tile(['s1', 's2'], 30), 'contrast': 'x',
                         'coord': [f'r{i}' for i in range(60)], 'sign': rng.choice([-1, 1], 60),
                         'mot_max_a': rng.normal(size=60), 'mot_max_b': rng.normal(size=60)})
    meta.loc[(meta['cluster'] == 2) & (meta['set_name'] == 's2'), 'mot_max_a'] = np.linspace(0, 40, 15)
    logos = {1: one_hot('GGAAGT') * 0.8, 2: one_hot('CACGTG') * 0.8}
    fig = P.plot_cluster_report(meta, [1, 2], logos, {1: 'cl1', 2: 'cl2'}, ['s1', 's2'], ['x'], {}, split=1)
    for ax in (fig.axes[2], fig.axes[4]):
        lo, hi = ax.get_xlim()
        ends = [x for line in ax.lines if len(set(line.get_ydata())) == 1 for x in line.get_xdata()]
        assert ends and lo < min(ends) and max(ends) < hi
