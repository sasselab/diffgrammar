"""Single-track runs: each listed track on its own, no comparison, one run per track."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('tangermeme')

from diffgrammar import Analysis, cli, toy
from diffgrammar import config as C
from diffgrammar.contrast import Contrast, RegionAttributions, contrast_records

CONFIG = """
[run]
name = "toy"
out_dir = "results"
device = "cpu"

[attribute]
predictor = "diffgrammar.toy:make_predictor"
regions = "data/regions.csv"
genome = "data/genome.fa"
seq_len = 200
tracks = ["A", "B"]
transform = "identity"
holdout_chroms = ["chr3", "chr4"]
n_steps = 32
min_signal = 2.0
min_pred = 2.0

[report]
min_cluster_size = 10

[marginalize]
pairs = [["FOXA", "HNF4"]]
backgrounds = { n_genome = 20 }

[marginalize.motifs]
FOXA = "GTAAACAT"
HNF4 = "CAAAGTCCA"
"""


@pytest.fixture(scope='module')
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp('single')
    toy.make_data(d / 'data')
    (d / 'config.toml').write_text(CONFIG)
    cli.main(['pipeline', str(d / 'config.toml')])
    return d


def _groups(d: Path, track: str) -> set:
    an = Analysis(d / 'results' / track / 'config.toml')
    big = an.clusters.loc[an.clusters['n_seqlets'] >= 10, 'cluster']
    return set(an.families.loc[an.families['cluster'].isin(big), 'group'])


def test_a_contrast_without_a_is_one_condition():
    c = Contrast.from_config('B', {'b': ['B']})
    assert c.single and not Contrast.from_config('x', {'a': ['A'], 'b': ['B']}).single
    rng = np.random.default_rng(0)
    onehot = np.eye(4)[rng.integers(0, 4, 50)]
    hyp = rng.normal(size=(50, 4))
    r = RegionAttributions('chr1:0-50', 'B_active', onehot, {'B': hyp})
    recs = contrast_records(r, c)
    assert [q['track'] for q in recs] == ['b'] and 'polarity' not in recs[0]
    assert np.isclose(recs[0]['sum_contributions'], (hyp * onehot).sum())


def test_each_track_is_its_own_run(run):
    for t in ('A', 'B'):
        an = Analysis(run / 'results' / t / 'config.toml')
        assert an.single and an.contrast.b == [t] and an.directions == (f'lowers {t}', f'raises {t}')
        assert set(an.thresholds['track']) == {'b'} and set(an.sets) == {f'{t}_active'}
        assert (run / 'results' / 'attributions' / t / 'config.json').exists()
        assert json.loads((run / 'results' / 'attributions' / t / 'config.json').read_text())['conditions'] == \
            {'b': {'label': t, 'tracks': [t]}}
    assert C.tracks_of(C.load(run / 'config.toml')) == ['A', 'B']
    runs = Analysis.per_track(run / 'config.toml')
    assert list(runs) == ['A', 'B'] and runs['A'].out == run / 'results' / 'A'
    with pytest.raises(ValueError, match='one run per track'):
        Analysis(run / 'config.toml')


def test_each_track_finds_its_own_motifs(run):
    a, b = _groups(run, 'A'), _groups(run, 'B')
    assert {'C4-GATA-related', 'bHLH-ZIP'} <= a and not a & {'FOX', 'RXR-related receptors (NR2)'}
    assert {'FOX', 'RXR-related receptors (NR2)', 'bHLH-ZIP'} <= b and 'C4-GATA-related' not in b
    an = Analysis(run / 'results' / 'B' / 'config.toml')
    assert (an.seqlets.meta['sign'] > 0).mean() > 0.95            # the toy's motifs only raise the signal
    assert an.seqlet_counts().columns[0] in an.directions


def test_marginalization_per_track_from_one_store(run):
    sa = pd.read_csv(run / 'results' / 'A' / 'marginalize' / 'summary.csv')
    sb = pd.read_csv(run / 'results' / 'B' / 'marginalize' / 'summary.csv')
    assert set(sa['condition']) == {'A'} and set(sb['condition']) == {'B'}
    assert sb['peak_cooperativity'].max() > 2 and sa['peak_cooperativity'].abs().max() < 0.2
    assert (run / 'results' / 'marginalize' / 'store' / 'store.json').exists()
    assert not (run / 'results' / 'B' / 'marginalize' / 'store').exists()


def test_view_and_export_name_one_track(run, tmp_path):
    with pytest.raises(SystemExit, match='name one with --track'):
        cli.main(['view', str(run / 'config.toml')])
    assert cli.main(['export', str(run / 'config.toml'), '--track', 'B', '--out', str(tmp_path / 'x')]) == 0
    assert (tmp_path / 'x' / 'config.toml').exists()
    with pytest.raises(SystemExit, match='not one of'):
        cli.main(['report', str(run / 'config.toml'), '--track', 'C'])


def test_every_viewer_page_renders_for_a_track(run, monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    import diffgrammar.view
    monkeypatch.setenv('DIFFGRAMMAR_CONFIG', str(run / 'results' / 'B' / 'config.toml'))
    at = testing.AppTest.from_file(str(Path(diffgrammar.view.__file__).parent / 'app.py'), default_timeout=300)
    at.run()
    pages = [o.content for o in at.button_group(key='page').proto.options]
    assert 'Pair effects' in pages
    for page in pages:
        at.button_group(key='page').set_value(page)
        at.run()
        assert not at.exception, page
