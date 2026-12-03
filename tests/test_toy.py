"""The toy model's planted grammar, its data, and the ways a predictor is named."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')

from diffgrammar import config as C
from diffgrammar import plotting as P
from diffgrammar import toy
from diffgrammar.marginalize import load_predictor
from diffgrammar.sequence import one_hot


def _predict(pred, *sites, L=200):
    s = ['A'] * L
    for seq, pos in sites:
        s[pos:pos + len(seq)] = list(seq)
    return pred.predict(one_hot(''.join(s)).T[None].copy())[0, 0, :, 0]


def test_the_toy_reads_its_grammar():
    pred = toy.make_predictor()
    g, f, h, e = (toy.MOTIFS[k][0] for k in ('GATA', 'FOXA', 'HNF4', 'EBOX'))
    base = _predict(pred)
    gata, ebox = _predict(pred, (g, 90)) - base, _predict(pred, (e, 90)) - base
    assert gata[0] > 2.5 and abs(gata[1]) < 0.05                     # A only
    assert abs(ebox[0] - ebox[1]) < 0.05 and ebox[0] > 1.5            # both alike
    coop = lambda gap: _predict(pred, (f, 50), (h, 58 + gap)) - _predict(pred, (f, 50)) - _predict(pred, (h, 58 + gap)) + base
    near, far = coop(0), coop(60)
    assert near[1] > 2 and abs(near[0]) < 0.1 and np.allclose(far, 0, atol=1e-3)


def test_make_data_writes_a_genome_and_measured_regions(tmp_path):
    r = toy.make_data(tmp_path, n_regions=40, n_chroms=2)
    assert len(r) == 40 and set(r['chrom']) == {'chr1', 'chr2'} and {'A', 'B', 'kind'} <= set(r.columns)
    assert (tmp_path / 'genome.fa').exists() and pd.read_csv(tmp_path / 'regions.csv').shape == r.shape
    assert (r['end'] - r['start'] == toy.SEQ_LEN).all()
    assert r.groupby('kind')['A'].median()['gata'] > r.groupby('kind')['B'].median()['gata']


def test_a_predictor_is_named_by_module_or_by_file(tmp_path):
    f = tmp_path / 'c.toml'
    f.write_text('[attribute]\npredictor = "diffgrammar.toy:make_predictor"\n[marginalize]\npredictor = "m.py:make"\n')
    cfg = C.load(f)
    assert cfg['attribute']['predictor'] == 'diffgrammar.toy:make_predictor'           # left as a module spec
    assert cfg['marginalize']['predictor'] == f'{tmp_path}/m.py:make'                   # a file, made absolute
    assert load_predictor('diffgrammar.toy:make_predictor').tracks == toy.TRACKS


@pytest.mark.parametrize('measured', [True, False])
def test_region_selection_figure_draws(measured):
    rng = np.random.default_rng(0)
    cand = pd.DataFrame({'pred_diff': rng.normal(size=50), 'log2fc': rng.normal(size=50),
                         'selected': rng.random(50) > 0.5, 'class': rng.choice(['A_high', 'B_high'], 50)})
    if measured:
        cand['meas_diff'] = cand['pred_diff'] + rng.normal(0, 0.2, 50)
    assert P.plot_region_selection(cand).axes
