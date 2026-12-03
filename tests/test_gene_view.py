"""From a gene back to its regions, and a gene run's elements (view.data.gene_ocrs, gene_motifs, gene_elements)."""
import matplotlib
matplotlib.use('Agg')

from pathlib import Path

import numpy as np

from test_pipeline import run  # noqa: F401  (the toy pipeline run, a module fixture)
from test_expression import an_expr  # noqa: F401  (the toy run with an expression table linking each region to a gene)

from diffgrammar import Analysis
from diffgrammar.view import data as V


def _first_link(an):
    links = an.region_genes.sort_values('coord').iloc[0]
    return links['coord'], links['gene']


def test_a_gene_back_to_its_regions(an_expr):  # noqa: F811
    coord, gene = _first_link(an_expr)
    t = V.gene_ocrs(an_expr, gene.lower())                    # names match without case
    assert list(t['coord']) == [coord]
    r = t.iloc[0]
    lfc = V.gene_expression(an_expr, gene)['log2fc']
    assert bool(r['attributed']) and r['stage'] == 'Included'
    assert r['concordance'] == (V.SAME if np.sign(r['change']) == np.sign(lfc) else V.OPPOSITE)
    assert isinstance(r['motifs'], str) and r['n'] >= 1
    assert np.isnan(r['kb'])                                    # no TSS positions in this run's [expression]
    m = V.gene_motifs(t)
    assert set(m.columns) == {'motif', V.SAME, V.OPPOSITE, V.NOT_DIFF}
    assert m[[V.SAME, V.OPPOSITE]].to_numpy().sum() == len([x for x in r['motifs'].split(',') if x.strip()])


def test_distance_to_the_tss_when_the_run_names_gene_positions(an_expr, tmp_path):  # noqa: F811
    coord, gene = _first_link(an_expr)
    chrom, span = coord.split(':')
    mid = sum(map(int, span.split('-'))) / 2
    (tmp_path / 'tss.csv').write_text(f'chrom,tss,gene\n{chrom},{int(mid + 5000)},{gene}\n{chrom},{int(mid + 90000)},{gene}\n')
    conf = Path(an_expr.cfg['_path']).with_name('with_tss.toml')          # beside the run's config, for its relative paths
    conf.write_text(open(an_expr.cfg['_path']).read() + f'genes = "{tmp_path / "tss.csv"}"\n')
    t = V.gene_ocrs(Analysis(conf), gene)
    assert np.isclose(t['kb'].iloc[0], -5.0, atol=0.001)       # the nearer of the gene's two TSS, upstream of it


def test_elements_add_up_to_the_region_contributions(an_expr):  # noqa: F811
    assert not V.gene_run(an_expr)
    coord, _ = _first_link(an_expr)
    el, info = V.gene_elements(an_expr, coord)
    ex = V.region(an_expr, coord)
    contrib = np.asarray(ex.record['contributions'], float)
    assert np.isclose(info['total'], contrib.sum())
    for q, c in zip(sorted(ex.seqlets, key=lambda q: (q['start'] + q['end']) / 2), el['contribution']):
        assert np.isclose(c, contrib[q['start']:q['end']].sum())
    assert not info['relative_to_tss'] and np.isclose(el['kb'].iloc[0], (el['start'].iloc[0] + el['end'].iloc[0]) / 2000)


def test_elements_point_where_their_seqlets_do(an_expr):  # noqa: F811
    coord, _ = _first_link(an_expr)
    el, _ = V.gene_elements(an_expr, coord)
    ex = V.region(an_expr, coord)
    assert np.allclose(el['b'] - el['a'], el['contribution'])
    assert np.allclose(np.abs(el['effect']), np.abs(el['contribution']))
    assert (el['repressive'] == (el['a'] + el['b'] < 0)).all()
    assert np.array_equal(np.sign(el['effect']), np.sign(el['b'].abs() - el['a'].abs()))
    seqlets = sorted(ex.seqlets, key=lambda q: (q['start'] + q['end']) / 2)
    pairs = [(int(q['sign']), int(np.sign(e))) for q, e in zip(seqlets, el['effect']) if q['sign']]   # sign 0: equal in both
    assert pairs and all(s == e for s, e in pairs)                                           # the seqlet's polarity rule


def test_elements_relative_to_the_tss(an_expr, tmp_path):  # noqa: F811
    coord, _ = _first_link(an_expr)
    conf = Path(an_expr.cfg['_path']).with_name('tss_run.toml')
    text = open(an_expr.cfg['_path']).read()
    conf.write_text(text.replace('[run]\n', '[run]\ntss_position = 100\n', 1))
    el, info = V.gene_elements(Analysis(conf), coord)
    assert info['relative_to_tss']
    assert np.allclose(el['kb'], ((el['start'] + el['end']) / 2 - 100) / 1000)
