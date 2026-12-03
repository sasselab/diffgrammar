"""Differential expression next to motifs: reading tables, the two assignment rules, candidate TFs and targets."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from test_pipeline import run  # noqa: F401  (the toy pipeline run, a module fixture)

from diffgrammar import config as C
from diffgrammar import expression as X


def cfg_with(tmp_path, **expression):
    return {'run': {'out_dir': str(tmp_path)}, 'expression': expression}


@pytest.mark.parametrize('sep', ['\t', ',', ' '])
def test_any_delimiter_and_direction(tmp_path, sep):
    f = tmp_path / 'de.txt'
    f.write_text('\n'.join(sep.join(r) for r in (['gene_name', 'baseMean', 'log2FoldChange', 'padj'], ['Foxa1', '10', '2', '0.01'], ['Foxa1', '10', '9', '0.5'],
                                                 ['Sox2', '5', 'NA', '1'])) + '\n')
    t = X.de_table(cfg_with(tmp_path, deseq2=str(f)))
    assert t['gene'].tolist() == ['Foxa1'] and t['log2fc'].iat[0] == 2 and t['base_mean'].iat[0] == 10     # the first of a repeated gene; NA dropped
    assert X.de_table(cfg_with(tmp_path, deseq2=str(f), direction='a_over_b'))['log2fc'].iat[0] == -2
    with pytest.raises(SystemExit):
        X.de_table(cfg_with(tmp_path, deseq2=str(f), direction='sideways'))


def test_unnamed_gene_column_and_renamed_columns(tmp_path):
    f = tmp_path / 'r.csv'
    f.write_text('"",log2FC,FDR\nA,1,0.1\n')
    t = X.de_table(cfg_with(tmp_path, deseq2=str(f), columns={'log2fc': 'log2FC', 'padj': 'FDR'}))
    assert t.iloc[0][['gene', 'log2fc', 'padj']].tolist() == ['A', 1, 0.1]


def test_interval_links_overlap_and_filter(tmp_path):
    f = tmp_path / 'abc.csv'
    pd.DataFrame({'chr': ['chr1', 'chr1', 'chr1', 'chr2'], 'start': [100, 500, 90, 100], 'end': [200, 600, 101, 200], 'TargetGene': ['A', 'B', 'C', 'D'],
                  'class': ['promoter', 'promoter', 'genic', 'promoter']}).to_csv(f, index=False)
    cfg = cfg_with(tmp_path, assign='table', assignments=str(f), assignment_columns={'chrom': 'chr', 'gene': 'TargetGene'})
    got = X.assign_genes(cfg, ['chr1:150-160', 'chr1:100-500', 'chr3:1-2'])
    assert set(map(tuple, got.to_numpy())) == {('chr1:150-160', 'A'), ('chr1:100-500', 'A'), ('chr1:100-500', 'C')}     # half-open: B starts at 500
    cfg['expression']['assignment_filter'] = {'class': 'promoter'}
    assert set(X.assign_genes(cfg, ['chr1:100-500'])['gene']) == {'A'}
    cfg['expression']['assignment_filter'] = {'class': ['promoter', 'genic']}
    assert set(X.assign_genes(cfg, ['chr1:100-500'])['gene']) == {'A', 'C'}
    cfg['expression']['assignment_filter'] = {'nope': 'x'}
    with pytest.raises(SystemExit, match='no column'):
        X.assign_genes(cfg, ['chr1:100-500'])


def test_links_by_region_id(tmp_path):
    f = tmp_path / 'links.tsv'
    f.write_text('coord\tgene\nchr1:1-2\tA\nchr9:1-2\tB\n')
    got = X.assign_genes(cfg_with(tmp_path, assign='table', assignments=str(f)), ['chr1:1-2'])
    assert got.to_numpy().tolist() == [['chr1:1-2', 'A']]


def test_closest_gene_from_a_table_and_a_gtf(tmp_path):
    f = tmp_path / 'tss.csv'
    f.write_text('chrom,tss,gene\nchr1,100,A\nchr1,1000,B\nchr2,5,C\n')
    cfg = cfg_with(tmp_path, assign='closest', genes=str(f))
    got = dict(map(tuple, X.assign_genes(cfg, ['chr1:90-110', 'chr1:800-900', 'chr3:1-2']).to_numpy()))
    assert got == {'chr1:90-110': 'A', 'chr1:800-900': 'B'}
    cfg['expression']['max_distance'] = 50
    assert X.assign_genes(cfg, ['chr1:800-900']).empty
    g = tmp_path / 'g.gtf'
    g.write_text('chr1\tx\tgene\t100\t200\t.\t+\t.\tgene_id "E1"; gene_name "P";\nchr1\tx\tgene\t900\t1000\t.\t-\t.\tgene_id "E2"; gene_name "M";\n'
                 'chr1\tx\texon\t100\t120\t.\t+\t.\tgene_id "E1"; gene_name "P";\n')
    cfg = cfg_with(tmp_path, assign='closest', genes=str(g))
    got = dict(map(tuple, X.assign_genes(cfg, ['chr1:90-110', 'chr1:990-1010', 'chr1:880-900']).to_numpy()))
    assert got['chr1:90-110'] == 'P' and got['chr1:990-1010'] == 'M'
    assert got['chr1:880-900'] == 'M'                  # the TSS of a minus-strand gene is its end, yet still the nearer one


def test_a_missing_rule_says_what_is_needed(tmp_path):
    with pytest.raises(SystemExit, match='assignments'):
        X.assign_genes(cfg_with(tmp_path, assign='table'), ['chr1:1-2'])
    with pytest.raises(SystemExit, match='genes'):
        X.assign_genes(cfg_with(tmp_path, assign='closest'), ['chr1:1-2'])
    with pytest.raises(SystemExit, match='must be'):
        X.assign_genes(cfg_with(tmp_path, assign='nearest'), ['chr1:1-2'])
    assert X.assign_genes({'run': {}}, ['chr1:1-2']).empty and X.de_table({'run': {}}) is None


def test_candidate_tfs_follow_the_matrices_and_the_best_matches():
    de = pd.DataFrame({'gene': ['Foxa1', 'Gata1', 'Tal1', 'Fosl2', 'Jun', 'Skip'], 'log2fc': [1.0, 2, 3, 4, 5, 6], 'padj': [0.01, 0.5, 0.5, 0.01, 0.2, np.nan], 'base_mean': 1.0})
    ann = pd.DataFrame({'name': ['FOXA1', 'GATA1::TAL1', 'GATA1', 'FOSL2::JUN', 'SKIP'], 'subfamily': ['N', 'G', 'G', 'F', 'F']})
    fam = pd.DataFrame({'cluster': [1, 2, 3], 'subfamily': ['N', 'G', 'F'], 'n_seqlets': [5, 5, 5]})
    hits = {1: [{'tf': 'FOXA1'}], 2: [{'tf': 'GATA1'}], 3: [{'tf': 'FOSL2::JUN'}, {'tf': 'A'}, {'tf': 'B'}, {'tf': 'SKIP'}]}
    got = X.tf_members(de, ann, fam, hits, 'subfamily', ['N', 'G', 'F', 'none'])
    assert got['N']['gene'].tolist() == ['Foxa1']
    assert got['G']['gene'].tolist() == ['Gata1']                           # TAL1 has no matrix of its own here, and is not a best match
    assert set(got['F']['gene']) == {'Fosl2', 'Jun'}                        # both partners of a best match; a gene without padj is left out
    assert got['none'].empty


def test_each_gene_counts_once_and_few_genes_are_not_tested():
    de = pd.DataFrame({'gene': list('ABCDEF'), 'log2fc': [1.0, 2, 3, 4, 5, -6]})
    links = pd.DataFrame({'coord': ['r1', 'r2', 'r2', 'r3'], 'gene': ['A', 'A', 'B', 'zzz']})
    assert sorted(X.target_values(de, links, ['r1', 'r2', 'r3'])) == [1.0, 2.0]
    assert np.isnan(X.wilcoxon_p(np.array([1.0, 2.0])))
    assert 0 < X.wilcoxon_p(de['log2fc'].to_numpy()) <= 1


@pytest.fixture(scope='module')
def an_expr(run, tmp_path_factory):  # noqa: F811
    from diffgrammar import Analysis
    from diffgrammar import cli
    _, out = run
    root = out.parent
    meta = pd.read_parquet(out / 'seqlets' / 'meta.parquet')
    coords = meta['coord'].unique()
    d = tmp_path_factory.mktemp('expr')
    genes = [f'G{k}' for k in range(len(coords))]
    rng = np.random.default_rng(0)
    pd.DataFrame({'gene_name': genes + ['Gata1'], 'log2FoldChange': rng.normal(1, 1, len(genes) + 1), 'padj': 0.01, 'baseMean': 5.0}).to_csv(d / 'de.tsv', sep='\t', index=False)
    pd.DataFrame({'coord': coords, 'gene': genes}).to_csv(d / 'links.csv', index=False)
    conf = root / 'config_expr.toml'
    conf.write_text((root / 'config.toml').read_text() + f'\n[expression]\ndeseq2 = "{d}/de.tsv"\nassign = "table"\nassignments = "{d}/links.csv"\n')
    cli.step_report(C.load(conf))
    return Analysis(conf)


def test_report_writes_the_expression_outputs(an_expr):
    rdir = an_expr.out / 'report'
    assert (rdir / 'motif_targets.png').exists()
    t = pd.read_csv(rdir / 'motif_targets.csv')
    assert X.ALL_REGIONS in set(t['motif']) and t.loc[t['motif'] == X.ALL_REGIONS, 'q'].isna().all()
    assert t.loc[t['motif'] != X.ALL_REGIONS, 'q'].notna().any()
    assert t.loc[t['motif'] == X.ALL_REGIONS, 'genes'].sum() == an_expr.seqlets.meta.drop_duplicates(['set_name', 'coord']).shape[0]


def test_effects_can_be_coloured_by_the_assigned_gene(an_expr):
    from diffgrammar.effects import Motif, color_options
    c = int(an_expr.clusters['cluster'].iat[0])
    x, y = Motif('A', clusters=[c]), Motif('B', clusters=[c])
    t = an_expr.pair_effects(x, y)
    assert len(t) and t['gene_lfc'].notna().all() and 'gene_lfc' in color_options(an_expr, t, x, y) and t['genes'].str.startswith('G').all()


def test_the_viewer_shows_expression_and_an_export_keeps_it(an_expr, tmp_path, monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    from pathlib import Path
    from diffgrammar import Analysis, export
    from diffgrammar.view import data as V
    app = str(Path(V.__file__).parent / 'app.py')
    monkeypatch.setenv('DIFFGRAMMAR_CONFIG', an_expr.cfg['_path'])
    at = testing.AppTest.from_file(app, default_timeout=120)
    at.run()
    at.button_group(key='page').set_value('Families')
    at.run()                                                               # expression sits with the motifs it is about
    assert not at.exception and any('Nearby genes' in c.value for c in at.caption)
    if V.group_expression(an_expr, 'subfamily'):
        assert any('TF RNA-seq' in e.proto.spec for e in at.get('vega_lite_chart'))
    dst = export.run(an_expr.cfg, str(tmp_path / 'share'), n_regions=2, n_motifs=1, log=lambda *a: None)
    an = Analysis(dst / 'config.toml')
    assert an.cfg['expression']['assign'] == 'stored' and an.expression_table.equals(an_expr.expression_table)
    assert set(map(tuple, an.region_genes.to_numpy())) == set(map(tuple, an_expr.region_genes.to_numpy()))
    assert 'links.csv' in X.describe(an.cfg) and an.plot_motif_targets() is not None
    monkeypatch.setenv('DIFFGRAMMAR_CONFIG', str(dst / 'config.toml'))
    at = testing.AppTest.from_file(app, default_timeout=120)
    at.run()
    at.button_group(key='page').set_value('Families')
    at.run()
    assert not at.exception and any('links.csv' in c.value for c in at.caption)


def test_a_motif_is_compared_with_the_rest_of_its_set(an_expr):
    t, values = an_expr.motif_targets()
    assert {'p_rest', 'q_rest', 'rest_genes', 'rest_median'} <= set(t.columns)
    base = t[t['motif'] == X.ALL_REGIONS]
    assert base['p_rest'].isna().all() and base['q_rest'].isna().all() and (base['rest_genes'] == 0).all()
    rows = t[t['motif'] != X.ALL_REGIONS].merge(base[['set_name', 'genes']].rename(columns={'genes': 'n_all'}), on='set_name')
    assert (rows['genes'] + rows['rest_genes'] == rows['n_all']).all()         # each gene of the set on exactly one side
    assert (rows['q_rest'].dropna() >= rows['p_rest'].dropna() - 1e-12).all()


def test_the_rest_test_finds_a_shift_and_needs_enough_genes():
    high, low = np.linspace(2, 3, 20), np.linspace(-1, 0, 20)
    assert X.rest_test(high, low) < 1e-6
    assert X.rest_test(low + 1e-9, low) > 0.5
    assert np.isnan(X.rest_test(high[:4], low)) and np.isnan(X.rest_test(high, low[:4]))
