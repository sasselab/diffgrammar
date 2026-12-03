"""Genes by chromatin contact: a region gets the genes whose TSS lies in the other anchor of a contact overlapping it."""
import gzip

import pytest

from diffgrammar import expression as X

TSS = 'chrom,tss,gene\nchr1,1000,NEAR\nchr1,50500,LOOPED\nchr1,90000,OTHER\nchr2,3000,TRANS\n'


def cfg_with(tmp_path, **expression):
    (tmp_path / 'tss.csv').write_text(TSS)
    return {'run': {'out_dir': str(tmp_path)}, 'expression': {'assign': 'contacts', 'genes': str(tmp_path / 'tss.csv'),
                                                              **expression}}


def genes(cfg, coords):
    got = X.assign_genes(cfg, coords)
    return {c: set(got.loc[got['coord'] == c, 'gene']) for c in coords}


def test_bedpe_without_header_both_directions_and_no_nearest_guess(tmp_path):
    f = tmp_path / 'loops.bedpe'
    # region at 1,100 loops to 50,000-51,000 (LOOPED); a contact written the other way round links 89,000 to 1,500
    f.write_text('chr1\t1000\t2000\tchr1\t50000\t51000\tl1\t12\n'
                 'chr1\t49000\t49500\tchr1\t80000\t81000\tl2\t3\n'
                 'chr1\t89500\t90500\tchr1\t1500\t1800\tl3\t8\n')
    cfg = cfg_with(tmp_path, contacts=str(f))
    got = genes(cfg, ['chr1:1100-1300', 'chr1:60000-60200', 'chr1:1600-1700'])
    assert got['chr1:1100-1300'] == {'LOOPED'}                   # not NEAR, although NEAR's TSS is 100 bp away
    assert got['chr1:60000-60200'] == set()                       # no anchor overlaps it, and no nearest-gene guess
    assert got['chr1:1600-1700'] == {'LOOPED', 'OTHER'}           # anchor 2 of the third contact counts too


def test_header_names_thresholds_padding_and_trans(tmp_path):
    f = tmp_path / 'loops.tsv.gz'
    with gzip.open(f, 'wt') as fh:
        fh.write('#chr1\tx1\tx2\tchr2\ty1\ty2\tobserved\tfdrDonut\n'
                 'chr1\t1000\t2000\tchr1\t50600\t51000\t40\t0.001\n'        # LOOPED's TSS 100 bp outside this anchor
                 'chr1\t1000\t2000\tchr2\t2500\t3500\t2\t0.2\n')            # a weak trans contact
    cfg = cfg_with(tmp_path, contacts=str(f))
    assert genes(cfg, ['chr1:1100-1300'])['chr1:1100-1300'] == {'TRANS'}
    cfg['expression']['anchor_padding'] = 200
    assert genes(cfg, ['chr1:1100-1300'])['chr1:1100-1300'] == {'LOOPED', 'TRANS'}
    cfg['expression']['contact_min'] = {'observed': 10}
    cfg['expression']['contact_max'] = {'fdrDonut': 0.05}
    assert genes(cfg, ['chr1:1100-1300'])['chr1:1100-1300'] == {'LOOPED'}
    cfg['expression']['contact_min'] = {'nope': 1}
    with pytest.raises(SystemExit, match='contact_min'):
        X.assign_genes(cfg, ['chr1:1100-1300'])


def test_fallback_to_the_nearest_gene_and_captions(tmp_path):
    f = tmp_path / 'loops.bedpe'
    f.write_text('chr1\t1000\t2000\tchr1\t50000\t51000\n')
    cfg = cfg_with(tmp_path, contacts=str(f), fallback='closest')
    got = genes(cfg, ['chr1:1100-1300', 'chr1:89000-89100'])
    assert got == {'chr1:1100-1300': {'LOOPED'}, 'chr1:89000-89100': {'OTHER'}}
    assert 'other anchor of a contact in loops.bedpe' in X.describe(cfg) and 'nearest TSS' in X.describe(cfg)
    cfg['expression']['fallback'] = 'nearest'
    with pytest.raises(SystemExit, match='fallback'):
        X.assign_genes(cfg, ['chr1:1100-1300'])


def test_contacts_rule_says_what_it_needs(tmp_path):
    with pytest.raises(SystemExit, match='contacts'):
        X.assign_genes({'run': {}, 'expression': {'assign': 'contacts', 'genes': 'x'}}, ['chr1:1-2'])
    with pytest.raises(SystemExit, match='genes'):
        X.assign_genes({'run': {}, 'expression': {'assign': 'contacts', 'contacts': 'x'}}, ['chr1:1-2'])


def test_chromosome_names_with_or_without_chr(tmp_path):
    f = tmp_path / 'loops.txt'
    f.write_text('1\t1000\t2000\t1\t50000\t51000\n')                      # a loop list without the chr prefix
    cfg = cfg_with(tmp_path, contacts=str(f))
    assert genes(cfg, ['chr1:1100-1300'])['chr1:1100-1300'] == {'LOOPED'}
