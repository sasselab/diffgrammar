"""The pair regression (diffgrammar.pair_regression) on simulated regions, and its readers on small files."""
import numpy as np
import pandas as pd


def _simulate(rng, n=5000, freq=(0.3, 0.3, 0.2, 0.25), close_effect=0.0, mains=(-0.4, -0.2, 0.3, 0.0)):
    """Regions carrying keys k0..k3 at one site each; k0 and k1 close (<= 5 bp) in half the regions with both."""
    keys = [f'k{i}' for i in range(len(freq))]
    P = rng.random((n, len(keys))) < np.asarray(freq)
    rows, close = [], np.zeros(n, bool)
    for r in range(n):
        starts = {}
        for i in np.flatnonzero(P[r]):
            starts[i] = int(rng.integers(0, 230))
        if P[r, 0] and P[r, 1] and rng.random() < 0.5:
            starts[1] = min(239, starts[0] + 10 + int(rng.integers(0, 5)))     # k1 right after k0
            close[r] = True
        rows += [{'seq': r, 'key': keys[i], 'start': s, 'end': s + 10} for i, s in starts.items()]
    y = P.astype(float) @ np.asarray(mains) + close_effect * close + rng.normal(0, 0.5, n)
    cov = np.column_stack([np.log1p(P.sum(axis=1)), rng.random(n)])
    return y, P, keys, cov, np.arange(n) // 20, pd.DataFrame(rows), close


def test_fit_pairs_finds_a_planted_close_interaction():
    from diffgrammar.pair_regression import fit_pairs
    y, P, keys, cov, blocks, hits, close = _simulate(np.random.default_rng(1), close_effect=-0.6)
    pairs, families, info = fit_pairs(y, np.full(len(y), 0.01), P, keys, cov, blocks, hits)
    ab = pairs.set_index(['a', 'b']).loc[('k0', 'k1')]
    assert ab['pair'] < -0.2 and ab['p'] < 1e-6 and ab['q'] <= 0.05
    assert abs(ab['close'] + 0.6) < 0.15 and abs(ab['far']) < 0.15 and ab['n_close'] >= close.sum()   # plus some by chance
    others = pairs[~((pairs['a'] == 'k0') & (pairs['b'] == 'k1'))]
    assert (others['pair'].abs() < 0.12).all() and others['p'].min() > 1e3 * ab['p']   # pairs sharing k0 or k1 pick up a
    assert ab['q_cond'] <= 0.05 and (others['q_cond'] > 0.05).all()    # little of it, gone with it in the model
    assert info['blocks'] == 250 and info['families_in_model'] == 4
    fam = families.set_index('key')
    assert fam.loc['k2', 'effect'] > 0.1 and fam.loc['k2', 'p'] < 1e-3   # a main effect the pair does not touch


def test_fit_pairs_skips_a_family_nested_in_another():
    from diffgrammar.pair_regression import fit_pairs
    y, P, keys, cov, blocks, hits, _ = _simulate(np.random.default_rng(3))
    P[:, 3] &= P[:, 0]                                                     # k3 only where k0 is: a nested matrix
    pairs, _, _ = fit_pairs(y, np.full(len(y), 0.01), P, keys, cov, blocks, hits)
    assert ('k0', 'k3') not in set(zip(pairs['a'], pairs['b'])) and len(pairs) == 5


def test_fit_pairs_holds_its_level_without_pairs():
    from diffgrammar.pair_regression import fit_pairs
    rng = np.random.default_rng(5)
    p = []
    for _ in range(8):
        y, P, keys, cov, blocks, hits, _ = _simulate(rng, n=3000, freq=(0.3, 0.3, 0.25, 0.2, 0.35, 0.15),
                                                     mains=(-0.4, -0.2, 0.3, 0.1, 0.0, 0.2))
        pairs, _, _ = fit_pairs(y, rng.uniform(0.01, 0.2, len(y)) ** 2, P, keys, cov, blocks, hits)
        p.append(pairs['p'].to_numpy())
    p = np.concatenate(p)
    assert len(p) == 8 * 15 and np.mean(p <= 0.05) <= 0.1 and np.mean(p <= 0.5) > 0.3


def test_regions_table_joins_the_errors_and_leaves_out_rows(tmp_path):
    from diffgrammar.pair_regression import regions_table
    pd.DataFrame({'coord': ['chr1:0-250', 'chr1:500-750', 'chr2:0-250', 'chr2:900-1150', 'peak_9'],
                  'lfc': [1.0, -2.0, 0.5, np.nan, 3.0], 'stage': ['in', 'in', 'low', 'in', 'in'],
                  'OCR': ['a', 'b', 'c', 'd', 'e']}).to_parquet(tmp_path / 'regions.parquet')
    pd.DataFrame({'OCR': ['a', 'b', 'c', 'd'], 'lfcSE': [0.1, 0.2, 0.3, 0.4]}).to_csv(tmp_path / 'de.csv', index=False)
    t = regions_table({'regions': str(tmp_path / 'regions.parquet'), 'standard_errors': str(tmp_path / 'de.csv'),
                       'on': 'OCR', 'exclude': {'stage': ['low']}, 'columns': {'log2fc': 'lfc', 'lfcse': 'lfcSE'}})
    assert list(t['coord']) == ['chr1:0-250', 'chr1:500-750'] and list(t['lfcse']) == [0.1, 0.2]
    plain = regions_table({'regions': str(tmp_path / 'regions.parquet'), 'columns': {'log2fc': 'lfc'}})
    assert len(plain) == 3 and plain['lfcse'].isna().all()                # no NaN fold change, no coordinate-less row


def test_sequences_reads_the_centre_of_each_region(tmp_path):
    from diffgrammar.pair_regression import sequences
    from diffgrammar.sequence import decode
    chrom = ''.join(np.random.default_rng(0).choice(list('ACGT'), 1000))
    (tmp_path / 'g.fa').write_text('>chr1\n' + '\n'.join(chrom[i:i + 60] for i in range(0, 1000, 60)) + '\n')
    onehot, gc, cpg, ch, centre, have = sequences(pd.Series(['chr1:100-150', 'chr1:0-10', 'chrZ:5-55']),
                                                  str(tmp_path / 'g.fa'), window=30)
    assert onehot.shape == (3, 4, 30) and list(have) == [True, True, False] and list(centre) == [125, 5, 30]
    assert decode(onehot[0]) == chrom[110:140]
    assert decode(onehot[1]) == 'N' * 10 + chrom[0:20]                     # past the chromosome start: N
    assert np.isclose(gc[0], sum(b in 'GC' for b in chrom[110:140]) / 30)
