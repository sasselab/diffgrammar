"""Unit tests on synthetic data: no project files, no GPU."""
import json

import numpy as np
import pytest

from diffgrammar.contrast import Contrast, RegionAttributions, contrast_record
from diffgrammar.marginalize.design import Design, Geometry, realise
from diffgrammar.marginalize.run import insert
from diffgrammar.seqlets import _find_runs, _split_at_valleys, call_seqlets, collect_seqlets
from diffgrammar.sequence import decode, one_hot


def _record(contribs, rid='s||c||r'):
    L = len(contribs)
    onehot = np.zeros((L, 4))
    onehot[np.arange(L), 0] = 1
    hyp = np.zeros((L, 4))
    hyp[:, 0] = contribs
    return {'record': rid, 'contributions': np.asarray(contribs, float), 'attributions': hyp,
            'pred': float(np.sum(contribs)), 'baseline': 0.0, 'set_name': 's', 'contrast': 'c', 'coord': 'r'}


def test_find_runs_splits_on_sign_and_gaps():
    c = np.zeros(60)
    c[10:16] = 1.0
    c[16:22] = -1.0
    c[40:44] = 1.0
    runs = _find_runs(c, cut=0.5, max_gap=1, min_size=4)
    assert runs == [(10, 16), (16, 22), (40, 44)]


def test_valley_split_and_min_size():
    c = np.zeros(80)
    c[10:30] = 1.0
    c[30] = 0.1                       # valley
    c[31:50] = 1.0
    assert _split_at_valleys(c, 10, 50, max_len=30) == [(10, 30), (31, 50)]


def test_seqlet_threshold_is_fraction_of_budget():
    c = np.zeros(100)
    c[20:26] = 2.0
    c[60:66] = 0.2                    # below 5% of the budget of 13.2
    s = collect_seqlets([_record(c)], pct=0.05, max_gap=1)
    assert list(zip(s.meta.start, s.meta.end)) == [(20, 26)]
    assert s.get_cwm(0).shape == (6, 4) and np.isclose(s.get_cwm(0)[:, 0].max(), 1.0)


def test_polarity_flips_repressive_seqlets():
    c = np.zeros(100)
    c[20:26] = -2.0                   # the difference is negative ...
    rec = _record(-c)
    rec['contributions'] = c
    rec['pred'] = 12.0
    rec['polarity'] = np.where(np.arange(100) < 50, -1.0, 0.0)   # ... and the motif represses in both
    s, thr = call_seqlets([rec], pct=0.05, max_gap=1)
    assert bool(s.meta.repressive.iloc[0]) and s.meta.sign.iloc[0] == 1
    assert thr.n_seqlets.iloc[0] == 1


def test_contrast_is_group_mean_difference_and_completeness_budget():
    L = 50
    oh = one_hot('A' * L)
    hyp = {t: np.zeros((L, 4)) for t in ('a1', 'a2', 'b1')}
    hyp['a1'][:, 0], hyp['a2'][:, 0], hyp['b1'][:, 0] = 1.0, 3.0, 5.0
    r = RegionAttributions('chr1:0-50', 'set', oh, hyp)
    rec = contrast_record(r, Contrast('x', ['a1', 'a2'], ['b1']))
    assert np.allclose(rec['contributions'], 3.0) and rec['budget_source'] == 'completeness'
    assert np.isclose(rec['pred'], 150.0) and np.allclose(rec['polarity'], 3.5)
    r.budgets = {'x': -140.0}
    rec = contrast_record(r, Contrast('x', ['a1', 'a2'], ['b1']), budget='auto')
    assert rec['budget_source'] == 'stored' and rec['pred'] == 140.0
    assert contrast_record(RegionAttributions('r', 's', oh, hyp), Contrast('y', ['a1'], ['b1']), 'stored') is None


def test_contrast_rejects_overlapping_groups():
    with pytest.raises(ValueError):
        Contrast('x', ['t1', 't2'], ['t2'])


def test_realise_is_deterministic_and_subset_reproducible():
    a, ca = realise('ACGNNRT', 50, seed=7)
    b, cb = realise('ACGNNRT', 50, seed=7)
    assert (a == b).all() and (ca == cb).all()
    assert (a.sum(-1) == 1).all()
    sub, _ = realise('ACGNNRT', 50, seed=7)
    assert (sub[[3, 9]] == a[[3, 9]]).all()
    assert decode(a[0])[:3] == 'ACG' and decode(a[0])[5] in 'AG'


def test_layouts_stay_in_window():
    g = Geometry(seq_len=2048, window=512, spacings=list(range(0, 501)))
    a, p = g.layout_spacing(6, 15)
    ok = a >= 0
    assert ok.sum() == 512 - 6 - 15 + 1
    assert (a[ok] >= g.window_start).all() and (p[ok] + 15 <= g.window_start + 512).all()
    assert ((p[ok] - (a[ok] + 6)) == np.asarray(g.spacings)[ok]).all()


def test_insert_leaves_backgrounds_intact():
    bg = np.zeros((3, 4, 20), np.float32)
    bg[:, 3] = 1                                              # all T
    oh = np.broadcast_to(one_hot('ACG'), (2, 3, 4)).copy()
    x = insert(bg, np.array([0, 2]), [(np.array([5, 10]), oh)])
    assert decode(x[0])[5:8] == 'ACG' and decode(x[1])[10:13] == 'ACG'
    assert (bg[:, 3] == 1).all()


def test_partner_single_is_keyed_by_anchor_length():
    from diffgrammar.marginalize.run import wanted
    from diffgrammar.marginalize.store import stem
    d = Design.from_dict({'anchors': {'A9': 'ACCGGAAGT', 'A12': 'AAAGAGGAAGTG'}, 'partners': {'P': 'TGAGTCA'},
                          'groups': [{'geometry': 'pair_spacing', 'anchors': ['A9', 'A12'], 'partners': ['P']}]})
    singles = [w for w in wanted(d) if w[0] == 'partner_single']
    assert singles == [('partner_single', 'len9', 'P'), ('partner_single', 'len12', 'P')]
    assert stem('partner_single', 'len9', 'P') == 'partner_single__P__len9'
    assert stem('partner_single', None, 'P') == 'partner_single__P'


def test_prevalence_ratio_is_log2_with_pseudocount():
    import pandas as pd
    from diffgrammar.summaries import prevalence_ratio
    t = pd.DataFrame({'subfamily': ['M', 'M'], 'set_name': ['B', 'T'], 'contrast': ['c', 'c'],
                      'regions': [63, 7], 'prevalence_pct': [63.0, 7.0]})
    r = prevalence_ratio(t, 'subfamily', 'B', 'T')
    assert np.isclose(r['M'], np.log2((64 / 101) / (8 / 101)))


def test_class_sets_put_b_second_whatever_the_order():
    from diffgrammar.summaries import class_sets
    for sets in (['Treg_high', 'Tconv_high'], ['Tconv_high', 'Treg_high']):
        assert class_sets(sets, 'Tconv', 'Treg') == ['Tconv_high', 'Treg_high']
        assert class_sets(sets, 'Tconv', 'T') == ['Tconv_high', 'Treg_high']     # label_b names both: label_a decides
    for sets in (['seed_Treg', 'seed_Tconv'], ['design_Tconv', 'design_Treg']):  # the label after a prefix
        assert class_sets(sets, 'Tconv', 'Treg') == sorted(sets, key=lambda s: s.endswith('Treg'))
    assert class_sets(['Treg2_high', 'Tconv2_high'], 'Tconv', 'Treg') == ['Tconv2_high', 'Treg2_high']   # not a word
    assert class_sets(['x', 'y'], 'A', 'B') == ['x', 'y']                         # neither named: the order given
    assert class_sets(['x', 'y', 'z'], 'A', 'B') == []


def test_seqlets_keep_their_sequence_and_contribution():
    c = np.zeros(60)
    c[20:26] = 2.0
    rec = _record(c)
    rec['onehot'] = one_hot('A' * 20 + 'GGAAGT' + 'A' * 34)
    s = collect_seqlets([rec], pct=0.05, max_gap=1)
    assert s.meta.seq.iloc[0] == 'GGAAGT'
    assert np.allclose(s.get_contribution(0), s.get_cwm(0) * one_hot('GGAAGT'))


def test_merge_carries_sequences():
    import pandas as pd
    from diffgrammar.cluster import merge_overlapping_seqlets
    from diffgrammar.seqlets import from_cwms
    meta = pd.DataFrame({'set_name': 's', 'coord': 'r', 'contrast': ['c1', 'c2'], 'start': [10, 13],
                         'end': [16, 19], 'seq': ['ACGGAA', 'GAAGTC']})
    merged, _ = merge_overlapping_seqlets(from_cwms(meta, [np.ones((6, 4), np.float32)] * 2))
    assert merged.meta.seq.iloc[0] == 'ACGGAAGTC'


def test_member_consensus_places_members_in_the_consensus_frame():
    import pandas as pd
    from diffgrammar.cluster import member_consensus
    from diffgrammar.seqlets import from_cwms, reverse_complement_cwm
    cons = one_hot('ACGGAAGTCA') - 0.25
    fwd = one_hot('GGAAGTC') - 0.25                             # consensus positions 2-8, forward
    rev = reverse_complement_cwm(one_hot('CGGAAGTC') - 0.25)      # positions 1-8, called on the other strand
    s = from_cwms(pd.DataFrame({'seq': ['GGAAGTC', 'GACTTCCG']}), [fwd, rev])
    m = member_consensus(s, s.contributions(), np.array([0, 0]), [0], [cons], device='cpu')[0]
    assert m.shape == cons.shape
    assert np.allclose(m[2:9], one_hot('GGAAGTC') * 0.75) and np.allclose(m[1], one_hot('C')[0] * 0.375)
    assert np.allclose(m[[0, 9]], 0)


def test_contributions_keep_only_the_bases_present():
    import pandas as pd
    from diffgrammar.seqlets import from_cwms
    rng = np.random.default_rng(0)
    s = from_cwms(pd.DataFrame({'seq': ['GGAAGT', 'CACGTGA']}), [rng.normal(size=(6, 4)), rng.normal(size=(7, 4))])
    c = s.contributions()
    for i in range(2):
        assert np.allclose(c.get_cwm(i), s.get_contribution(i))
        assert ((c.get_cwm(i) != 0).sum(1) == 1).all()


def test_cluster_run_on_contributions_builds_contribution_consensus():
    import pandas as pd
    from diffgrammar.cluster import cluster_run
    from diffgrammar.seqlets import from_cwms
    rng = np.random.default_rng(1)
    seqs = ['TTGGAAGTGA'] * 8 + ['CCAATCAGCA'] * 8
    cwms = [one_hot(q) - 0.25 + rng.normal(scale=0.3, size=(10, 4)) for q in seqs]   # noisy hypothetical
    meta = pd.DataFrame({'seq': seqs, 'record': [f'r{i}' for i in range(16)], 'sign': 1, 'mot_max': 1.0})
    res = cluster_run(from_cwms(meta, cwms), merge=False, min_cluster_size=3, device='cpu', log=lambda m: None)
    assert len(res.cluster_ids) == 2 and len(set(res.labels[:8])) == 1 and res.labels[0] != res.labels[8]
    for m in res.consensus:
        assert ((m != 0).sum(1) <= 1).all()          # one base per position: the sequence, not its alternatives


def test_seqlets_keep_each_conditions_contribution():
    c = np.zeros(60)
    c[20:26] = 2.0                                   # B - A
    rec = _record(c)
    rec['polarity'] = np.zeros(60)
    rec['polarity'][20:26] = 1.0                     # (A + B) / 2, so A = 0 and B = 2 over the seqlet
    rec['polarity'][22] = -1.5                       # ... except one position where A = -2.5, B = -0.5
    s, _ = call_seqlets([rec], pct=0.05, max_gap=1)
    assert np.isclose(s.meta.mot_max_a.iloc[0], -2.5) and np.isclose(s.meta.mot_max_b.iloc[0], 2.0)


def test_report_clusters_split_by_direction_and_order_by_similarity():
    import pandas as pd
    from diffgrammar.summaries import order_by_similarity, report_clusters
    meta = pd.DataFrame({'cluster': [1] * 40 + [2] * 35 + [3] * 5, 'set_name': 's',
                         'mot_max': [1.0] * 40 + [-1.0] * 35 + [1.0] * 5})
    assert report_clusters(meta, ['s'], n=5, min_seqlets=10) == ([1], [2])
    r = np.array([[1, 0.1, 0.9], [0.1, 1, 0.2], [0.9, 0.2, 1]])
    order = order_by_similarity([10, 20, 30], r)
    assert abs(order.index(10) - order.index(30)) == 1


def _peak_file(path, meta, seq='ACGTACGTAC'):
    """One file in the peak_npz layout: two tracks, the sequence, and its metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    oh = one_hot(seq)
    np.savez(path, hypothetical=np.stack([oh, -oh]).astype(np.float32), sequence=oh.T.astype(np.uint8),
             celltypes=np.array(['A', 'B']), metadata=np.array(json.dumps(meta)))


def test_peak_npz_finds_every_file_of_a_peak_named_by_id_or_by_coordinates(tmp_path):
    from diffgrammar.adapters.peak_npz import PeakNpzSource
    ids = tmp_path / 'ids'
    for s in ('seed_A', 'seed_B'):                       # designed constructs: a peak id and no coordinates
        _peak_file(ids / s / 'OCR.peak_7__seed.npz', {'peak_id': 'OCR.peak_7__seed', 'scan_set': s})
    _peak_file(ids / 'seed_A' / 'OCR.peak_7__design.npz', {'peak_id': 'OCR.peak_7__design', 'scan_set': 'seed_A'})
    _peak_file(ids / 'seed_B' / 'lib_3.npz', {'peak_id': 'lib:1-20', 'scan_set': 'seed_B'}, seq='GGGGCCCCAA')
    src = PeakNpzSource(str(ids), pattern='*/*.npz', set_field='scan_set')
    assert {r.region for r in src.regions()} == {'OCR.peak_7__seed', 'OCR.peak_7__design', 'lib:1-20'}
    assert sorted(p.parent.name for p in src.paths_for('OCR.peak_7__seed')) == ['seed_A', 'seed_B']
    assert [p.name for p in src.paths_for('OCR.peak_7__design')] == ['OCR.peak_7__design.npz']
    assert [p.name for p in src.paths_for('lib:1-20')] == ['lib_3.npz']     # shaped like coordinates, found by id
    assert src.sequence('lib:1-20') == 'GGGGCCCCAA'
    assert src.paths_for('OCR.peak_8__seed') == []
    with pytest.raises(KeyError):
        src.path_for('OCR.peak_8__seed')

    coords = tmp_path / 'coords'
    peak = {'chrom': 'chr1', 'start': 100, 'end': 200}
    for s in ('B_high', 'A_high'):
        _peak_file(coords / s / 'peaks' / 'chr1_150.npz', {**peak, 'class': s})
    _peak_file(coords / 'A_high' / 'peaks' / 'chr1_151.npz', {'chrom': 'chr1', 'start': 101, 'end': 201, 'class': 'A_high'})
    src = PeakNpzSource(str(coords))
    assert sorted(p.parent.parent.name for p in src.paths_for('chr1:100-200')) == ['A_high', 'B_high']
    assert not hasattr(src, '_coord_index')             # found by file name, without reading every file's metadata
    assert [p.name for p in src.paths_for('chr1:101-201')] == ['chr1_151.npz']
    assert src.paths_for('chr2:100-200') == []


def test_contrast_records_one_per_track_with_their_own_budgets():
    from diffgrammar.contrast import contrast_records, iter_records
    L = 50
    oh = one_hot('A' * L)
    hyp = {t: np.zeros((L, 4)) for t in ('a1', 'a2', 'b1')}
    hyp['a1'][:, 0], hyp['a2'][:, 0], hyp['b1'][:, 0] = 1.0, 3.0, 5.0
    r = RegionAttributions('chr1:0-50', 'set', oh, hyp, budgets={'x': -140.0})
    c = Contrast('x', ['a1', 'a2'], ['b1'])
    recs = contrast_records(r, c, budget='auto')
    assert [q['track'] for q in recs] == ['a', 'b', 'diff'] and len({q['record'] for q in recs}) == 3
    a, b, d = recs
    assert np.allclose(a['contributions'], 2.0) and np.allclose(b['contributions'], 5.0) and np.allclose(d['contributions'], 3.0)
    assert (a['pred'], a['budget_source']) == (100.0, 'completeness') and (b['pred'], b['budget_source']) == (250.0, 'completeness')
    assert (d['pred'], d['budget_source']) == (140.0, 'stored') and 'polarity' in d and 'polarity' not in a
    assert [q['track'] for q in contrast_records(r, c, tracks=['diff', 'a'])] == ['diff', 'a']
    assert [q['budget_source'] for q in contrast_records(r, c, budget='stored')] == ['completeness'] * 2 + ['stored']
    assert contrast_records(RegionAttributions('r', 's', oh, hyp), c, budget='stored') == []     # no stored budget: no region
    assert [q['budget_source'] for q in contrast_records(r, c, budget='completeness')] == ['completeness'] * 3
    assert contrast_record(r, c)['track'] == 'diff' and contrast_record(r, c, track='b')['pred'] == 250.0
    assert len(list(iter_records([r, r], [c], tracks=['a', 'diff']))) == 4
    with pytest.raises(ValueError):
        contrast_records(r, c, tracks=['a', 'mean'])


def test_condition_records_keep_their_raw_sign():
    c = np.zeros(100)
    c[20:26] = -2.0
    rec = _record(-c)
    rec['contributions'] = c
    rec['pred'] = 12.0
    rec['track'] = 'a'
    rec['polarity'] = np.full(100, -1.0)             # would flip a diff record ...
    s, thr = call_seqlets([rec], pct=0.05, max_gap=1)
    row = s.meta.iloc[0]
    assert row['sign'] == -1 and row['mot_max'] == -2.0 and bool(row['repressive'])     # ... but a condition's sign is its own
    assert 'mot_max_a' not in s.meta and row['track'] == 'a' and thr['track'].iloc[0] == 'a'
    rec['track'] = 'diff'
    s, _ = call_seqlets([rec], pct=0.05, max_gap=1)
    assert s.meta.sign.iloc[0] == 1 and 'mot_max_a' in s.meta


def test_merge_spans_tracks_with_a_signed_mean_and_keeps_the_diff_members_values():
    import pandas as pd
    from diffgrammar.cluster import merge_overlapping_seqlets
    from diffgrammar.seqlets import from_cwms
    cwm = one_hot('ACGGAAGT') - 0.25                                     # negative entries off the sequence
    meta = pd.DataFrame({'set_name': 's', 'coord': 'r', 'contrast': 'c', 'track': ['a', 'diff', 'b', 'a'],
                         'start': [10, 10, 10, 40], 'end': [18, 18, 18, 48], 'seq': ['ACGGAAGT'] * 4,
                         'mot_max': [3.0, -2.0, 5.0, 1.0], 'sign': [1, -1, 1, 1], 'repressive': [False, True, False, False],
                         'mot_max_a': [np.nan, 4.0, np.nan, np.nan], 'fold': [0, 0, 0, 0]})
    merged, mmap = merge_overlapping_seqlets(from_cwms(meta, [cwm] * 4))
    assert len(merged) == 2 and mmap == [[0, 1, 2], [3]]
    site, alone = merged.meta.iloc[0], merged.meta.iloc[1]
    assert (site['tracks'], site['n_tracks'], site['n_original'], site['contrasts']) == ('c:a,c:b,c:diff', 3, 3, 'c')
    assert (site['mot_max'], site['sign'], site['repressive'], site['mot_max_a']) == (-2.0, -1, True, 4.0)   # the diff member's
    assert site['fold'] == 0 and site['record'] == 's||r' and site['seq'] == 'ACGGAAGT' and 'track' not in merged.meta
    assert np.allclose(merged.get_cwm(0), cwm / 0.75)                     # the signed mean keeps the negative entries, peak 1
    assert (alone['tracks'], alone['n_original'], alone['sign']) == ('c:a', 1, 0)    # a condition alone: equal in both
    assert np.isnan(alone['mot_max']) and alone['mot_max_a'] == 1.0 and np.isnan(alone['mot_max_b']) and not alone['repressive']
    assert np.allclose(merged.get_cwm(1), cwm)
    meta2 = meta.assign(contrast=['c', 'c', 'd', 'c'])                     # grouped by contrast: one site per contrast
    per, pmap = merge_overlapping_seqlets(from_cwms(meta2, [cwm] * 4), group_cols=('set_name', 'coord', 'contrast'))
    assert sorted(per.meta['record']) == ['s||c||r', 's||c||r', 's||d||r'] and sorted(map(len, pmap)) == [1, 1, 2]
    absolute, _ = merge_overlapping_seqlets(from_cwms(meta, [cwm] * 4), mode='absolute')
    assert (absolute.get_cwm(0) >= 0).all() and np.isclose(np.abs(absolute.get_contribution(0).sum(1)).max(), 1.0)
    with pytest.raises(ValueError):
        merge_overlapping_seqlets(from_cwms(meta, [cwm] * 4), mode='mean')


def test_differential_sites_keep_the_sites_with_a_diff_seqlet():
    import pandas as pd
    from diffgrammar.cluster import differential_sites
    from diffgrammar.seqlets import from_cwms
    cwms = [np.ones((4, 4), np.float32)] * 3
    sites = from_cwms(pd.DataFrame({'tracks': ['c:a,c:diff', 'c:b', 'c:a,c:b'], 'sign': [1, 0, 0]}), cwms)
    assert differential_sites(sites).meta['tracks'].tolist() == ['c:a,c:diff']
    called = from_cwms(pd.DataFrame({'track': ['a', 'diff', 'b']}), cwms)
    assert differential_sites(called).meta['track'].tolist() == ['diff']
    only_a = from_cwms(pd.DataFrame({'track': ['a', 'a']}), cwms[:2])
    assert len(differential_sites(only_a)) == 2                      # nothing called on diff: every row
    assert len(differential_sites(from_cwms(pd.DataFrame({'sign': [1, -1]}), cwms[:2]))) == 2
