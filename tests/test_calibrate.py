"""Calibrated thresholds (diffgrammar.calibrate) and the budget gates of contrast_records: synthetic data, no GPU."""
import numpy as np
import pandas as pd
import pytest

from diffgrammar import calibrate as CAL
from diffgrammar.contrast import Contrast, RegionAttributions, contrast_records, iter_records

CONTRAST = Contrast('c', a=['A'], b=['B'], label_a='A', label_b='B')


def _region(coord, a_scale, b_scale, L=40, seed=0):
    rng = np.random.default_rng(seed)
    onehot = np.eye(4)[rng.integers(0, 4, L)]
    base = rng.normal(0, 0.2, (L, 4))
    base[10:16] += 1.0                                   # one motif, active in both conditions
    return RegionAttributions(set_name='s', region=coord, onehot=onehot,
                              hypothetical={'A': base * a_scale, 'B': base * b_scale})


def _gates(settings):
    return {k: settings[k] for k in ('min_track_budget', 'min_track_budget_frac', 'min_budget')}


def test_gates_drop_dead_tracks_and_dead_regions():
    r = _region('r1', 0.01, 1.0)
    recs = contrast_records(r, CONTRAST, 'completeness')
    assert [x['track'] for x in recs] == ['a', 'b', 'diff']
    b = recs[1]['pred']
    assert recs[0]['condition_budgets'] == {'a': recs[0]['pred'], 'b': b}
    tracks = lambda **kw: [x['track'] for x in contrast_records(r, CONTRAST, 'completeness', **kw)]
    assert tracks(min_track_budget=0.5 * b) == ['b', 'diff']         # the near-zero A track is not called on
    assert tracks(min_track_budget_frac=0.1) == ['b', 'diff']
    assert tracks(min_track_budget=10 * b) == ['b', 'diff']           # the stronger track and diff are never gated
    assert tracks(min_budget=2 * b) == []                             # no condition track reaches the floor: left out


def test_resolve_auto_from_survey():
    regions = [_region(f'r{i}', 1.0, 0.02 + 0.1 * i, seed=i) for i in range(20)]
    s = CAL.survey(regions, [CONTRAST], 'completeness')
    assert len(s) == 60 and set(s['track']) == {'a', 'b', 'diff'}
    assert list(s['record']) == [r['record'] for r in iter_records(regions, [CONTRAST], 'completeness')]
    settings = CAL.resolve({'pct': 'auto', 'coverage': 0.9, 'min_track_budget': 'auto', 'floor_percentile': 10}, s)
    assert settings['pct_requested'] == 'auto' and settings['pct_calibrated_on'] == 'diff'
    diff = s[s['track'] == 'diff']
    assert settings['pct'] == pytest.approx(np.quantile(diff['max_share'], 0.1))
    assert (diff['max_share'] > settings['pct']).mean() >= 0.9 - 1 / len(diff)
    strongest = s[s['track'].isin(['a', 'b'])].groupby('coord')['budget'].max()
    assert settings['min_track_budget'] == pytest.approx(np.percentile(strongest, 10))
    lo, hi = settings['pct_interval']                                 # 20 records cannot bound a 10th percentile
    assert lo is None and settings['pct'] <= hi and CAL.records_to_bound(0.1) == 36   # from below (that takes 36)
    assert settings['n_pct_records'] == 20 and settings['pct_tail'] == pytest.approx(2)
    lo, hi = settings['min_track_budget_interval']
    assert lo is None and settings['min_track_budget'] <= hi and settings['n_floor_regions'] == 20
    summ = CAL.summary(s, settings)
    assert (summ.loc[summ['track'] == 'diff', 'called'] == 20).all()
    assert (summ.loc[summ['track'] == 'b', 'called'] < 20).all()      # the weakest B tracks fall under the floor
    records = list(iter_records(regions, [CONTRAST], 'completeness', **_gates(settings)))
    assert summ['called'].sum() == len(records)                       # the summary is what the calling pass does
    fixed = CAL.resolve({'pct': 0.03, 'min_track_budget': 0.0}, s)
    assert fixed['pct'] == 0.03 and fixed['pct_calibrated_on'] is None and fixed['min_track_budget'] == 0.0
    assert 'pct_interval' not in fixed and 'min_track_budget_interval' not in fixed
    assert fixed['n_regions_admitted'] == 20
    median = float(strongest.median())
    admitted = CAL.resolve({'pct': 'auto', 'min_track_budget': 'auto', 'min_budget': median}, s)
    kept = strongest[strongest >= median]
    assert admitted['n_regions_admitted'] == len(kept) == 10          # calibrated on the admitted regions only
    assert admitted['min_track_budget'] == pytest.approx(np.percentile(kept, 5))
    assert admitted['pct'] == pytest.approx(np.quantile(diff.loc[diff['coord'].isin(kept.index), 'max_share'], 0.05))
    for pct in ('auto', 0.05):                                        # min_budget above every region: say so
        with pytest.raises(ValueError, match='min_budget 1e.06 leaves out all 20 regions'):
            CAL.resolve({'pct': pct, 'min_track_budget': 'auto', 'min_budget': 1e6}, s)
    for bad in ({'pct': 'automatic'}, {'pct': 'auto', 'coverage': 0}, {'pct': 'auto', 'floor_percentile': 101},
                {'pct': 'auto', 'min_track_budget': 'Auto'}):
        with pytest.raises(ValueError):
            CAL.check({'min_track_budget': 0.0, **bad})                # before any attribution is read
        with pytest.raises(ValueError):
            CAL.resolve({'min_track_budget': 0.0, **bad}, s)


def test_quantile_interval_is_distribution_free():
    rng = np.random.default_rng(0)
    for q, n in ((0.05, 200), (0.05, 2000), (0.5, 50), (0.05, 20), (0.05, 71), (0.05, 72), (0.99, 100)):
        hits = 0
        for _ in range(400):
            x = rng.exponential(size=n)
            lo, hi = CAL.quantile_interval(x, q)
            assert lo <= np.quantile(x, q) <= hi
            hits += lo <= -np.log(1 - q) <= hi                           # the population quantile of Exp(1)
        assert hits / 400 >= 0.93, (q, n)
    assert CAL.records_to_bound(0.05) == 72                             # below that the lower end is open
    assert CAL.quantile_interval(rng.exponential(size=71), 0.05)[0] == -np.inf
    assert np.isfinite(CAL.quantile_interval(rng.exponential(size=72), 0.05)[0])
    assert CAL.quantile_interval(rng.exponential(size=100), 0.99)[1] == np.inf
    assert CAL.quantile_interval([0.2053], 0.05) == (-np.inf, np.inf)    # one value bounds neither end at 95%
    assert np.isnan(CAL.quantile_interval([], 0.05)).all()


def test_auto_pct_keeps_the_coverage():
    regions = [_region(f'r{i}', 0.3, 1.0, seed=i) for i in range(200)]
    s = CAL.survey(regions, [CONTRAST], 'completeness')
    share = s.loc[s['track'] == 'diff', 'max_share']
    for cov in (0.5, 0.9, 0.95):
        p = CAL.resolve({'pct': 'auto', 'coverage': cov, 'min_track_budget': 0.0}, s)['pct']
        assert cov - 1 / len(share) <= (share > p).mean() <= cov + 1 / len(share)


@pytest.mark.parametrize('tracks', [['diff'], ['a', 'diff'], ['b', 'diff']])
def test_partial_tracks_calibrate_and_count_like_the_calling_pass(tracks):
    regions = [_region(f'r{i}', 0.02 + 0.1 * (i % 7), 1.0, seed=i) for i in range(30)]
    full = CAL.survey(regions, [CONTRAST], 'completeness')
    part = CAL.survey(regions, [CONTRAST], 'completeness', tracks)
    assert set(part['track']) == set(tracks)
    median = float(CAL.strongest(full).median())
    for cfg in ({'pct': 'auto', 'min_track_budget': 'auto'},
                {'pct': 'auto', 'min_track_budget': 'auto', 'min_budget': median},
                {'pct': 'auto', 'min_track_budget': 0.0, 'min_track_budget_frac': 0.5}):
        got, want = CAL.resolve(cfg, part), CAL.resolve(cfg, full)
        for k in ('pct', 'min_track_budget', 'n_regions', 'n_regions_admitted', 'n_pct_records'):
            assert got[k] == pytest.approx(want[k]), k
        assert got['pct_interval'] == want['pct_interval']
        records = list(iter_records(regions, [CONTRAST], 'completeness', tracks, **_gates(got)))
        called = CAL.summary(part, got).groupby('track')['called'].sum()
        assert called.to_dict() == pd.Series([r['track'] for r in records]).value_counts().reindex(called.index,
                                                                                                    fill_value=0).to_dict()


def test_stored_budgets_survey():
    regions = [_region(f'r{i}', 0.2, 1.0, seed=i) for i in range(4)]
    for k, r in enumerate(regions[:3]):
        r.budgets['c'] = -10.0 * (k + 1)
    s = CAL.survey(regions, [CONTRAST], 'stored')
    assert set(s['coord']) == {'r0', 'r1', 'r2'}                      # r3 has no stored budget for the contrast
    d = s[s['track'] == 'diff'].set_index('coord')
    assert (d['budget_source'] == 'stored').all() and d.at['r1', 'budget'] == 20.0 and d.at['r1', 'signed_budget'] == -20.0
    assert d.at['r1', 'max_share'] == pytest.approx(d.at['r1', 'max_abs'] / 20.0)
    assert (s.loc[s['track'] != 'diff', 'budget_source'] == 'completeness').all()


def test_settings_round_trip_apply_and_request(tmp_path):
    cfg = {'run': {'out_dir': str(tmp_path)}, 'seqlets': {'pct': 'auto', 'min_track_budget': 'auto', 'max_gap': 3}}
    assert CAL.needs_settings(cfg)
    assert CAL.apply_settings(cfg) is False                           # nothing resolved yet
    assert cfg['seqlets']['pct'] == 'auto'
    CAL.write_settings(tmp_path, {'pct': 0.021, 'min_track_budget': 12.5})
    assert CAL.apply_settings(cfg) is True and not CAL.needs_settings(cfg)
    assert cfg['seqlets']['pct'] == 0.021 and cfg['seqlets']['min_track_budget'] == 12.5
    assert CAL.requested(cfg['seqlets']) == {'pct': 'auto', 'min_track_budget': 'auto', 'max_gap': 3}
    CAL.write_settings(tmp_path, {'pct': 0.05, 'min_track_budget': 1.0})
    assert CAL.apply_settings(cfg) is True and cfg['seqlets']['pct'] == 0.05      # a new run's numbers replace the old
    cfg['seqlets']['pct'] = 0.07                                                  # an edit in place is the new request
    assert CAL.requested(cfg['seqlets']) == {'pct': 0.07, 'min_track_budget': 'auto', 'max_gap': 3}
    assert CAL.apply_settings(cfg) is True and cfg['seqlets']['pct'] == 0.07 and cfg['seqlets']['min_track_budget'] == 1.0
    assert not CAL.needs_settings(cfg)
    cfg['seqlets']['pct'] = 'auto'
    assert CAL.apply_settings(cfg) is True and cfg['seqlets']['pct'] == 0.05
    numeric = {'run': {'out_dir': str(tmp_path / 'nowhere')}, 'seqlets': {'pct': 0.05, 'min_track_budget': 'auto'}}
    assert not CAL.needs_settings(numeric)                            # an older run: only the step reads the floor
    assert CAL.apply_settings(numeric) is False and numeric['seqlets']['pct'] == 0.05


@pytest.mark.parametrize('tracks, floor_text, called_text', [
    (['a', 'b', 'diff'], "except a region's stronger condition track and its diff track", "A region's stronger condition track and its diff track are called"),
    (['diff'], 'min_track_budget .* \\(not applied: no condition track asked for\\)', "A region's diff track is called"),
    (['a', 'b'], "except a region's stronger condition track\\)", "A region's stronger condition track is called"),
    (['a', 'diff'], "except a region's 'a' track where it is the stronger condition and its diff track", "where it is the stronger condition and its diff track are called"),
])
def test_threshold_log_follows_the_tracks_asked_for(monkeypatch, tracks, floor_text, called_text):
    import re
    from diffgrammar import cli
    lines = []
    monkeypatch.setattr(cli, 'log', lines.append)
    regions = [_region(f'r{i}', 0.02 + 0.1 * (i % 7), 1.0, seed=i) for i in range(30)]
    s = CAL.survey(regions, [CONTRAST], 'completeness', tracks)
    cli._log_thresholds(CAL.resolve({'pct': 'auto', 'min_track_budget': 'auto'}, s), s, {})
    text = '\n'.join(lines)
    assert re.search(floor_text, text) and called_text in text, text
    assert 'too few records to bound pct' in text                       # 30 regions cannot bound a 5th percentile
    assert ('min_track_budget at 95%' in text) == ('a' in tracks or 'b' in tracks) or 'pct, min_track_budget' in text
