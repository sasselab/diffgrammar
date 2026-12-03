"""The whole pipeline on a toy model, from a minimal config to the cooperativity figures: CPU, no network."""
import json

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('tangermeme')

from diffgrammar import cli
from diffgrammar import config as C

EBOX, AP1 = 'CACGTG', 'TGACTCA'


def make_model():
    """Track 'hep' reads E-boxes, track 'k' reads AP-1 sites: a soft count of each motif, (N, 2)."""
    from diffgrammar.marginalize import TorchEnsemble
    from diffgrammar.sequence import one_hot

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(4, 2, 7, bias=False)
            w = torch.zeros(2, 4, 7)
            w[0, :, :6] = torch.tensor(one_hot(EBOX).T)
            w[1] = torch.tensor(one_hot(AP1).T)
            self.conv.weight.data = w

        def forward(self, x):
            s = self.conv(x)
            s = s - torch.tensor([5.0, 6.0]).view(1, 2, 1)
            return torch.nn.functional.softplus(3 * s).sum(-1) / 3

    return TorchEnsemble([Toy().eval()], ['toy'], all_tracks=['hep', 'k'], device='cpu')


@pytest.fixture(scope='module')
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp('pipeline')
    rng = np.random.default_rng(0)
    chroms, rows = {}, []
    for c in ('chr1', 'chr2'):
        seq = list(rng.choice(list('ACGT'), 12000))
        for k in range(40):
            centre = 200 + 280 * k
            word = (EBOX if k % 2 else AP1)
            for off in (-12, 9):
                seq[centre + off:centre + off + len(word)] = list(word)
            rows.append({'chrom': c, 'start': centre - 50, 'end': centre + 50})
        chroms[c] = ''.join(seq)
    (root / 'genome.fa').write_text(''.join(f'>{c}\n{s}\n' for c, s in chroms.items()))
    pd.DataFrame(rows).to_csv(root / 'regions.csv', index=False)

    jdir = root / 'jaspar'
    jdir.mkdir()
    meme = ['MEME version 4', '', 'ALPHABET= ACGT', '']
    ann = {}
    for mid, name, word, fam in (('MA0001.1', 'USF1', EBOX, 'bHLH-ZIP'), ('MA0002.1', 'FOS', AP1, 'Fos-related'),
                                 ('MA0003.1', 'GATA1', 'AGATAA', 'C4-GATA')):
        pwm = np.full((len(word), 4), 0.02)
        pwm[np.arange(len(word)), ['ACGT'.index(b) for b in word]] = 0.94
        meme += [f'MOTIF {mid} {name}', f'letter-probability matrix: alength= 4 w= {len(word)}']
        meme += [' '.join(f'{v:.3f}' for v in r) for r in pwm] + ['']
        ann[mid] = {'name': name, 'family': [fam], 'class': ['x']}
    (jdir / 'toy_meme.txt').write_text('\n'.join(meme))
    (jdir / 'toy_annotations.json').write_text(json.dumps(ann))

    (root / 'config.toml').write_text(f'''
[run]
out_dir = "results"
device = "cpu"

[attribute]
regions = "regions.csv"
genome = "genome.fa"
seq_len = 80
a = ["k"]
b = ["hep"]
label_a = "K"
label_b = "Hep"
transform = "identity"
holdout_chroms = ["chr1", "chr2"]
n_steps = 32
check_regions = 4
lfc = 0.5

[seqlets]
pct = 0.03
budget = "completeness"

[cluster]
merge = false            # `merged` below reruns with the merge on

[jaspar]
meme = "jaspar/toy_meme.txt"

[report]
min_cluster_size = 3

[marginalize]
pairs = [["EBOX", "AP1"], ["EBOX", "EBOX"]]
motifs = {{ EBOX = "{EBOX}", AP1 = "{AP1}" }}
scans = ["line", "heatmap"]
backgrounds = {{ n_genome = 6 }}
''')
    cfg = C.load(root / 'config.toml')
    cli.pipeline(cfg, predictor=make_model())
    return cfg, root / 'results'


@pytest.fixture(scope='module')
def merged(run):
    """The same attributions called on all three tracks and clustered with the merge on, in a second run directory."""
    cfg, out = run
    text = (out.parent / 'config.toml').read_text()
    conf = out.parent / 'config_merged.toml'
    conf.write_text(text.replace('out_dir = "results"', 'out_dir = "results_merged"').replace('merge = false', 'merge = true')
                    + '\n[attributions]\nadapter = "peak_npz"\nroot = "results/attributions"\npattern = "*/peaks/*.npz"\n'
                      'set_field = "class"\n')                 # the attributions of `run`, not recomputed
    cfg_m = C.load(conf)
    assert cfg_m['attributions']['root'] == cfg['attributions']['root']
    cli.step_seqlets(cfg_m)
    cli.step_cluster(cfg_m)
    cli.step_families(cfg_m)
    cli.step_report(cfg_m)
    return cfg_m, out.parent / 'results_merged'


def test_minimal_config_gets_its_sections_from_attribute(run):
    cfg, out = run
    assert cfg['attributions']['root'] == str(out / 'attributions')
    assert cfg['contrasts'] == {'conditions': {'a': ['K'], 'b': ['Hep'], 'label_a': 'K', 'label_b': 'Hep'}}


def test_every_step_wrote_its_outputs(run):
    _, out = run
    for f in ('attributions/candidates.csv', 'attributions/config.json', 'thresholds.csv', 'cluster_summary.csv',
              'jaspar_matches.json', 'families/cluster_families.csv', 'report/motif_table_subfamily.csv',
              'report/cluster_logos.png', 'marginalize/cooperativity_line.csv', 'marginalize/cooperativity_heatmap.csv',
              'marginalize/summary.csv', 'marginalize/lines_cooperativity.png', 'marginalize/lines_predictions.png',
              'marginalize/heatmap_K.png', 'marginalize/heatmap_Hep.png', 'marginalize/heatmap_Hep_minus_K.png',
              'marginalize/store/design.json'):
        assert (out / f).exists(), f
    steps = [e['step'] for e in json.loads((out / 'run.json').read_text())]
    assert steps == ['attribute', 'seqlets', 'cluster', 'families', 'report', 'marginalize']


def test_the_planted_motifs_come_back_as_their_families(run):
    _, out = run
    cand = pd.read_csv(out / 'attributions' / 'candidates.csv')
    assert set(cand.loc[cand['selected'], 'class']) == {'K_high', 'Hep_high'}
    fam = pd.read_csv(out / 'families' / 'cluster_families.csv')
    big = fam.sort_values('n_seqlets', ascending=False).head(2)
    assert set(big['group']) == {'bHLH-ZIP', 'Fos-related'}


def test_cooperativity_follows_the_model(run):
    _, out = run
    t = pd.read_csv(out / 'marginalize' / 'cooperativity_line.csv')
    assert set(t['condition']) == {'K', 'Hep', 'Hep − K'}
    ea = t[(t['anchor'] == 'EBOX') & (t['partner'] == 'AP1')].set_index('condition')
    # each track sums a 7 bp filter along the input: two sites 7 bp or more apart share no window and add exactly,
    # closer ones can (a window across both), so the model's own cooperativity is confined to short spacings
    far = ea['spacing'] >= 7
    assert np.allclose(ea.loc[far, 'cooperativity'], 0, atol=1e-4)
    assert ea.loc[~far, 'cooperativity'].abs().max() > 1e-3
    assert (ea.loc['Hep', 'anchor_alone'].to_numpy() > ea.loc['K', 'anchor_alone'].to_numpy()).all()


def test_three_tracks_give_one_record_per_track_and_the_merge_joins_them(run, merged):
    from diffgrammar.analysis import Analysis
    from diffgrammar.cluster import cluster_run
    from diffgrammar.seqlets import SeqletCollection
    cfg_m, out_m = merged
    thr = pd.read_csv(out_m / 'thresholds.csv')
    per_region = thr.groupby(['set_name', 'coord'])['track'].agg(set)
    assert per_region.map(lambda s: 'diff' in s and len(s) >= 2).all()        # diff and the stronger condition track always
    settings = json.loads((out_m / 'seqlet_settings.json').read_text())
    floor = settings['min_track_budget']
    assert settings['pct'] == 0.03 == settings['pct_requested'] and settings['min_track_budget_requested'] == 'auto' and floor > 0
    cond = pd.read_csv(out_m / 'budgets.csv').query('track != "diff"')
    strongest = cond.groupby(['set_name', 'coord'])['budget'].transform('max')
    called = cond['record'].isin(thr['record'])
    assert (called == ((cond['budget'] == strongest) | (cond['budget'] >= floor))).all()    # the weaker track only where it
    assert not called.all()                                                                 # reaches the floor (toy: never)
    assert thr['record'].is_unique and (thr['budget_source'] == 'completeness').all()
    an_m = Analysis(cfg_m['_path'])
    assert an_m.pct == 0.03 and an_m.cfg['seqlets']['min_track_budget'] == floor             # "auto" read back as the number
    raw = SeqletCollection.load(out_m / 'seqlets')
    assert set(raw.meta['track']) == {'a', 'b', 'diff'} and (raw.meta.groupby('track').size() > 0).all()
    diff, cond = raw.meta[raw.meta['track'] == 'diff'], raw.meta[raw.meta['track'] != 'diff']
    assert cond['mot_max_a'].isna().all() and diff['mot_max_a'].notna().all()           # a decomposition of the differential
    assert (cond['sign'] == np.sign(cond['mot_max'])).all() and (cond['repressive'] == (cond['mot_sum'] < 0)).all()
    base = SeqletCollection.load(run[1] / 'seqlets').meta                                # the same calls as the merge-off run
    base = base[base['track'] == 'diff']
    k = ['set_name', 'coord', 'start', 'end']
    j = base[k + ['mot_max', 'sign']].merge(diff[k + ['mot_max', 'sign']], on=k)
    assert len(j) == len(base) == len(diff) and np.allclose(j['mot_max_x'], j['mot_max_y']) and (j['sign_x'] == j['sign_y']).all()

    mg = SeqletCollection.load(out_m / 'merged_seqlets')                                # the sites, one row each
    mmap = np.load(out_m / 'merge_map.npy', allow_pickle=True)
    assert len(mg) < len(raw) and sum(len(m) for m in mmap) == len(raw) and 'track' not in mg.meta
    shared = mg.meta[mg.meta['n_original'] > 1]
    assert len(shared) and (shared['n_tracks'] > 1).all() and shared['tracks'].str.contains(',').all()
    assert mg.meta['tracks'].str.contains('conditions:').all()                          # the identity is contrast:track
    assert (mg.meta['record'].str.count(r'\|\|') == 2).all() and (mg.meta['contrast'] == 'conditions').all()
    with_diff = mg.meta['tracks'].str.contains(':diff')
    for i in np.flatnonzero(with_diff):                                                 # the diff member's values
        members = raw.meta.iloc[mmap[i]]
        d = members[members['track'] == 'diff']
        best = d.iloc[d['mot_max'].abs().argmax()]
        assert mg.meta['mot_max'].iat[i] == best['mot_max'] and mg.meta['sign'].iat[i] == best['sign'] != 0
        assert {'repressive', 'mot_max_a', 'pred', 'cut', 'cluster'} <= set(mg.meta.columns)
    for i in np.flatnonzero(~with_diff):                                                # a condition alone: equal in both
        members = raw.meta.iloc[mmap[i]]
        assert mg.meta['sign'].iat[i] == 0 and np.isnan(mg.meta['mot_max'].iat[i])
        for t, col in (('a', 'mot_max_a'), ('b', 'mot_max_b')):
            own = members.loc[members['track'] == t, 'mot_max']
            assert (np.isnan(mg.meta[col].iat[i]) if own.empty else mg.meta[col].iat[i] == own.iloc[own.abs().argmax()])
    for i in np.flatnonzero(mg.meta['n_original'] > 1):                                 # peak 1, as a single seqlet
        c = mg.get_contribution(i).sum(1)
        assert np.isclose(c[np.argmax(np.abs(c))], 1.0, atol=1e-5)
    for i in np.flatnonzero(mg.meta['n_original'] == 1):                                # untouched
        assert np.array_equal(mg.get_cwm(i), raw.get_cwm(mmap[i][0]))
    labels = raw.meta['cluster'].to_numpy()
    assert all(len(set(labels[m])) == 1 for m in mmap)                                  # one label per site
    assert (mg.meta['cluster'].to_numpy() == [labels[m[0]] for m in mmap]).all()
    summary = pd.read_csv(out_m / 'cluster_summary.csv')                                # counts differential sites
    assert summary['n_seqlets'].sum() == int(with_diff.sum()) and summary['n_equal'].sum() == int((~with_diff).sum())
    an = Analysis(cfg_m['_path'])                                                        # the downstream reads them alone
    assert len(an.sites) == len(mg) and len(an.seqlets) == int(with_diff.sum()) and (an.seqlets.meta['sign'] != 0).all()
    assert (an.seqlets.meta['tracks'].str.contains(':diff')).all() and len(an.thresholds) == thr['coord'].nunique()
    assert (an.thresholds['track'] == 'diff').all() and 'equal in both' not in an.seqlet_counts().columns
    wide = an.seqlets.meta.merge(diff[k], on=['set_name', 'coord'], suffixes=('', '_diff'))        # a site spans its tracks
    wide = wide[(wide['start'] <= wide['start_diff']) & (wide['end_diff'] <= wide['end'])]
    assert len(wide) >= len(diff) and ((wide['end'] - wide['start']) >= (wide['end_diff'] - wide['start_diff'])).all()

    off = cluster_run(raw, merge=False, min_cluster_size=cfg_m['cluster']['min_cluster_size'], device='cpu', log=lambda m: None)
    assert not off.merged_clustering and len(off.labels) == len(raw)                    # merge off: per-track clustering ...
    assert off.merged is not None and len(off.merged) == len(mg)                        # ... and still one row per site
    one = cluster_run(raw.take(np.flatnonzero(raw.meta['track'] == 'diff')), merge=True, min_cluster_size=3, device='cpu',
                      log=lambda m: None)
    assert one.merged is None and not one.merged_clustering                             # one track: nothing to merge
    steps = json.loads((out_m / 'run.json').read_text())
    s, c = [e for e in steps if e['step'] == 'seqlets'][-1], [e for e in steps if e['step'] == 'cluster'][-1]
    assert s['tracks'] == ['a', 'b', 'diff'] and set(s['seqlets_per_track']) == {'a', 'b', 'diff'}
    assert c['merge'] is True and c['merge_mode'] == 'signed' and c['n_sites'] == len(mg)
    assert (out_m / 'report' / 'motif_table_subfamily.csv').exists()


def test_rerun_computes_nothing_new(run):
    cfg, out = run
    from diffgrammar.marginalize import cooperativity
    info = cooperativity.run(cfg, plan_only=True, log=lambda *a: None)
    assert info['n_todo'] == 0


def test_analysis_calibrates_auto_thresholds_on_every_run(merged, tmp_path):
    """pct = "auto" end to end through Analysis: unresolved before the step, calibrated by it, and calibrated
    again (not frozen at the numbers read back from the first run) when the step runs again."""
    from diffgrammar.analysis import Analysis
    cfg_m, _ = merged
    out = tmp_path / 'auto_run'
    an = Analysis(cfg_m['_path'], seqlets={'pct': 'auto', 'coverage': 0.8}, run={'out_dir': str(out)})
    with pytest.raises(RuntimeError):
        an.pct                                                                           # nothing resolved yet
    an.run_seqlets()
    first = json.loads((out / 'seqlet_settings.json').read_text())
    shares = pd.read_csv(out / 'budgets.csv').query('track == "diff"')['max_share'].dropna()
    assert first['pct_requested'] == 'auto' and first['pct_calibrated_on'] == 'diff' and an.pct == first['pct']
    assert first['pct'] == pytest.approx(np.quantile(shares, 0.2))
    again = Analysis(cfg_m['_path'], seqlets={'pct': 'auto', 'coverage': 0.5}, run={'out_dir': str(out)})
    assert again.pct == first['pct']                                                     # the run on disk, until rerun
    again.run_seqlets()
    second = json.loads((out / 'seqlet_settings.json').read_text())
    assert second['pct_requested'] == 'auto' and second['coverage'] == 0.5
    assert second['pct'] == pytest.approx(np.quantile(shares, 0.5)) and again.pct == second['pct']
    entry = json.loads((out / 'run.json').read_text())[-1]
    assert entry['step'] == 'seqlets' and entry['pct_requested'] == 'auto' and entry['pct'] == second['pct']
    assert entry['pct_interval'][0] <= entry['pct'] <= entry['pct_interval'][1]
    again.cfg['seqlets']['pct'] = 0.07                                                   # an edit in place is honoured
    again.run_seqlets()
    edited = json.loads((out / 'seqlet_settings.json').read_text())
    assert edited['pct'] == 0.07 == edited['pct_requested'] and edited['min_track_budget_requested'] == 'auto'
    seqlets_before = (out / 'seqlets' / 'meta.parquet').read_bytes()
    broken = Analysis(cfg_m['_path'], seqlets={'pct': 'auto'}, run={'out_dir': str(out)}, attributions={'sets': ['none']})
    with pytest.raises(SystemExit, match='no region of the sets none was read'):
        broken.run_seqlets()                                                             # fails before writing anything:
    assert (out / 'seqlet_settings.json').exists() and (out / 'budgets.csv').exists()  # the run on disk stays whole
    assert (out / 'seqlets' / 'meta.parquet').read_bytes() == seqlets_before
    (out / 'seqlet_settings.json').unlink()                                              # as an interrupted run leaves it
    with pytest.raises(SystemExit, match='seqlets .* --force, then cluster, families and report'):
        cli.step_report(Analysis(cfg_m['_path'], seqlets={'pct': 'auto'}, run={'out_dir': str(out)}).cfg)


def test_seqlets_step_says_why_nothing_was_called(merged, tmp_path):
    """A run that cannot call anything stops before writing, says why, and leaves the run on disk as it was."""
    from diffgrammar.analysis import Analysis
    cfg_m, _ = merged
    out = tmp_path / 'why'
    Analysis(cfg_m['_path'], run={'out_dir': str(out)}).run_seqlets()
    files = ('seqlet_settings.json', 'budgets.csv', 'thresholds.csv', 'seqlets/meta.parquet')
    before = {f: (out / f).read_bytes() for f in files}
    typo = {'conditions': {'a': ['K'], 'b': ['hepx'], 'label_a': 'K', 'label_b': 'Hep'}}
    with pytest.raises(SystemExit, match=r"contrast conditions: tracks \['hepx'\] are not in the attributions"):
        Analysis(cfg_m['_path'], run={'out_dir': str(out)}, contrasts=typo).run_seqlets()
    with pytest.raises(SystemExit, match='budget = "stored", but the attributions carry no stored budget'):
        Analysis(cfg_m['_path'], run={'out_dir': str(out)}, seqlets={'budget': 'stored'}).run_seqlets()
    with pytest.raises(ValueError, match='min_budget 1e.09 leaves out all 80 regions'):
        Analysis(cfg_m['_path'], run={'out_dir': str(out)}, seqlets={'min_budget': 1e9}).run_seqlets()
    with pytest.raises(ValueError, match='coverage'):
        Analysis(cfg_m['_path'], run={'out_dir': str(out)}, seqlets={'pct': 'auto', 'coverage': 0}).run_seqlets()
    assert {f: (out / f).read_bytes() for f in files} == before
