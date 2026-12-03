"""
Command line: one subcommand per step, each reading the run config.

    diffgrammar attribute    CONFIG [--max-regions N] [--select-only]  differential regions -> attributions (model env)
    diffgrammar seqlets      CONFIG [--max-regions N] [--force]        attributions -> seqlets + thresholds
    diffgrammar cluster      CONFIG                                     seqlets -> clusters + consensus CWMs
    diffgrammar families     CONFIG                                     consensus -> JASPAR matches, subfamilies
    diffgrammar report       CONFIG                                     tables and figures
    diffgrammar marginalize  plan|run CONFIG                            motif pairs -> cooperativity (model env)
    diffgrammar pipeline     CONFIG [--max-regions N] [--force]        all of them in order
    diffgrammar view         [CONFIG] [--port N]                        a finished run in the browser (default ./config.toml)
    diffgrammar export       CONFIG [--out DIR] [--n-regions 20] [--n-motifs 5]   a small folder that opens with view anywhere

`pipeline` attributes when the config has [attribute] and the attributions are not finished yet, and
marginalizes when it has [marginalize]. A run is one directory (run.out_dir); every step appends what it
did to run.json there.

With [attribute] tracks (single-track runs), every command runs once per track, each in <out_dir>/<track> with
its own config.toml there; `--track NAME` picks one. `view` and `export` open one track's run.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibrate as CAL
from . import config as C


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# -- steps --------------------------------------------------------------------------------------
def step_seqlets(cfg, max_regions=None, force=False):
    from .adapters import make_source
    from .contrast import Contrast, check_tracks, iter_records
    from .seqlets import call_seqlets

    out = C.out_dir(cfg)
    if (out / 'seqlets').exists() and not force:
        sys.exit(f'{out / "seqlets"} exists; pass --force to replace it (runs are never mixed)')
    acfg = dict(cfg['attributions'])
    if max_regions:
        acfg['max_regions'] = max_regions
    src = make_source(acfg)
    contrasts = [Contrast.from_config(n, c, src.tracks) for n, c in cfg['contrasts'].items()]
    for c in contrasts:
        log(f'contrast {c.name}: ' + (f'{c.label_b} alone ({len(c.b)} tracks), no comparison' if c.single else
                                      f'{c.label_b} ({len(c.b)} tracks) - {c.label_a} ({len(c.a)} tracks)'))
    s = CAL.requested(cfg['seqlets'])            # "auto" is calibrated again on every run of the step
    CAL.check(s)
    tracks = check_tracks(s['tracks'])
    if all(c.single for c in contrasts):
        tracks = ['b']
        log('tracks: b (one condition: its own attribution)')
    else:
        log(f'tracks: {", ".join(tracks)} (a, b: each condition; diff: their difference)')
    surv = CAL.survey(src.regions(), contrasts, budget=s['budget'], tracks=tracks)
    if surv.empty:
        sys.exit(_no_records(cfg, src, contrasts, s['budget'], max_regions))
    settings = CAL.resolve(s, surv)
    _log_thresholds(settings, surv, cfg, max_regions)
    seqlets, thr = call_seqlets(
        iter_records(src.regions(), contrasts, budget=s['budget'], tracks=tracks,
                     min_track_budget_frac=settings['min_track_budget_frac'],
                     min_track_budget=settings['min_track_budget'], min_budget=settings['min_budget']),
        pct=settings['pct'], polarity=s['polarity'],
        max_gap=s['max_gap'], min_size=s['min_size'], max_len=s['max_len'],
        max_seqlets_per_record=s['max_per_record'], split_frac=s['split_frac'], log_every=500, log=log)
    if thr.empty:
        sys.exit(f'no record passed the gates (min_budget, min_track_budget, tracks {tracks}): nothing was written, '
                 f'the run in {out} is as it was')
    for f in (CAL.SETTINGS, CAL.BUDGETS):        # until here the run on disk is whole; from here its thresholds would
        (out / f).unlink(missing_ok=True)        # sit beside other seqlets, so they go until the new ones are written
    seqlets.save(out / 'seqlets')
    thr.to_csv(out / 'thresholds.csv', index=False)
    (out / 'contrasts.json').write_text(json.dumps([c.__dict__ for c in contrasts], indent=1))
    surv.to_csv(out / CAL.BUDGETS, index=False)
    CAL.write_settings(out, settings)
    by = seqlets.meta.groupby(['set_name', 'contrast', 'track']).size() if len(seqlets) else pd.Series(dtype=int)
    log(f'{len(seqlets)} seqlets from {len(thr)} records ({thr["coord"].nunique()} regions)\n{by.to_string()}')
    per_track = thr.groupby(['contrast', 'track']).agg(records=('record', 'size'), median_budget=('budget', 'median'),
                                                       median_cut=('cut', 'median'), seqlets=('n_seqlets', 'sum'))
    log(f'per track (the cut is pct of each record\'s own budget; a condition\'s budget is its whole predicted signal, '
        f'the contrast\'s a difference):\n{per_track.to_string()}')
    log(f'budget source: {thr.groupby("track")["budget_source"].value_counts().to_dict()}')
    C.provenance(cfg, 'seqlets', {'n_seqlets': len(seqlets), 'n_records': len(thr), 'max_regions': max_regions,
                                  'tracks': tracks, 'seqlets_per_track': thr.groupby('track')['n_seqlets'].sum().to_dict(),
                                  **{k: settings.get(k) for k in (
                                      'pct', 'pct_requested', 'coverage', 'pct_calibrated_on', 'pct_interval',
                                      'min_track_budget', 'min_track_budget_requested', 'floor_percentile',
                                      'min_track_budget_interval', 'min_track_budget_frac', 'min_budget', 'n_regions',
                                      'n_regions_admitted')}})


def _no_records(cfg, src, contrasts, budget, max_regions) -> str:
    """Why the survey came out empty: no region read, or regions read that gave no record (contrast_records)."""
    first = next(iter(src.regions()), None)
    if first is None:
        sets = cfg['attributions'].get('sets')
        return (f'no region{" of the sets " + ", ".join(sets) if sets else ""} was read'
                + (f' among the first {max_regions} files (--max-regions counts files before the set filter)'
                   if max_regions else '') + ': nothing to calibrate or call seqlets on')
    why = []
    for c in contrasts:
        missing = [t for t in c.a + c.b if t not in first.hypothetical]
        if missing:
            why.append(f'contrast {c.name}: tracks {missing} are not in the attributions (they have {sorted(first.hypothetical)})')
        elif budget == 'stored' and c.name not in first.budgets:
            why.append(f'contrast {c.name}: [seqlets] budget = "stored", but the attributions carry no stored budget for it '
                       f'(files written by diffgrammar attribute carry none; "auto" falls back to completeness)')
    return 'regions were read but none gave a record: ' + ('; '.join(why) or 'no region carries every track of a contrast')


def _called(asked: set) -> str:
    """The records called whatever their budget, among the tracks asked for."""
    cond = sorted(asked & {'a', 'b'})
    parts = (["a region's stronger condition track"] if len(cond) == 2 else
             [f"a region's '{cond[0]}' track where it is the stronger condition"] if cond else [])
    if 'diff' in asked:
        parts.append('its diff track' if parts else "a region's diff track")
    return ' and '.join(parts)


def _interval(iv, n, q) -> str:
    """A 95% interval for the log, saying which end the records could not bound."""
    lo, hi = iv
    if lo is None and hi is None:
        return 'no 95% interval'
    if lo is None:
        return f'95% interval: at most {hi:.4g} ({n} records cannot bound it from below; that takes {CAL.records_to_bound(q):.0f})'
    if hi is None:
        return f'95% interval: at least {lo:.4g} ({n} records cannot bound it from above)'
    return f'95% interval {lo:.4g} to {hi:.4g}'


def _log_thresholds(settings: dict, surv, cfg, max_regions=None) -> None:
    """The resolved cut and gates, where each came from, and what they do to the surveyed records."""
    p = settings
    auto = CAL.is_auto
    asked = set(surv['track'])
    contrasts = cfg.get('contrasts', {})
    single = bool(contrasts) and all('a' not in c and 'a_prefixes' not in c for c in contrasts.values())
    gated = bool(asked & {'a', 'b'}) and not single                # a single-track run has no weaker condition to gate
    on = ('the track' if single else 'the differential' if p['pct_calibrated_on'] == 'diff' else
          'the condition tracks (no diff track was asked for)')
    pct = f"pct {p['pct']:.4g}" + (
        f" (auto: the share of each record's budget at which {p['coverage']:.0%} of the regions still have a position "
        f"above the cut on {on}; {_interval(p['pct_interval'], p['n_pct_records'], 1 - p['coverage'])})"
        if auto(p['pct_requested']) else ' (config)')
    called = _called(asked)
    floor = f"min_track_budget {p['min_track_budget']:.4g}" + (
        (' (not applied: one condition)' if single else ' (not applied: no condition track asked for)') if not gated else
        f" (auto: the {p['floor_percentile']:g}th percentile of the regions' stronger condition budget, "
        f"{_interval(p['min_track_budget_interval'], p['n_floor_regions'], p['floor_percentile'] / 100)}; a condition "
        f"track below it is not called on, except {called})"
        if auto(p['min_track_budget_requested']) else f' (config; a condition track below it is not called on, except {called})')
    extra = (f"; min_track_budget_frac {p['min_track_budget_frac']:g}" if p['min_track_budget_frac'] and gated else '') + (
        f"; min_budget {p['min_budget']:g}: {p['n_regions'] - p['n_regions_admitted']} of {p['n_regions']} regions left out"
        if p['min_budget'] else '')
    log(f'thresholds: {pct}; {floor}{extra}')
    log('per set and track (called: records that pass the gates; above_cut: called records with a position above the '
        'cut, the precondition for a seqlet):\n' + CAL.summary(surv, settings).to_string(index=False))
    if max_regions:
        per_set = surv.groupby('set_name')['coord'].nunique().to_dict()
        log(f'note: --max-regions {max_regions}: the thresholds are calibrated on the regions of the first {max_regions} '
            f'files only ({per_set}), not on the whole run')
    tails = [(name, tail, iv) for name, tail, iv in (('pct', 'pct_tail', 'pct_interval'),
                                                     ('min_track_budget', 'floor_tail', 'min_track_budget_interval'))
             if tail in p and p[tail] < CAL.FEW_TAIL and (name == 'pct' or gated)]
    if any(None in p[iv] for _, _, iv in tails):
        log(f"note: too few records to bound {', '.join(n for n, _, iv in tails if None in p[iv])} at 95% (see the interval): "
            f"calibrate on more regions, or set the number in [seqlets]")
    elif tails:
        log(f"note: few records in the tail ({', '.join(f'{n} on {p[t]:.0f} records' for n, t, _ in tails)}): another draw "
            f"of regions of the same kind could move the value across its interval, so check that a difference between "
            f"sets holds at both ends")
    if 'attribute' not in cfg and not p['min_budget']:
        strong = CAL.strongest(surv)
        log(f"note: the attributions come from an adapter, so diffgrammar's own selection did not admit these regions; "
            f"their stronger condition budget has 1st percentile {strong.quantile(0.01):.4g}, 5th {strong.quantile(0.05):.4g} "
            f"and median {strong.median():.4g}. {called[0].upper() + called[1:]} {'are' if ' and ' in called else 'is'} "
            f"called whatever the budget, so if the set was not filtered for signal upstream, set [seqlets] min_budget to "
            f"leave out the regions without it ({CAL.BUDGETS} has budget_a / budget_b for every region)")


def step_cluster(cfg):
    from .cluster import cluster_run
    from .seqlets import SeqletCollection

    out = C.out_dir(cfg)
    seqlets = _with_sequences(cfg, SeqletCollection.load(out / 'seqlets'))
    k = cfg['cluster']
    res = cluster_run(seqlets, merge=k['merge'], n_subsample=k['n_subsample'],
                      distance_threshold=k['distance_threshold'], min_cluster_size=k['min_cluster_size'],
                      seed=k['seed'], device=cfg['run']['device'], cwm=k['cwm'], merge_mode=k['merge_mode'], log=log)
    seqlets.meta['cluster'] = res.labels
    seqlets.save(out / 'seqlets')
    np.save(out / 'labels.npy', res.labels)
    if res.merged is not None:                       # the sites per contrast, what the report and the viewer read
        res.merged.save(out / 'merged_seqlets')
        site_map = np.empty(len(res.merge_map), dtype=object)      # one list per site, whatever their lengths
        for i, m in enumerate(res.merge_map):
            site_map[i] = list(m)
        np.save(out / 'merge_map.npy', site_map, allow_pickle=True)
    else:                                            # an earlier clustering's sites, which this run has no need of
        import shutil
        shutil.rmtree(out / 'merged_seqlets', ignore_errors=True)
        (out / 'merge_map.npy').unlink(missing_ok=True)
    res.summary.to_csv(out / 'cluster_summary.csv', index=False)
    cdir = out / 'cluster_consensus'
    cdir.mkdir(exist_ok=True)
    for f in cdir.glob('*_cl[0-9]*.npy'):           # a previous clustering's matrices, in any representation
        f.unlink()
    for cid, m in zip(res.cluster_ids, res.consensus):
        np.save(cdir / f'consensus_cl{cid:03d}.npy', m)
    (cdir / 'cwm.txt').write_text(k['cwm'])
    _consensus_as(cfg, out, res.cluster_ids, res.consensus,         # the other representation, in the same frame
                  'hypothetical' if k['cwm'] == 'contribution' else 'contribution')
    log(f'{len(res.cluster_ids)} clusters; largest:\n{res.summary.head(10).to_string(index=False)}')
    C.provenance(cfg, 'cluster', {'n_clusters': len(res.cluster_ids), 'n_subsample': res.n_subsample, 'cwm': k['cwm'],
                                  'merge': res.merged_clustering, 'merge_mode': k['merge_mode'] if res.merged_clustering else None,
                                  'n_sites': None if res.merged is None else len(res.merged)})


def _consensus(out):
    summary = pd.read_csv(out / 'cluster_summary.csv')
    ids = summary['cluster'].tolist()
    return summary, ids, [np.load(out / 'cluster_consensus' / f'consensus_cl{c:03d}.npy') for c in ids]


def _with_sequences(cfg, seqlets):
    """seqlets with their seq column; runs called before seqlets stored it read it from the attribution source."""
    if 'seq' not in seqlets.meta:
        from .adapters import make_source
        from .seqlets import attach_sequences
        attach_sequences(seqlets, make_source(cfg['attributions']).sequence)
    return seqlets


def _clustered(cfg, out) -> Path:
    """
    The collection the labels and the consensus rest on: merged_seqlets, one row per site per contrast, every site,
    once `cluster` ran on seqlets called on several tracks (cluster.cluster_run), else seqlets as called. The report
    and the viewer read its differential sites (cluster.differential_sites, Analysis.seqlets).
    """
    return out / ('merged_seqlets' if (out / 'merged_seqlets').exists() else 'seqlets')


def _run_cwm(out) -> str:
    """The CWMs a run was clustered on (cluster_consensus/cwm.txt); runs clustered before it existed used hypothetical ones."""
    f = out / 'cluster_consensus' / 'cwm.txt'
    return f.read_text().strip() if f.exists() else 'hypothetical'


def _consensus_as(cfg, out, ids, consensus, kind):
    """
    The run's consensus as `kind` CWMs ('contribution' or 'hypothetical'): the consensus itself when the run was
    clustered on kind, else each cluster's members in kind averaged in its frame (cluster_consensus/{kind}_clNNN.npy;
    `cluster` writes it, and for a run clustered before that it is computed and saved here on first use). Logos
    show contributions; JASPAR is matched on hypothetical CWMs.
    """
    run = _run_cwm(out)
    if run == kind:
        return list(consensus)
    from .cluster import member_consensus
    from .seqlets import SeqletCollection
    paths = [out / 'cluster_consensus' / f'{kind}_cl{c:03d}.npy' for c in ids]
    if not all(p.exists() for p in paths):
        log(f'{kind} consensus of {len(ids)} clusters, from their members')
        clustered = _with_sequences(cfg, SeqletCollection.load(_clustered(cfg, out)))
        contrib = clustered.contributions()
        aligned, shown = (contrib, clustered) if run == 'contribution' else (clustered, contrib)
        for p, m in zip(paths, member_consensus(aligned, shown, clustered.meta['cluster'], ids, consensus,
                                                device=cfg['run']['device'])):
            np.save(p, m)
    return [np.load(p) for p in paths]


PFM_FLANK = 6          # bp of input read beyond each side of a cluster's consensus for its sequence frequencies


def _consensus_pfm(cfg, out, ids, consensus):
    """
    Each cluster's sequence frequencies, what a scan for the cluster uses: its members placed where their CWMs align to
    the consensus (as _consensus_as places them) and their bases read from their regions' inputs over the consensus
    frame and PFM_FLANK bp on each side (cluster.member_frequencies), so flank preferences the short seqlets leave out
    count too. Saved as cluster_consensus/sequence_clNNN.npy on first use.
    """
    paths = [out / 'cluster_consensus' / f'sequence_cl{c:03d}.npy' for c in ids]
    if not all(p.exists() for p in paths):
        from .adapters import make_source
        from .cluster import member_frequencies
        from .seqlets import SeqletCollection
        log(f'sequence frequencies of {len(ids)} clusters, from their members and {PFM_FLANK} bp around them')
        clustered = _with_sequences(cfg, SeqletCollection.load(_clustered(cfg, out)))
        aligned = clustered.contributions() if _run_cwm(out) == 'contribution' else clustered
        for p, m in zip(paths, member_frequencies(aligned, make_source(cfg['attributions']).sequence, ids, consensus,
                                                  flank=PFM_FLANK, device=cfg['run']['device'])):
            np.save(p, m)
    return [np.load(p) for p in paths]


def _logos(cfg, out, ids, consensus):
    """Cluster logos show contributions."""
    return _consensus_as(cfg, out, ids, consensus, 'contribution')


def _cluster_report(cfg, meta, thr, ids, logos, hits, contrasts, clusters=None, targets=None, target_ref=None,
                    target_label='Gene log2FC'):
    """
    The per-cluster report figure, or None for a run whose seqlets predate mot_max_a / mot_max_b. clusters: draw these
    instead of the [report] n_clusters largest (every one with a seqlet in the report's sets, ordered the same way).
    targets, target_ref, target_label: the genes' panel of plotting.plot_cluster_report.
    """
    from . import plotting as P
    from . import summaries as S
    from .cluster import compute_distance_matrix
    c0 = contrasts[0]
    single = not c0.get('a')
    if single:                       # one condition: its seqlets by direction, and their own contribution
        meta = meta.assign(mot_max_a=np.nan, mot_max_b=meta['mot_max'])
    if not {'mot_max_a', 'mot_max_b'} <= set(meta.columns):
        log('cluster report skipped: rerun `seqlets` to store each condition\'s contribution (mot_max_a, mot_max_b)')
        return None
    r = cfg['report']
    sets = r.get('sets') or sorted(meta['set_name'].unique())
    logo_of = dict(zip(ids, logos))
    if clusters is None:
        in_b, in_a = S.report_clusters(meta, sets, n=r['n_clusters'], min_seqlets=r['min_cluster_size'])
    else:
        in_b, in_a = S.report_clusters(meta[meta['cluster'].isin(list(clusters))], sets, n=len(clusters), min_seqlets=1)
    order = []
    for grp in (in_b, in_a):         # similar motifs together, within each direction
        if len(grp) >= 3:
            sim = 1.0 - compute_distance_matrix([logo_of[c] for c in grp], device=cfg['run']['device'],
                                                metric='correlation')[0]
            order += S.order_by_similarity(grp, sim)
        else:
            order += list(grp)
    names = {c: f"cl{c}\n{hits[c][0]['tf']}" if hits.get(c) else f'cl{c}' for c in order}
    la, lb = (f"lowers {c0['label_b']}", f"raises {c0['label_b']}") if single else (c0['label_a'], c0['label_b'])
    return P.plot_cluster_report(meta, order, logo_of, names, sets, [c['name'] for c in contrasts],
                                 thr.groupby(['set_name', 'contrast'])['coord'].nunique().to_dict(),
                                 set_labels=r.get('set_labels', {}), color_a=r.get('color_a', P.DEFAULT_A),
                                 color_b=r.get('color_b', P.DEFAULT_B), label_a=la, label_b=lb,
                                 split=len(in_b), targets=targets, target_ref=target_ref, target_label=target_label)


def step_families(cfg):
    from . import jaspar as J

    out = C.out_dir(cfg)
    j = cfg['jaspar']
    summary, ids_cl, consensus = _consensus(out)
    ids, names, pwms = J.load_meme(J.ensure_meme(j['meme'], log=log))
    hits = J.match(_consensus_as(cfg, out, ids_cl, consensus, 'hypothetical'), ids_cl, ids, names, pwms,
                   device=cfg['run']['device'], top_n=j['top_n'])
    (out / 'jaspar_matches.json').write_text(json.dumps({str(k): v for k, v in hits.items()}))
    cache = Path(j.get('cache_dir') or Path(j['meme']).parent)
    stem = Path(j['meme']).name.removesuffix('.txt').removesuffix('_meme').removesuffix('_pfms')
    ann = J.fetch_annotations(ids, names, cache / f'{stem}_annotations.json', log=log)
    dist = J.pwm_distance(pwms, ids, cache=cache / f'{stem}_pwm_distance.npz', device=cfg['run']['device'])
    ann = J.subfamilies(ann, dist, group_level=j['group_level'], linkage=j['linkage'], p_cutoff=j['p_cutoff'])
    fdir = out / 'families'
    fdir.mkdir(exist_ok=True)
    ann.to_csv(fdir / 'jaspar_subfamilies.csv', index=False)
    fam = J.cluster_families(hits, ann).merge(summary[['cluster', 'n_seqlets']], on='cluster')
    fam.to_csv(fdir / 'cluster_families.csv', index=False)
    log(f'{ann["group"].nunique()} JASPAR {j["group_level"]} groups -> {ann["subfamily"].nunique()} subfamilies; '
        f'{fam["subfamily"].nunique()} subfamilies among {len(fam)} clusters')
    C.provenance(cfg, 'families', {'n_subfamilies': int(ann['subfamily'].nunique()), 'matched_on': 'hypothetical'})


def fdir_annotations(out):
    return out / 'families' / 'jaspar_subfamilies.csv'


def step_report(cfg):
    import matplotlib.pyplot as plt
    from . import plotting as P
    from . import summaries as S
    from .seqlets import SeqletCollection

    out = C.out_dir(cfg)
    if CAL.needs_settings(cfg):
        sys.exit(CAL.missing_message(cfg, Path(cfg.get('_path', 'CONFIG')).name))
    r = cfg['report']
    rdir = out / 'report'
    rdir.mkdir(exist_ok=True)
    P.style()
    from .cluster import differential_sites
    from .selection import contrast_thresholds
    meta = differential_sites(SeqletCollection.load(_clustered(cfg, out))).meta   # the differential sites, one row each
    thr = contrast_thresholds(pd.read_csv(out / 'thresholds.csv'))                 # the contrast's record of each region
    fam = pd.read_csv(out / 'families' / 'cluster_families.csv')
    contrasts = json.loads((out / 'contrasts.json').read_text())
    summary, ids_cl, consensus = _consensus(out)
    hits = {int(k): v for k, v in json.loads((out / 'jaspar_matches.json').read_text()).items()}

    lab = S.label_seqlets(meta, fam, min_cluster_size=r['min_cluster_size'])
    den = S.denominators(meta, thr, r['denominator'])
    level = r['level']
    table = S.motif_table(lab, level=level, den=den)
    table.to_csv(rdir / f'motif_table_{level}.csv', index=False)
    group_table = S.motif_table(lab, level='group', den=den)
    group_table.to_csv(rdir / 'motif_table_group.csv', index=False)
    S.motif_table(lab.assign(cluster_label=lab['cluster'].map(lambda c: f'cl{c}')),
                  level='cluster_label', den=den).to_csv(rdir / 'motif_table_cluster.csv', index=False)

    shown = _logos(cfg, out, ids_cl, consensus)
    fig = P.plot_cluster_logos(ids_cl, shown, summary, hits=hits, n_show=r['n_logos'])
    for ext in ('pdf', 'png'):
        fig.savefig(rdir / f'cluster_logos.{ext}', bbox_inches='tight')
    plt.close(fig)

    logo_of = dict(zip(ids_cl, shown))
    largest = fam.sort_values('n_seqlets', ascending=False).drop_duplicates(level)
    logos = {row[level]: logo_of[row['cluster']] for _, row in largest.iterrows() if row['cluster'] in logo_of}
    c0 = contrasts[0]
    names = [c['name'] for c in contrasts]
    sets = r.get('sets') or sorted(meta['set_name'].unique())
    set_labels = r.get('set_labels', {})
    motifs = list(dict.fromkeys(m for s in sets for m in S.top_motifs(table, level, s, n=r['top_n'])))
    cols = [(s, c) for s in sets for c in names]
    col_labels = [f'{set_labels.get(s, s)}' + (f'\n{c}' if len(names) > 1 else '') + f'\nn={int(den.get((s, c), 0))}'
                  for s, c in cols]
    classes = S.class_sets(sets, c0['label_a'], c0['label_b'])          # [A, B]: the ratio is B over A, as the contrast
    ratio = S.prevalence_ratio(table, level, classes[1], classes[0]) if classes else None
    ratio_label = (f'log2 prevalence, {set_labels.get(classes[1], classes[1])} / '
                   f'{set_labels.get(classes[0], classes[0])}') if classes else ''
    color_a, color_b = r.get('color_a', P.DEFAULT_A), r.get('color_b', P.DEFAULT_B)
    from . import expression as X
    de = X.de_table(cfg)
    candidates = None if de is None else X.tf_members(de, pd.read_csv(fdir_annotations(out)), fam, hits, level, motifs)
    fig = P.plot_motif_bubbles(table, motifs, cols, level=level, logos=logos, column_labels=col_labels,
                               color_a=color_a, color_b=color_b, label_a=c0['label_a'], label_b=c0['label_b'],
                               color_by=r['color_by'], ratio=ratio, ratio_label=ratio_label, de=candidates,
                               de_label=f"TF log2FC ({c0['label_b']} / {c0['label_a']})")
    for ext in ('pdf', 'png'):
        fig.savefig(rdir / f'motif_bubbles.{ext}', bbox_inches='tight')
    plt.close(fig)

    fig = _cluster_report(cfg, meta, thr, ids_cl, shown, hits, contrasts)
    if fig is not None:
        for ext in ('pdf', 'png'):
            fig.savefig(rdir / f'cluster_report.{ext}', bbox_inches='tight')
        plt.close(fig)

    from .analysis import Analysis
    an = Analysis(cfg['_path'])
    plots = [('selection_funnel', an.plot_selection_funnel), ('predicted_signal', an.plot_predicted_signal),
             ('motif_targets', an.plot_motif_targets)]
    if an.expression_table is not None and an.region_genes is not None:
        an.motif_targets()[0].to_csv(rdir / 'motif_targets.csv', index=False, float_format='%.6g')
    for c in contrasts:
        one = Analysis(cfg['_path'], contrast=c['name'])
        tag = f"_{c['name']}" if len(contrasts) > 1 else ''
        plots += [(f'seqlet_threshold{tag}', one.plot_seqlet_threshold), (f'measured_predicted{tag}', one.plot_measured_predicted)]
    for name, plot in plots:
        fig = plot()
        if fig is not None:
            for ext in ('pdf', 'png'):
                fig.savefig(rdir / f'{name}.{ext}', bbox_inches='tight')
    from .view import figures as VF                  # co-occurrence as absolute region counts, sign-matched
    fig = VF.cooc_counts(an, level if level in ('subfamily', 'cluster') else 'subfamily')
    if fig is not None:
        for ext in ('pdf', 'png'):
            fig.savefig(rdir / f'cooccurrence_counts.{ext}', bbox_inches='tight', facecolor='white')
    from . import effects as E
    E.write_pairs(lambda c: Analysis(cfg['_path'], contrast=c), rdir, log=log)
    log(f'report written to {rdir}')
    C.provenance(cfg, 'report', {'level': level, 'denominator': r['denominator']})


def step_attribute(cfg, max_regions=None, select_only=False, predictor=None):
    from . import attribute
    C.provenance(cfg, 'attribute', attribute.run(cfg, max_regions=max_regions, select_only=select_only,
                                                 predictor=predictor, log=log))


def step_pair_regression(cfg):
    """The [pair_regression] step (diffgrammar.pair_regression): every pair of motif families against the measured fold
    change of every region of a table, written to <out_dir>/pair_regression/<source>/."""
    from . import pair_regression
    infos = pair_regression.run(cfg, log=log)
    C.provenance(cfg, 'pair_regression', {src: {k: i[k] for k in ('regions', 'pairs_tested', 'blocks', 'weighted')}
                                          for src, i in infos.items()})


def step_marginalize(cfg, action='run', predictor=None):
    from .marginalize import cooperativity
    info = cooperativity.run(cfg, predictor=predictor, plan_only=action == 'plan', log=log)
    if action == 'run':
        C.provenance(cfg, 'marginalize', info)


def pipeline(cfg, max_regions=None, force=False, predictor=None):
    """Every step the config asks for, in order: attribute, seqlets, cluster, families, report, pair_regression,
    marginalize."""
    from . import attribute
    if 'attribute' in cfg:
        if attribute.finished(cfg) and not force:
            log(f'attributions in {cfg["attributions"]["root"]} are complete; not recomputed (--force recomputes '
                'the selection, and attributes regions not written yet)')
        else:
            step_attribute(cfg, max_regions, predictor=predictor)
    step_seqlets(cfg, max_regions, force)
    step_cluster(cfg)
    step_families(cfg)
    step_report(cfg)
    if 'pair_regression' in cfg:
        step_pair_regression(cfg)
    if 'marginalize' in cfg:
        step_marginalize(cfg, 'run', predictor=predictor)


VIEW_NEEDS = {'seqlets': 'seqlets/meta.parquet', 'cluster': 'cluster_summary.csv', 'families': 'jaspar_matches.json'}


def _free_port(start=8501):
    """The first port from start with nothing listening, so several runs can be open side by side."""
    import socket
    for port in range(start, start + 100):
        with socket.socket() as s:
            if s.connect_ex(('localhost', port)) != 0:
                return port
    sys.exit(f'no free port from {start} to {start + 99}; give one with --port')


def view(config='config.toml', port=None):
    """
    `diffgrammar view`: the run of a config in the browser (diffgrammar.view.app, served by streamlit). It listens on
    localhost only, since it has no login and runs are often unpublished; VS Code and ssh -L forward from there.
    """
    import importlib.util
    import os
    if importlib.util.find_spec('streamlit') is None:
        sys.exit(f'{sys.executable} has no streamlit: activate the diffgrammar environment, or pip install -e ".[view]"')
    path = Path(config).resolve()
    if not path.is_file():
        sys.exit(f"no config at {path}: run this in the folder of the run's config.toml, or give its path")
    cfg = C.load(path)
    out = Path(cfg['run']['out_dir'])
    missing = [step for step, f in VIEW_NEEDS.items() if not (out / f).exists()]
    if missing:
        sys.exit(f"{out} has no output of: {', '.join(missing)}. Run the pipeline first: diffgrammar pipeline {config}")
    if CAL.needs_settings(cfg):
        sys.exit(CAL.missing_message(cfg, config))
    port = port or _free_port()
    src = str(Path(__file__).resolve().parents[1])          # the app imports this checkout of the package
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(p for p in (src, os.environ.get('PYTHONPATH')) if p)}
    print(f'{path}\nOpen http://localhost:{port} (Ctrl+C stops it)', flush=True)
    os.execve(sys.executable, [sys.executable, '-m', 'streamlit', 'run', str(Path(__file__).parent / 'view' / 'app.py'),
                               '--server.port', str(port), '--server.address', 'localhost',
                               '--server.headless', 'true',
                               '--browser.gatherUsageStats', 'false', '--', str(path)], env)


# -- entry point --------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog='diffgrammar', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('seqlets', 'pipeline'):
        p = sub.add_parser(name)
        p.add_argument('config')
        p.add_argument('--max-regions', type=int, default=None, help='first N regions only, for a quick check')
        p.add_argument('--force', action='store_true', help='replace the seqlets of an earlier run')
    for name in ('cluster', 'families', 'report'):
        sub.add_parser(name).add_argument('config')
    sub.add_parser('pair-regression', help='every pair of motif families against the measured fold change of every '
                   'region of a table ([pair_regression], diffgrammar.pair_regression)').add_argument('config')
    p = sub.add_parser('attribute', help='attributions of the [attribute] conditions, in the layout the pipeline reads')
    p.add_argument('config')
    p.add_argument('--max-regions', type=int, default=None, help='first N kept regions only, for a quick check')
    p.add_argument('--select-only', action='store_true', help='write candidates.csv and stop before attributing')
    p = sub.add_parser('marginalize', help='the [marginalize] pairs: what is missing (plan), or compute and read (run)')
    p.add_argument('action', choices=['plan', 'run'])
    p.add_argument('config')
    p = sub.add_parser('view', help='a finished run in the browser (needs the view extra: pip install -e ".[view]")')
    p.add_argument('config', nargs='?', default='config.toml', help='default: config.toml in this folder')
    p.add_argument('--port', type=int, default=None, help='default: the first free port from 8501')
    p = sub.add_parser('export', help='a finished run as one small folder for `view` elsewhere (diffgrammar.export)')
    p.add_argument('config')
    p.add_argument('--out', default=None, help='default: export_<run name> beside the config')
    p.add_argument('--n-regions', type=int, default=20, help='regions with attributions per motif and set')
    p.add_argument('--n-motifs', type=int, default=5, help='motifs per set whose regions keep their attributions')
    for p in sub.choices.values():
        p.add_argument('--track', default=None, help='with [attribute] tracks: this track only (default: every track; '
                                                     'view and export need one when there are several)')
    a = ap.parse_args(argv)
    if C.tracks_of(C.load(a.config) if Path(a.config).is_file() else {}):
        return _per_track(a)
    if a.track:
        sys.exit(f'--track needs a config with [attribute] tracks; {a.config} has none')
    if a.cmd == 'view':
        return view(a.config, a.port)
    if a.cmd == 'export':
        from . import export
        export.run(C.load(a.config), a.out, a.n_regions, a.n_motifs, log=log)
        return 0
    _run_step(a, C.load(a.config))


def _per_track(a):
    """A command on a single-track config: once per track (or the one --track names), each in its own run folder."""
    cfg = C.load(a.config)
    tracks = C.tracks_of(cfg)
    if a.track and a.track not in tracks:
        sys.exit(f'--track {a.track}: not one of [attribute] tracks {tracks}')
    if a.cmd in ('view', 'export'):
        if not a.track and len(tracks) > 1:
            sys.exit(f'{a.config} has one run per track: name one with --track ({", ".join(tracks)}), '
                     f'or open its run config directly ({Path(C.for_track(cfg, tracks[0])["_path"])})')
        tcfg = C.for_track(cfg, a.track or tracks[0])
        if not Path(tcfg['_path']).is_file():
            sys.exit(f"no run of track {a.track or tracks[0]} at {tcfg['run']['out_dir']}: run the pipeline first")
        if a.cmd == 'view':
            return view(tcfg['_path'], a.port)
        from . import export
        export.run(C.load(tcfg['_path']), a.out, a.n_regions, a.n_motifs, log=log)
        return 0
    for t in [a.track] if a.track else tracks:
        tcfg = C.for_track(cfg, t)
        log(f'== track {t}: {tcfg["run"]["out_dir"]}')
        C.write_track_config(tcfg)
        _run_step(a, C.load(tcfg['_path']))
    return 0


def _run_step(a, cfg):
    """One step command (not view or export) on one run's config."""
    import matplotlib
    matplotlib.use('Agg')               # the command line only writes files; notebooks keep their backend
    if a.cmd == 'pipeline':
        pipeline(cfg, a.max_regions, a.force)
    elif a.cmd == 'attribute':
        step_attribute(cfg, a.max_regions, a.select_only)
    elif a.cmd == 'seqlets':
        step_seqlets(cfg, a.max_regions, a.force)
    elif a.cmd == 'marginalize':
        step_marginalize(cfg, a.action)
    elif a.cmd == 'pair-regression':
        step_pair_regression(cfg)
    else:
        {'cluster': step_cluster, 'families': step_families, 'report': step_report}[a.cmd](cfg)


if __name__ == '__main__':
    main()
