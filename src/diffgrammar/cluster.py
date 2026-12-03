"""
Seqlet clustering: CWM distances, agglomerative clustering, consensus CWMs, cross-contrast merge.

Distance between two CWMs is the correlation p-value at their best alignment (diffgrammar.align:
reverse complement allowed, minimum overlap 4 bp); lower is more similar. Clusters come from
complete-linkage agglomerative clustering on that matrix with a p-value cut, so every pair
inside a cluster is similar. The full matrix is O(N^2) in memory, so large runs cluster a random
subsample, build the consensus CWMs from it, and then assign every seqlet to its nearest
consensus (`cluster_run`).

The CWMs compared are contributions by default (cwm='contribution': each CWM times the one-hot of
its own sequence) or the hypothetical CWMs as called (cwm='hypothetical'); the consensus is in the
same representation.

Seqlets are called on several tracks of a region: each condition and their difference under each
contrast (contrast.TRACKS), so the same motif instance is called once per track it clears the
threshold on, and once more per contrast when there are several (one per assay, say).
`merge_overlapping_seqlets` merges seqlets of one region that overlap by at least 30% of the
shorter one into one site, whatever their tracks, clusters the merged set, and the labels go back
to every per-track seqlet, so one motif instance gets one label across tracks and contrasts. A
run with a single track has nothing to merge and is clustered as it is.

Downstream, the differential site is the unit: when the run called several tracks, `cluster_run`
also returns the sites per contrast (the same merge within each contrast, `ClusterResult.merged`),
one row per site spanning every track's seqlet, with its differential seqlet's values where it has
one and `sign` 0, "equal in both conditions", where it has none; `diffgrammar cluster` writes it as
merged_seqlets. The report and the viewer read the sites with a differential seqlet
(`differential_sites`): the condition tracks widen a site past the bases that differ and shape its
motif (cluster membership, consensus, sequence frequencies), but a site they alone found makes no
difference between the conditions and is left out downstream.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .align import compare, consensus_of_clusters
from .seqlets import SeqletCollection, from_cwms
from .sequence import one_hot

MIN_OVERLAP_FRAC = 0.3


def compute_distance_matrix(cwms: List[np.ndarray], device: str = 'cuda:0', min_overlap: int = 4,
                            batchsize: int = 1024, metric: str = 'correlation_pvalue'
                            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    (distance, offsets, revcomp), each (N, N). offsets / revcomp align row CWM to column CWM.
    metric 'correlation' gives 1 - r at the best alignment instead of the p-value.
    """
    distance, offsets, revcomp = compare(
        cwms, cwms, metric=metric, min_overlap=min_overlap, device=device,
        batchsize=batchsize, return_alignment=True)
    return distance.astype(np.float32), offsets, revcomp


def distance_to(queries: List[np.ndarray], targets: List[np.ndarray], device: str = 'cuda:0',
                min_overlap: int = 4, batchsize: int = 1024, metric: str = 'correlation_pvalue') -> np.ndarray:
    """(n_queries, n_targets) correlation p-value distance (or 1 - r with metric 'correlation'), no alignment."""
    return compare(
        queries, targets, metric=metric, min_overlap=min_overlap, device=device,
        batchsize=batchsize, return_alignment=False)


def cluster_seqlets(distance: np.ndarray, distance_threshold: float = 0.05,
                    linkage: str = 'complete') -> np.ndarray:
    """Agglomerative clustering on the precomputed p-value distance; (N,) int32 labels."""
    from sklearn.cluster import AgglomerativeClustering
    np.fill_diagonal(distance, 0.0)
    model = AgglomerativeClustering(n_clusters=None, metric='precomputed', linkage=linkage,
                                    distance_threshold=distance_threshold)
    model.fit(distance.astype(np.float64))
    return model.labels_.astype(np.int32)


def build_consensus(seqlets: SeqletCollection, labels: np.ndarray, distance: np.ndarray,
                    offsets: np.ndarray, revcomp: np.ndarray, remove_low: float = 0.075,
                    minlen: int = 3, min_cluster_size: int = 5) -> Tuple[List[int], List[np.ndarray]]:
    """
    One consensus CWM per cluster of at least min_cluster_size seqlets (align.consensus_of_clusters):
    members aligned at their stored offset to the most central member and averaged, low-coverage
    edges trimmed. The most central member is the one most similar to the rest, so it receives 1 - p-value.
    """
    unique, counts = np.unique(labels, return_counts=True)
    keep = {int(u) for u, c in zip(unique, counts) if u >= 0 and c >= min_cluster_size}
    if not keep:
        return [], []
    filtered = np.where(np.isin(labels, list(keep)), labels, -1)
    consensus = consensus_of_clusters(seqlets.cwm_list(), filtered, 1.0 - distance, offsets, revcomp,
                             norm='max', remove_low=remove_low, minlen=minlen)
    return sorted(keep), consensus


def merge_cluster_cwms(seqlets: SeqletCollection, labels: np.ndarray, cluster_ids: Sequence[int],
                       max_seqlets: int = 3000, seed: int = 0, device: str = 'cuda:0',
                       remove_low: float = 0.075) -> np.ndarray:
    """One consensus over the seqlets of several clusters, built like a cluster consensus."""
    idx = np.flatnonzero(np.isin(labels, list(cluster_ids)))
    if len(idx) > max_seqlets:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_seqlets, replace=False))
    sub = seqlets.take(idx)
    distance, offsets, revcomp = compute_distance_matrix(sub.cwm_list(), device=device)
    _, consensus = build_consensus(sub, np.zeros(len(idx), np.int32), distance, offsets, revcomp,
                                   remove_low=remove_low, min_cluster_size=1)
    return consensus[0]


def member_consensus(aligned: SeqletCollection, shown: SeqletCollection, labels: np.ndarray,
                     cluster_ids: Sequence[int], consensus: Sequence[np.ndarray], device: str = 'cuda:0') -> List[np.ndarray]:
    """
    Per cluster, the mean of its members' CWMs in `shown`, each placed where its CWM in `aligned` (the
    representation the consensus was built from) aligns best to the cluster's consensus: the same members
    in another representation (contributions of a hypothetical consensus, or the reverse), in the consensus
    frame and strand. aligned and shown hold the same seqlets in the same order.
    """
    from .seqlets import reverse_complement_cwm
    labels = np.asarray(labels)
    out = []
    for cl, cons in zip(cluster_ids, consensus):
        idx = np.flatnonzero(labels == cl)
        acc = np.zeros(cons.shape, np.float64)
        if len(idx):
            _, off, rc = compare(
                [aligned.get_cwm(i) for i in idx], [cons], metric='correlation_pvalue', min_overlap=4,
                device=device, batchsize=1024, return_alignment=True)
            for k, i in enumerate(idx):
                c = shown.get_cwm(i)
                c = reverse_complement_cwm(c) if rc[k, 0] else c
                o = int(off[k, 0])
                lo, hi = max(o, 0), min(o + len(c), len(cons))
                if hi > lo:
                    acc[lo:hi] += c[lo - o:hi - o]
            acc /= len(idx)
        out.append(acc.astype(np.float32))
    return out


def member_frequencies(aligned: SeqletCollection, sequence_of, cluster_ids: Sequence[int],
                       consensus: Sequence[np.ndarray], flank: int = 6, device: str = 'cuda:0') -> List[np.ndarray]:
    """
    Per cluster, its members' bases over the consensus frame widened by `flank` bp on each side, (L + 2 flank, 4):
    each member placed where its CWM in `aligned` aligns best to the consensus (as member_consensus places it), its
    bases read from its region's input (sequence_of: coord -> input sequence; complemented and reversed for a member
    on the other strand), counted and divided by the number of members, so a column sums to the share of members
    whose input reaches it. A member whose region's sequence cannot be read adds nothing.
    """
    meta = aligned.meta
    labels = meta['cluster'].to_numpy()
    seqs: dict = {}
    code = {b: k for k, b in enumerate('ACGT')}

    def sequence(coord):
        if coord not in seqs:
            try:
                seqs[coord] = str(sequence_of(coord)).upper()
            except (KeyError, FileNotFoundError, StopIteration):
                seqs[coord] = None
        return seqs[coord]
    out = []
    for cl, cons in zip(cluster_ids, consensus):
        idx = np.flatnonzero(labels == cl)
        acc = np.zeros((len(cons) + 2 * flank, 4), np.float64)
        if len(idx):
            _, off, rc = compare(
                [aligned.get_cwm(i) for i in idx], [cons], metric='correlation_pvalue', min_overlap=4,
                device=device, batchsize=1024, return_alignment=True)
            for k, i in enumerate(idx):
                s = sequence(meta['coord'].iat[i])
                if s is None:
                    continue
                o, start, end = int(off[k, 0]), int(meta['start'].iat[i]), int(meta['end'].iat[i])
                for j in range(-flank, len(cons) + flank):           # frame position j, input position pos
                    pos = end - 1 - (j - o) if rc[k, 0] else start + (j - o)
                    b = code.get(s[pos]) if 0 <= pos < len(s) else None
                    if b is not None:
                        acc[j + flank, 3 - b if rc[k, 0] else b] += 1
            acc /= len(idx)
        out.append(acc.astype(np.float32))
    return out


def differential_sites(sites: SeqletCollection) -> SeqletCollection:
    """
    The downstream unit: the sites with a differential seqlet (a 'diff' member, named in `tracks`; sign +1 or -1).
    A site the condition tracks alone found is equal in both conditions and is left out; the condition tracks only
    widen a site and shape its motif. Seqlets as called (a `track` column, no `tracks`) keep their 'diff' rows.
    Every row when nothing was called on 'diff'.
    """
    meta = sites.meta
    if 'tracks' in meta:
        keep = meta['tracks'].str.contains(':diff', regex=False)
    elif 'track' in meta:
        keep = meta['track'] == 'diff'
    else:
        return sites
    return sites.take(np.flatnonzero(keep.to_numpy())) if keep.any() else sites


def cluster_summary(seqlets: SeqletCollection, labels: np.ndarray, cluster_ids: Sequence[int],
                    consensus_cwms: Sequence[np.ndarray]) -> pd.DataFrame:
    """
    Per cluster: n_seqlets, its differential seqlets (every row of a per-track collection; of the sites, those with
    a 'diff' member, sign +1 or -1), their records, sign split (n_pos stronger in B, n_neg stronger in A), mot_max
    mean / sd, and n_equal, the sites equal in both conditions that belong to the cluster too (they shape its
    consensus, the downstream leaves them out); consensus length.
    """
    meta = seqlets.meta.assign(cluster=labels)
    rows = []
    for cl, cons in zip(cluster_ids, consensus_cwms):
        sub = meta[meta['cluster'] == cl]
        d = sub[sub['sign'] != 0]
        rows.append({'cluster': int(cl), 'n_seqlets': len(d), 'n_records': d['record'].nunique(),
                     'n_pos': int((d['sign'] == 1).sum()), 'n_neg': int((d['sign'] == -1).sum()),
                     'n_equal': len(sub) - len(d),
                     'mean_mot_max': float(d['mot_max'].mean()), 'std_mot_max': float(d['mot_max'].std(ddof=0)),
                     'consensus_len': int(cons.shape[0])})
    return pd.DataFrame(rows).sort_values('n_seqlets', ascending=False).reset_index(drop=True)


MERGE_MODES = ('signed', 'absolute')
#: columns a merged seqlet gets of its own, not from a member
MERGE_COLUMNS = ('record', 'start', 'end', 'seq', 'track', 'contrasts', 'n_contrasts', 'tracks', 'n_tracks', 'n_original')
#: the differential columns of a seqlet, undefined for a site without a 'diff' member
DIFF_COLUMNS = ('mot_max', 'mot_sum', 'mot_mean', 'mot_sum_norm')


def track_identity(meta: pd.DataFrame, track_cols: Sequence[str] = ('contrast', 'track')) -> pd.Series:
    """
    What a seqlet was called on, as one string per row: the values of `track_cols` that the table has, joined by ':'
    ('ATAC:diff'; 'ATAC' for seqlets called before tracks were stored). Seqlets of one site with the same identity
    are the same call; different identities are the tracks a merge spans.
    """
    cols = [c for c in track_cols if c in meta]
    if not cols:
        return pd.Series('', index=meta.index)
    return meta[cols].astype(str).agg(':'.join, axis=1)


def merge_overlapping_seqlets(seqlets: SeqletCollection, track_cols: Sequence[str] = ('contrast', 'track'),
                              min_overlap_frac: float = MIN_OVERLAP_FRAC, mode: str = 'signed',
                              group_cols: Sequence[str] = ('set_name', 'coord')):
    """
    Merge seqlets of one region (group_cols: set_name and coord; with contrast too, one region under one contrast)
    that overlap by >= min_overlap_frac of the shorter one into one site, over every track they were called on
    (track_cols, see track_identity: contrast and track, so a region's conditions, its differential and its other
    contrasts collapse at a shared site). Returns the merged collection and merge_map, the original indices behind
    each merged seqlet.

    The merged CWM is the signed mean of the members' CWMs at their offsets, renormalized so that its contribution
    peak is 1 like a single seqlet's (mode 'signed'). Every stored CWM is divided by its signed peak, so the tracks of
    one site arrive co-oriented and the mean keeps the within-motif structure the members share; the cluster
    distance is correlation based, so only the pattern matters, not the scale. mode 'absolute' sums |CWM| instead,
    for a site that activates on one track and represses on another, whose signed mean would cancel; it loses the
    sign structure inside each motif, so it is not the default. A site with one member keeps its CWM untouched.

    A merged row carries every column of its 'diff' member (the one with the largest |mot_max| when there are
    several): mot_max, sign, repressive, mot_max_a / mot_max_b, cluster and the info columns read the differential
    wherever it was called. A site without a 'diff' member was found on a condition track alone, so it has no
    differential: sign is 0 (equal in both conditions), mot_max, mot_sum, mot_mean and mot_sum_norm are NaN,
    repressive says whether its members' contribution sums below zero, mot_max_a / mot_max_b are its 'a' / 'b'
    members' own mot_max (each condition's contribution at its strongest position, the same quantity a 'diff'
    seqlet's columns hold; NaN for a condition it was not found on), and the other columns come from its strongest
    member. Its own columns: record ('<set>||<coord>', with the contrast in the middle when grouped by it), start,
    end and seq, which span the site, contrasts and tracks (the identities that contributed, ',' joined),
    n_contrasts, n_tracks and n_original (its members). `track` is dropped: `tracks` says where it was found.
    """
    if mode not in MERGE_MODES:
        raise ValueError(f'mode is one of {MERGE_MODES}, not {mode!r}')
    meta = seqlets.meta
    has_seq = 'seq' in meta
    ident = track_identity(meta, track_cols)
    strength = meta['mot_max'].abs() if 'mot_max' in meta else pd.Series(0.0, index=meta.index)
    is_diff = meta['track'].eq('diff') if 'track' in meta else pd.Series(True, index=meta.index)
    group_cols = list(group_cols)
    rows, cwms, merge_map = [], [], []
    for key, gidx in meta.groupby(group_cols).groups.items():
        key = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
        set_name, coord = key['set_name'], key['coord']
        group = meta.loc[gidx].sort_values('start')
        intervals = []
        for idx in group.index:
            s, e = int(meta.at[idx, 'start']), int(meta.at[idx, 'end'])
            if intervals and s < intervals[-1][1]:
                overlap = intervals[-1][1] - s
                shorter = min(e - s, intervals[-1][1] - intervals[-1][0])
                if overlap / shorter >= min_overlap_frac:
                    intervals[-1] = (intervals[-1][0], max(intervals[-1][1], e), intervals[-1][2] + [idx])
                    continue
            intervals.append((s, e, [idx]))
        for m_start, m_end, orig in intervals:
            rep = max(orig, key=lambda i: (bool(is_diff[i]), float(strength[i])))
            if len(orig) == 1:
                m_cwm = np.array(seqlets.get_cwm(orig[0]), np.float32)
                m_seq = str(meta.at[orig[0], 'seq']) if has_seq else ''
            else:
                m_cwm = np.zeros((m_end - m_start, 4), np.float32)
                m_seq = ['N'] * (m_end - m_start)
                for idx in orig:
                    c = seqlets.get_cwm(idx)
                    off = int(meta.at[idx, 'start']) - m_start
                    m_cwm[off:off + len(c)] += np.abs(c) if mode == 'absolute' else c
                    if has_seq:
                        m_seq[off:off + len(c)] = meta.at[idx, 'seq']
                m_seq = ''.join(m_seq)
                m_cwm /= len(orig)
                peak = float(np.abs(m_cwm * one_hot(m_seq)).max()) if has_seq and 'N' not in m_seq else float(np.abs(m_cwm).max())
                if peak > 0:
                    m_cwm /= peak
            idents = sorted(set(ident[orig]))
            row = {k: v for k, v in meta.loc[rep].items() if k not in MERGE_COLUMNS}
            if 'track' in meta and not is_diff[rep]:          # no differential seqlet here: equal in both conditions
                row['sign'] = 0
                row.update({c: np.nan for c in DIFF_COLUMNS if c in row})
                if 'mot_sum' in meta:
                    row['repressive'] = bool(meta.loc[orig, 'mot_sum'].sum() < 0)
                for t, c in (('a', 'mot_max_a'), ('b', 'mot_max_b')):
                    members = [i for i in orig if meta.at[i, 'track'] == t]
                    row[c] = float(meta.at[max(members, key=lambda i: float(strength[i])), 'mot_max']) if members else np.nan
            record = '||'.join([set_name] + ([str(key['contrast'])] if 'contrast' in key else []) + [coord])
            row.update({'record': record, 'start': m_start, 'end': m_end,
                        'contrasts': ','.join(sorted({str(meta.at[i, 'contrast']) for i in orig})) if 'contrast' in meta else '',
                        'n_contrasts': len({meta.at[i, 'contrast'] for i in orig}) if 'contrast' in meta else 0,
                        'tracks': ','.join(idents), 'n_tracks': len(idents), 'n_original': len(orig),
                        **({'seq': m_seq} if has_seq else {})})
            rows.append(row)
            cwms.append(m_cwm)
            merge_map.append(orig)
    return from_cwms(pd.DataFrame(rows), cwms), merge_map


@dataclass
class ClusterResult:
    labels: np.ndarray                  # (N,) per original seqlet
    cluster_ids: List[int]
    consensus: List[np.ndarray]
    summary: pd.DataFrame               # per cluster, over the sites when there are several tracks
    merged: Optional[SeqletCollection]  # the sites: one row per site per contrast, labelled; None with one track
    merge_map: Optional[list]           # the original indices behind each site
    n_subsample: int
    merged_clustering: bool = False     # whether the clustering ran on the sites merged across tracks and contrasts


def cluster_run(seqlets: SeqletCollection, merge: bool = True, n_subsample: int = 20_000,
                distance_threshold: float = 0.05, min_cluster_size: int = 3, seed: int = 42,
                device: str = 'cuda', cwm: str = 'contribution', merge_mode: str = 'signed', log=print) -> ClusterResult:
    """
    Cluster a collection end to end: with merge, the seqlets of one site are merged across tracks and
    contrasts (merge_overlapping_seqlets, with merge_mode) and the merged set is clustered (skipped
    when the collection was called on a single track, since there is then nothing to merge); random
    subsample of at most n_subsample CWMs for the distance matrix, clustering and consensus on the
    subsample, then every seqlet to its nearest consensus (the subsample keeps its exact labels),
    and labels back to the per-track seqlets. cwm: 'contribution' (needs seq) or 'hypothetical',
    the CWMs compared.

    When the collection was called on several tracks, the result also holds the sites per contrast
    (`merged`: the same merge within each contrast, labelled, hypothetical CWMs), of which those with
    a differential seqlet are what the downstream reads (differential_sites) and what the summary
    counts; without merge a site's tracks may have landed in different clusters, and the site takes
    its 'diff' member's.
    """
    if cwm not in ('contribution', 'hypothetical'):
        raise ValueError(f"cwm is 'contribution' or 'hypothetical', not {cwm!r}")
    if merge_mode not in MERGE_MODES:
        raise ValueError(f'merge_mode is one of {MERGE_MODES}, not {merge_mode!r}')
    tracks = sorted(track_identity(seqlets.meta).unique())
    multi_track = 'track' in seqlets.meta and seqlets.meta['track'].nunique() > 1
    if merge and len(tracks) <= 1:
        log(f'one track ({tracks[0] if tracks else "none"}): nothing to merge, the seqlets are clustered as they are')
        merge = False
    if merge:
        merged, merge_map = merge_overlapping_seqlets(seqlets, mode=merge_mode)
        shared = int((merged.meta['n_tracks'] > 1).sum())
        log(f'{len(seqlets)} seqlets on {len(tracks)} tracks -> {len(merged)} merged sites, {shared} with more than one '
            f'track ({merge_mode} mean)')
        to_cluster = merged
    else:
        merged, merge_map, to_cluster = None, None, seqlets
    if cwm == 'contribution':        # the same as merging contributions: merged members share one sequence
        to_cluster = to_cluster.contributions()

    n_total = len(to_cluster)
    if n_total > n_subsample:
        sub_idx = np.sort(np.random.default_rng(seed).choice(n_total, n_subsample, replace=False))
    else:
        sub_idx = np.arange(n_total)
    sub = to_cluster.take(sub_idx)
    log(f'distance matrix {len(sub)} x {len(sub)} (~{len(sub) ** 2 * 4 / 1e9:.1f} GB)')
    distance, offsets, revcomp = compute_distance_matrix(sub.cwm_list(), device=device)
    labels_sub = cluster_seqlets(distance, distance_threshold=distance_threshold)
    cluster_ids, consensus = build_consensus(sub, labels_sub, distance, offsets, revcomp,
                                             min_cluster_size=min_cluster_size)
    log(f'{len(set(labels_sub))} raw clusters, {len(cluster_ids)} with >= {min_cluster_size} seqlets')
    del distance, offsets, revcomp
    gc.collect()

    d = distance_to(to_cluster.cwm_list(), consensus, device=device)
    labels = np.array([cluster_ids[j] for j in np.argmin(d, axis=1)])
    keep = set(cluster_ids)
    for k, i in enumerate(sub_idx):
        if labels_sub[k] in keep:
            labels[i] = labels_sub[k]
    del d
    gc.collect()

    if merge:
        original = np.full(len(seqlets), -1, dtype=int)
        for mi, orig in enumerate(merge_map):
            original[orig] = labels[mi]
    else:
        original = labels
    assert (original >= 0).all(), 'some seqlets were not assigned'
    if multi_track:                  # the sites per contrast: what the downstream reads
        labelled = SeqletCollection(seqlets.meta.assign(cluster=original), seqlets.cwm_buffer, seqlets.cwm_offsets)
        sites, site_map = merge_overlapping_seqlets(labelled, group_cols=('set_name', 'coord', 'contrast'), mode=merge_mode)
        with_diff = int(sites.meta['tracks'].str.contains(':diff').sum())
        mixed = sum(len(set(original[o])) > 1 for o in site_map)
        log(f'{len(seqlets)} seqlets -> {len(sites)} sites per contrast: {with_diff} differential (what the report and '
            f'the viewer read), {len(sites) - with_diff} equal in both conditions (they shape the motifs only)'
            + (f'; {mixed} sites whose tracks fell in different clusters take their differential seqlet\'s' if mixed else ''))
        summary = cluster_summary(sites, sites.meta['cluster'].to_numpy(), cluster_ids, consensus)
    else:
        sites, site_map = None, None
        summary = cluster_summary(seqlets, original, cluster_ids, consensus)
    return ClusterResult(original, cluster_ids, consensus, summary, sites, site_map, len(sub_idx), merge)


def orient_like(cwms: Sequence[np.ndarray], reference: np.ndarray, device: str = 'cuda:0',
                apply_to: Optional[Sequence[np.ndarray]] = None) -> List[np.ndarray]:
    """
    Each CWM on the strand that aligns best to `reference` (reverse-complemented where needed). apply_to:
    matrices in the frames of cwms (the contribution consensus, say) to flip and return instead.
    """
    from .seqlets import reverse_complement_cwm
    _, _, rc = compare(list(cwms), [reference], metric='correlation_pvalue', min_overlap=4, device=device, batchsize=256, return_alignment=True)
    return [reverse_complement_cwm(c) if rc[i, 0] else c for i, c in enumerate(apply_to if apply_to is not None else cwms)]
