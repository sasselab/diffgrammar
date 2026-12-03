"""
Report tables: how often each motif (cluster, subfamily or family) occurs in each region set and
contrast, and in which direction it acts.

Prevalence is the share of regions carrying the motif. Its denominator is stated explicitly
because it changes the numbers: 'with_seqlet' counts regions with at least one seqlet in that
set and contrast, 'attributed' counts every region that was
attributed and passed into seqlet calling, whether or not a seqlet was found there.

Direction uses the polarity-corrected sign: share_b is the fraction of a motif's seqlets whose
effect is stronger in condition B, share_equal the fraction equal in both (sites found on a
condition track alone, sign 0; the rest are stronger in A). The median mot_max is the signed
contribution at the seqlet's strongest position, so it also carries magnitude; sites equal in
both have none and are left out of it.
"""
from __future__ import annotations

import re
from typing import Optional, Sequence

import numpy as np
import pandas as pd


def denominators(meta: pd.DataFrame, thresholds: Optional[pd.DataFrame] = None,
                 mode: str = 'with_seqlet') -> pd.Series:
    """(set_name, contrast) -> number of regions."""
    if mode == 'with_seqlet':
        return meta.groupby(['set_name', 'contrast'])['coord'].nunique()
    if mode == 'attributed':
        if thresholds is None:
            raise ValueError("mode 'attributed' needs the threshold table of the seqlet run")
        return thresholds.groupby(['set_name', 'contrast'])['coord'].nunique()
    raise ValueError(f'unknown denominator mode {mode!r}')


def class_sets(sets: Sequence[str], label_a: str, label_b: str) -> list:
    """
    Two region classes as [A, B], so that every comparison between them runs the contrast's way, B over A: B is the
    set named after label_b when exactly one is, else A is the set named after label_a when exactly one is, else the
    order given. A set is named after a label that is a word of its name (`Treg_high`, `seed_Treg`), else that its
    name contains. Empty unless there are two sets.
    """
    sets = list(sets)
    if len(sets) != 2:
        return []
    for whole in (True, False):
        for label, is_b in ((label_b, True), (label_a, False)):
            if not label:
                continue
            word = re.compile(rf'(?<![A-Za-z0-9]){re.escape(str(label))}(?![A-Za-z0-9])')
            named = [s for s in sets if (word.search(str(s)) if whole else str(label) in str(s))]
            if len(named) == 1:
                other = next(s for s in sets if s != named[0])
                return [other, named[0]] if is_b else [named[0], other]
    return sets


def label_seqlets(meta: pd.DataFrame, families: pd.DataFrame, min_cluster_size: int = 1) -> pd.DataFrame:
    """Seqlet table joined to its cluster's tf / group / subfamily; small clusters dropped."""
    sizes = meta.groupby('cluster').size()
    keep = families[families['cluster'].map(sizes).fillna(0) >= min_cluster_size]
    return meta.merge(keep[['cluster', 'tf', 'group', 'subfamily']], on='cluster', how='inner')


def motif_table(meta: pd.DataFrame, level: str = 'subfamily', den: Optional[pd.Series] = None,
                effect: str = 'mot_max') -> pd.DataFrame:
    """
    One row per (motif, set_name, contrast): regions, prevalence %, seqlets, median effect,
    share stronger in B, and the TFs whose matrices best match the motif's clusters.
    """
    den = denominators(meta) if den is None else den
    rows = []
    for (m, s, c), g in meta.groupby([level, 'set_name', 'contrast']):
        n_reg = g['coord'].nunique()
        tfs = g.groupby('tf').size().sort_values(ascending=False).index[:3] if 'tf' in g else []
        with_effect = g[effect].dropna()                       # sites equal in both conditions have none
        rows.append({level: m, 'set_name': s, 'contrast': c, 'regions': n_reg,
                     'prevalence_pct': 100 * n_reg / den.get((s, c), np.nan), 'seqlets': len(g),
                     'clusters': g['cluster'].nunique(),
                     'median_effect': float(with_effect.median()) if len(with_effect) else np.nan,
                     'share_b': float((g['sign'] > 0).mean()), 'share_equal': float((g['sign'] == 0).mean()),
                     'top_tfs': ', '.join(tfs)})
    return pd.DataFrame(rows)


def top_motifs(table: pd.DataFrame, level: str, set_name: str, n: int = 20,
               contrasts: Optional[Sequence[str]] = None) -> list:
    """The n motifs with the most regions in set_name, summed over the given contrasts."""
    t = table[table['set_name'] == set_name]
    if contrasts is not None:
        t = t[t['contrast'].isin(contrasts)]
    return t.groupby(level)['regions'].sum().nlargest(n).index.tolist()


def prevalence_ratio(table: pd.DataFrame, level: str, numerator: str, denominator: str) -> pd.Series:
    """
    log2 of a motif's prevalence in one region class over another, averaged over contrasts, with one
    pseudo-region in each class so that a motif absent from one class stays finite.
    """
    t = table.assign(n_class=table['regions'] * 100 / table['prevalence_pct'])
    out = {}
    for m, g in t.groupby(level):
        vals = []
        for c, gc in g.groupby('contrast'):
            a, b = gc[gc['set_name'] == numerator], gc[gc['set_name'] == denominator]
            if a.empty and b.empty:
                continue
            na = float(a['n_class'].iloc[0]) if len(a) else float(t.loc[t['set_name'] == numerator, 'n_class'].max())
            nb = float(b['n_class'].iloc[0]) if len(b) else float(t.loc[t['set_name'] == denominator, 'n_class'].max())
            ra = float(a['regions'].iloc[0]) if len(a) else 0.0
            rb = float(b['regions'].iloc[0]) if len(b) else 0.0
            vals.append(np.log2(((ra + 1) / (na + 1)) / ((rb + 1) / (nb + 1))))
        if vals:
            out[m] = float(np.mean(vals))
    return pd.Series(out)


def report_clusters(meta: pd.DataFrame, sets: Sequence[str], n: int = 26, min_seqlets: int = 30) -> tuple:
    """
    The n largest clusters with at least min_seqlets seqlets in `sets`, split by the sign of their mean
    mot_max: (stronger in B, stronger in A), each largest first. A cluster whose seqlets are all equal in
    both conditions (no mot_max) goes last, with those stronger in A.
    """
    m = meta[meta['set_name'].isin(sets)]
    size = m.groupby('cluster').size()
    top = size[size >= min_seqlets].nlargest(n).index
    mean = m[m['cluster'].isin(top)].groupby('cluster')['mot_max'].mean()
    return [int(c) for c in top if mean[c] >= 0], [int(c) for c in top if not mean[c] >= 0]


def order_by_similarity(ids: Sequence[int], r: np.ndarray) -> list:
    """ids reordered so similar motifs sit together: average linkage on 1 - r, r an (n, n) similarity."""
    if len(ids) < 3:
        return list(ids)
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    d = np.clip(1.0 - np.nan_to_num(np.maximum(r, r.T)), 0.0, None)
    np.fill_diagonal(d, 0.0)
    return [ids[i] for i in leaves_list(linkage(squareform(d, checks=False), method='average'))]
