"""
Motifs found by scanning each region's sequence with matrices: the second way to say which motifs a region carries,
beside its seqlets. It lets co-occurrence be counted both ways (diffgrammar.view.data, source='scan'), and it reads
the motifs of regions that have no attributions (diffgrammar.pair_regression).

A motif key is scanned with the JASPAR matrices that best match its clusters (the families step's matrix_id;
key_matrices) or, at the cluster level, where clusters that share a best match must stay apart, with each cluster's own
sequence frequencies, from its members and a few bp around them, over its informative columns (cluster_matrices), by
FIMO (memesuite-lite, both strands, p < threshold), over the central `window` bp of each region's input: by default
the whole input, the same sequence the attributions cover. A key is present
in a region where any of its matrices hits. A matrix of n bp cannot reach a p below 4^-n, so one shorter than 7 bp
never passes the default threshold of 1e-4: scan leaves such matrices out (reachable), as memelite would otherwise
report their exact matches with p = 0.

    from diffgrammar import scan
    hits = scan.scan(onehot, {'MA0511.2': pwm})            # FIMO hits in sequences (N, 4, L)
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from .sequence import one_hot

#: [cooccurrence] settings of the scanning source
SCAN_DEFAULTS = {'scan_threshold': 1e-4, 'scan_window': None}
HIT_COLUMNS = ['seq', 'matrix', 'start', 'end', 'strand', 'score', 'p']


def key_matrices(an, labels: pd.DataFrame) -> Dict[str, Dict[str, np.ndarray]]:
    """
    key -> {matrix id: probability matrix (4, length)}: the best JASPAR match of each of the key's clusters (labels:
    view.data.motif_labels, one row per cluster with its key). Clusters without a match, or whose match is not among
    the run's JASPAR matrices, add nothing.
    """
    ids, _, pwms = an.jaspar
    pwm = dict(zip(ids, pwms))
    best = an.families.set_index('cluster')['matrix_id']
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for c, k in zip(labels['cluster'], labels['key']):
        mid = best.get(c)
        if isinstance(mid, str) and mid in pwm:
            out.setdefault(k, {})[mid] = np.asarray(pwm[mid], float).T
    return out


def cluster_pwm(pfm: np.ndarray, min_bits: float = 0.5, min_cover: float = 0.5, prior: float = 0.05) -> Optional[np.ndarray]:
    """
    A cluster's own probability matrix (4, length) to scan with, from its sequence frequencies (Analysis.pfms: (L, 4)
    over its consensus frame and some flank, divided by the number of members, so a column sums to the share of
    members whose input reaches it): each column's frequencies among those members, with a uniform prior of weight
    `prior`, from the first to the last column of at least min_bits of information that min_cover of the members
    reach, so flanks without a preference drop out and a gap inside the motif stays. None when no column qualifies.
    """
    pfm = np.asarray(pfm, float)
    cover = pfm.sum(1)
    q = (pfm + prior / 4) / (cover[:, None] + prior)
    bits = 2 + (q * np.log2(q)).sum(1)
    ok = np.flatnonzero((bits >= min_bits) & (cover >= min_cover))
    return q[ok[0]:ok[-1] + 1].T if len(ok) else None


def cluster_matrices(an, labels: pd.DataFrame, **kw) -> Dict[str, Dict[str, np.ndarray]]:
    """
    key -> {'cl<id>': probability matrix (4, length)}: each cluster's own matrix (cluster_pwm of Analysis.pfms), for
    the cluster level, where clusters that share a best JASPAR match must stay apart. labels: view.data.motif_labels.
    Clusters without a column of enough information add nothing.
    """
    out: Dict[str, Dict[str, np.ndarray]] = {}
    pfms = an.pfms
    for c, k in zip(labels['cluster'], labels['key']):
        m = cluster_pwm(pfms[int(c)], **kw) if int(c) in pfms else None
        if m is not None:
            out.setdefault(k, {})[f'cl{int(c)}'] = m
    return out


def reachable(matrices: Dict[str, np.ndarray], threshold: float) -> Dict[str, np.ndarray]:
    """
    The matrices (4, length) that can reach a p below threshold: under FIMO's uniform background no site of a matrix of
    n bp has p below 4^-n. memelite reports p = 0 for a short matrix's best sites whatever its length, so scan leaves
    the others out rather than take their exact matches as hits.
    """
    return {k: m for k, m in matrices.items() if 0.25 ** np.asarray(m).shape[1] <= threshold}


def scan(onehot: np.ndarray, matrices: Dict[str, np.ndarray], threshold: float = 1e-4) -> pd.DataFrame:
    """
    FIMO hits of every matrix that can reach p < threshold (reachable) in one-hot sequences (N, 4, L): seq (its index),
    matrix, start, end, strand, score, p.
    """
    matrices = reachable(matrices, threshold)
    if not len(onehot) or not matrices:
        return pd.DataFrame(columns=HIT_COLUMNS)
    from memelite import fimo
    hits = [h for h in fimo(matrices, np.ascontiguousarray(onehot, dtype=np.float32), threshold=threshold) if len(h)]
    if not hits:
        return pd.DataFrame(columns=HIT_COLUMNS)
    t = pd.concat(hits, ignore_index=True).rename(columns={'motif_name': 'matrix', 'sequence_name': 'seq', 'p-value': 'p'})
    return t[HIT_COLUMNS].astype({'seq': int, 'start': int, 'end': int})


def central(coord: str, length: int, window: Optional[int] = None) -> slice:
    """
    The part of an input of `length` bp to scan: the central `window` bp, by default the whole input, so the scan
    covers everything the attributions cover. Give the width of the region's coordinate interval to scan the called
    region alone (250 for 'chr1:100-350') rather than the flanks the model also reads.
    """
    if window is None:
        window = length
    window = min(int(window), length)
    lo = (length - window) // 2
    return slice(lo, lo + window)


def region_hits(regions: pd.DataFrame, matrices: Dict[str, Dict[str, np.ndarray]], sequence: Callable[[str], str],
                window: Optional[int] = None, threshold: float = 1e-4) -> pd.DataFrame:
    """
    Hits of every key's matrices in the central `window` bp (see central) of each region of `regions` (coord,
    set_name): set_name, coord, key, matrix, start, end (input coordinates, as seqlets), strand, score, p. matrices:
    key_matrices; sequence: coord -> the region's input sequence. A matrix shared by several keys counts for each.
    """
    by_matrix: Dict[str, list] = {}
    for k, ms in matrices.items():
        for mid in ms:
            by_matrix.setdefault(mid, []).append(k)
    pwms = {mid: next(ms[mid] for ms in matrices.values() if mid in ms) for mid in by_matrix}
    rows = regions.drop_duplicates('coord').reset_index(drop=True)
    cut, parts = [], {}
    for coord in rows['coord']:
        s = sequence(coord)
        part = central(coord, len(s), window)
        cut.append(part.start)
        parts.setdefault(part.stop - part.start, []).append((len(cut) - 1, one_hot(s[part]).T))
    out = []
    for _, group in parts.items():                       # FIMO wants one length per call
        idx = np.array([i for i, _ in group])
        hits = scan(np.stack([x for _, x in group]), pwms, threshold)
        if len(hits):
            hits['seq'] = idx[hits['seq'].to_numpy()]
            out.append(hits)
    cols = ['set_name', 'coord', 'key', 'matrix', 'start', 'end', 'strand', 'score', 'p']
    if not out:
        return pd.DataFrame(columns=cols)
    h = pd.concat(out, ignore_index=True)
    shift = np.asarray(cut)[h['seq'].to_numpy()]
    h = h.assign(coord=rows['coord'].to_numpy()[h['seq']], set_name=rows['set_name'].to_numpy()[h['seq']],
                 start=h['start'] + shift, end=h['end'] + shift, key=h['matrix'].map(by_matrix)).explode('key')
    return h[cols].sort_values(['coord', 'start', 'key'], kind='stable', ignore_index=True)
