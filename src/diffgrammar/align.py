"""
Motif alignment and distance: how two matrices are compared at their best offset and strand, and how a cluster's
members are averaged into one consensus. Used to cluster seqlets, to match clusters to JASPAR and to split JASPAR
families into subfamilies.

A matrix is (L, 4), columns A, C, G, T: a CWM, a hypothetical attribution or a JASPAR PWM. `compare` puts every query
against every target at every offset where the two overlap by at least `min_overlap` positions, on both strands when
`reverse_complement` is set. At each offset the two are laid in one window covering both, the positions one matrix
does not reach filled with zeros, and the Pearson correlation r of the two windows (all 4 x window length values) is
taken. The offset and strand with the largest r are kept. With zero padding every term of r but the cross product
is a property of one matrix alone, so one cross-correlation gives r at every offset at once.

    metric = "correlation"          1 - r at the best alignment
    metric = "correlation_pvalue"   the two-sided p-value of r on n = 4 x window length values (t-test); for r < 0 the
                                    reciprocal, so anti-correlated matrices are far apart. The pipeline clusters on
                                    this distance (complete linkage, cut at 0.05).

The offset of a query against a target is the target position at which the query's first position sits, after the
query is reverse-complemented where `revcomp` says so. `consensus_of_clusters` uses those offsets to stack a
cluster's members on its most central member.

This is a rewrite of torch_compute_similarity_motifs(exact=True, padding=0) and combine_pwms in
drg_tools.motif_analysis (Alexander Sasse, BSD 3-clause), kept so that the distances and offsets of runs made with
drg_tools still hold: the same windows, the same r, the same tie rules (the first of equal offsets, the other strand
only when strictly better). Differences: r is kept in float64 (drg_tools stored it in float32, which moves the
p-value of near-identical matrices, r close to 1, by up to a factor of about three, all of them far below any cut);
exact ties between two alignments, common among palindromic JASPAR matrices, can fall to the other alignment through
rounding; r = -1 gives a finite distance (drg_tools returns NaN there, its guard covering only r = +1); and only the
two correlation metrics exist. drg_tools computed on the CPU whatever device it was given;
`device` here is where the arithmetic runs, in float64 either way.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import t as t_dist

METRICS = ('correlation', 'correlation_pvalue')


def reverse_complement(m: np.ndarray) -> np.ndarray:
    """The other strand of an (L, 4) matrix, columns A, C, G, T."""
    return m[::-1, ::-1]


def compare(queries: Sequence[np.ndarray], targets: Sequence[np.ndarray], metric: str = 'correlation_pvalue',
            min_overlap: int = 4, reverse_complement: bool = True, device: str = 'cpu', batchsize: int = 1024,
            return_alignment: bool = False, min_p: float = 1e-127
            ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Distance of every query to every target at their best alignment: (n_queries, n_targets) float64. With
    return_alignment also offsets (int32: where the query's first position sits on the target) and revcomp (int8: 1
    where the query is reverse-complemented in that alignment). `batchsize` caps the targets compared at once; the
    chunk shrinks further when queries x targets x offsets would pass 25 million values (about 200 MB each).
    """
    if metric not in METRICS:
        raise ValueError(f'metric is one of {METRICS}, not {metric!r}')
    queries = [np.asarray(q, dtype=np.float64) for q in queries]
    targets = [np.asarray(t, dtype=np.float64) for t in targets]
    nq, nt = len(queries), len(targets)
    r = np.zeros((nq, nt), np.float64)
    n = np.zeros((nq, nt), np.int64)
    offsets = np.zeros((nq, nt), np.int32)
    revcomp = np.zeros((nq, nt), np.int8)
    if nq and nt:
        q_groups = _by_length(queries)
        t_groups = _by_length(targets)
        with torch.no_grad():
            for lq, qi in q_groups:
                q = torch.tensor(np.stack([queries[i] for i in qi]), device=device).transpose(-1, -2)   # (n, 4, L)
                q_rc = q.flip([-1, -2]) if reverse_complement else None
                for lt, ti in t_groups:
                    n_off = lt + lq - 2 * min_overlap + 1
                    chunk = max(1, min(batchsize, int(2.5e7 // (len(qi) * n_off))))
                    for b in range(0, len(ti), chunk):
                        tb = ti[b:b + chunk]
                        t = torch.tensor(np.stack([targets[i] for i in tb]), device=device).transpose(-1, -2)
                        best, off = _best_alignment(q, t, min_overlap)
                        rc = np.zeros(best.shape, bool)
                        if q_rc is not None:
                            best_rc, off_rc = _best_alignment(q_rc, t, min_overlap)
                            rc = best_rc > best
                            best, off = np.where(rc, best_rc, best), np.where(rc, off_rc, off)
                        rows, cols = np.ix_(qi, tb)
                        r[rows, cols] = best
                        offsets[rows, cols] = off
                        revcomp[rows, cols] = rc
                        n[rows, cols] = 4 * (np.maximum(lq + off, lt) - np.minimum(off, 0))
    if metric == 'correlation':
        distance = 1.0 - r
    else:
        distance = correlation_pvalue(r, n, min_p)
    if return_alignment:
        return distance, offsets, revcomp
    return distance


def correlation_pvalue(r: np.ndarray, n: np.ndarray, min_p: float = 1e-127, eps: float = 1e-7) -> np.ndarray:
    """
    Two-sided p-value of a Pearson r on n values (t with n - 1 degrees of freedom), floored at min_p; for r < 0 its
    reciprocal, so the result orders matrices from identical (near 0) through unrelated (near 1) to opposite (large).
    """
    r = np.clip(np.asarray(r, np.float64), -1.0, 1.0)
    n = np.asarray(n, np.float64)
    tt = r * np.sqrt(n - 2) / np.sqrt(1.0 - (np.abs(r) - eps) ** 2)     # eps keeps |r| = 1 finite
    p = 2.0 * t_dist.sf(np.abs(tt), n - 1) + min_p
    return np.where(r >= 0, p, 1.0 / p)


def _by_length(mats: Sequence[np.ndarray]) -> List[Tuple[int, np.ndarray]]:
    lengths = np.array([len(m) for m in mats])
    return [(int(L), np.flatnonzero(lengths == L)) for L in np.unique(lengths)]


def _best_alignment(q: torch.Tensor, t: torch.Tensor, min_overlap: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pearson r of every query (nq, 4, lq) with every target (nt, 4, lt) at the best offset: (nq, nt) r and (nq, nt)
    offset of the query's first position on the target. Offsets run from -(lq - min_overlap) to lt - min_overlap; the
    first of equal maxima is kept.

    At an offset the window covering both matrices has w positions, n = 4 w values, and each matrix is zero outside
    itself, so with S1 = sum, S2 = sum of squares over a matrix and XY the cross product over the overlap:
    r = (XY - S1q S1t / n) / sqrt((S2q - S1q^2 / n) (S2t - S1t^2 / n)). XY at every offset is one cross-correlation.
    """
    lq, lt = q.shape[-1], t.shape[-1]
    pad = lq - min_overlap                                     # the query may hang over by all but min_overlap
    xy = F.conv1d(F.pad(t, (pad, pad)), q).transpose(0, 1)     # (nq, nt, n_off): the query at offset k - pad
    offsets = torch.arange(xy.shape[-1], device=q.device) - pad
    n = 4 * (torch.maximum(offsets + lq, torch.tensor(lt, device=q.device)) - torch.clamp(offsets, max=0))
    n = n.to(q.dtype)
    s1q, s2q = q.sum(dim=(-1, -2))[:, None, None], (q ** 2).sum(dim=(-1, -2))[:, None, None]
    s1t, s2t = t.sum(dim=(-1, -2))[None, :, None], (t ** 2).sum(dim=(-1, -2))[None, :, None]
    var = (s2q - s1q ** 2 / n) * (s2t - s1t ** 2 / n)
    r = (xy - s1q * s1t / n) / torch.sqrt(torch.clamp(var, min=0))
    r = torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)  # a flat window has no correlation
    best, arg = torch.max(r, dim=-1)
    return best.cpu().numpy(), (arg - pad).cpu().numpy().astype(np.int32)


def consensus_of_clusters(mats: Sequence[np.ndarray], labels: np.ndarray, similarity: np.ndarray,
                          offsets: np.ndarray, revcomp: np.ndarray, norm: str = 'max', remove_low: float = 0.075,
                          minlen: int = 3) -> List[np.ndarray]:
    """
    One consensus per cluster label (labels >= 0, in increasing order): the members stacked on the most central one
    (the largest row sum of `similarity`), each at its offset to it and reverse-complemented where `revcomp` says
    so, summed, and divided by the number of members (norm 'max') or by the members covering each position
    ('mean'). Positions whose summed magnitude is below `remove_low` of the largest are trimmed from both ends; a
    consensus shorter than `minlen` after that is all zeros.
    """
    labels = np.asarray(labels)
    lengths = np.array([len(m) for m in mats])
    out = []
    for u in np.unique(labels[labels >= 0]):
        members = np.flatnonzero(labels == u)
        order = members[np.argsort(-similarity[members][:, members].sum(axis=1))]
        centre = order[0]
        out.append(_stack(
            [mats[m] for m in order], lengths[order], offsets[order, centre], revcomp[order, centre],
            norm=norm, remove_low=remove_low, minlen=minlen))
    return out


def _stack(mats: List[np.ndarray], lengths: np.ndarray, offsets: np.ndarray, revcomp: np.ndarray, norm: str,
           remove_low: float, minlen: int) -> np.ndarray:
    centre_len = len(mats[0])
    if len(mats) > 1:
        start = -min(0, int(offsets.min()))
        total = centre_len + max(0, int((offsets + lengths - centre_len).max())) + start
        seed = np.zeros((total, mats[0].shape[1]), np.float64)
        count = np.zeros(total, np.float64)
        for m, off, rc in zip(mats, offsets, revcomp):
            m = reverse_complement(m) if rc else m
            lo = start + int(off)
            seed[lo:lo + len(m)] += np.asarray(m, np.float64)
            count[lo:lo + len(m)] += 1
        if norm == 'mean':
            seed = seed / count[:, None]
    else:
        seed = np.asarray(mats[0], np.float64)
        count = np.ones(len(seed))
    if norm == 'max':
        seed = seed / count.max()
    elif norm != 'mean':
        raise ValueError(f"norm is 'max' or 'mean', not {norm!r}")
    if remove_low > 0:
        mass = np.abs(seed).sum(axis=1)
        kept = np.flatnonzero(mass / mass.max() > remove_low) if mass.max() > 0 else np.array([], int)
        if len(kept) and kept[-1] + 1 - kept[0] >= minlen:
            seed = seed[kept[0]:kept[-1] + 1]
        else:
            seed = np.zeros_like(seed)
    return seed
