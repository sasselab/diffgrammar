"""
Seqlet detection on the contributions of a record.

A seqlet is a short window whose per-position contribution exceeds a fraction of the record's
attribution budget:

    cut = pct * budget,   budget = |dF(x) - dF(reference)|

where dF is the record's track: the predicted B - A difference on the 'diff' track, one condition's
prediction on the 'a' or 'b' track (contrast.contrast_records). Integrated gradients is complete,
so the contributions of a record sum to dF(x) - dF(reference) and the threshold means "this
position carries at least pct of the record's total". Records with a larger budget get a
proportionally higher absolute bar, so a condition track, whose budget is a whole predicted
signal, has a higher cut than the differential, whose budget is a difference of two.

Detection is sign-aware with smooth gap bridging (after find_motifs in drg_tools.motif_analysis
.find_motifs): runs split where the contribution sign flips, a below-threshold position only
counts as a gap when the local average is also below the cut, and runs longer than max_len are
split at their deepest internal valley instead of being discarded.

CWMs are the hypothetical attributions of the window divided by mot_max, the signed
contribution at the strongest position, so every CWM has peak magnitude 1 and repressive and
activating instances of one motif share an orientation for clustering. The sign is kept in the
`sign` column. On a 'diff' record the polarity correction (call_seqlets, apply_polarity) makes it
read +1 = the motif's effect is stronger in B, -1 = stronger in A; on a condition record it is
the raw sign of mot_max, +1 = the motif activates in that condition, -1 = it represses there.
`repressive` is true where the seqlet's contribution summed over its span is below zero, in the
mean of both conditions on 'diff', in the condition itself on 'a' or 'b'. mot_max_a / mot_max_b,
the decomposition of a differential seqlet into each condition's contribution, exist on 'diff'
records only.

The contribution of a seqlet is its CWM times the one-hot of its own sequence (the `seq` column):
only the bases actually present, each with its signed share of the contrast. Clustering compares
contributions by default (cluster.cwm) and logos always show them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .sequence import decode, one_hot

#: columns of older SCLC runs and their names here
LEGACY_COLUMNS = {'gene_name': 'record', 'assay': 'contrast'}

META_COLUMNS = ['record', 'pred', 'baseline', 'cut', 'start', 'end',
                'mot_max', 'mot_mean', 'mot_sum', 'mot_sum_norm', 'sign']


@dataclass
class SeqletCollection:
    """
    Detected seqlets: scalar metadata plus variable-length CWMs in one flat buffer.

    meta        : one row per seqlet (see META_COLUMNS, plus whatever the records carried, and seq,
                  the input sequence under the seqlet, when the records carried their one-hot)
    cwm_buffer  : (total_bp, 4) float32, all CWMs end to end
    cwm_offsets : (N + 1,) int32, CWM i is cwm_buffer[cwm_offsets[i]:cwm_offsets[i + 1]]
    """
    meta: pd.DataFrame
    cwm_buffer: np.ndarray
    cwm_offsets: np.ndarray

    def __len__(self) -> int:
        return len(self.meta)

    def get_cwm(self, i: int) -> np.ndarray:
        return self.cwm_buffer[self.cwm_offsets[i]:self.cwm_offsets[i + 1], :]

    def get_contribution(self, i: int) -> np.ndarray:
        """CWM i times the one-hot of its sequence: the contribution of the bases present (needs seq)."""
        return self.get_cwm(i) * one_hot(self.meta['seq'].iat[i])

    def contributions(self) -> 'SeqletCollection':
        """The same seqlets with every CWM replaced by its contribution (get_contribution); meta is shared."""
        onehot = one_hot(''.join(self.meta['seq']))
        if len(onehot) != len(self.cwm_buffer):
            raise ValueError('seq lengths do not match the CWMs')
        return SeqletCollection(meta=self.meta, cwm_buffer=self.cwm_buffer * onehot, cwm_offsets=self.cwm_offsets)

    def cwm_list(self) -> List[np.ndarray]:
        return [self.get_cwm(i) for i in range(len(self.meta))]

    def take(self, idx: Sequence[int]) -> 'SeqletCollection':
        """A new collection with the seqlets at idx, in that order."""
        idx = np.asarray(idx, dtype=np.int64)
        return from_cwms(self.meta.iloc[idx].reset_index(drop=True), [self.get_cwm(i) for i in idx])

    def save(self, path: str | Path) -> None:
        """Write meta.parquet and arrays.npz into the directory path."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.meta.to_parquet(path / 'meta.parquet')
        np.savez(path / 'arrays.npz', cwm_buffer=self.cwm_buffer, cwm_offsets=self.cwm_offsets)

    @classmethod
    def load(cls, path: str | Path) -> 'SeqletCollection':
        """Read a collection written by save(), including older SCLC runs (legacy column names)."""
        path = Path(path)
        meta = pd.read_parquet(path / 'meta.parquet').rename(columns=LEGACY_COLUMNS)
        arrs = np.load(path / 'arrays.npz')
        return cls(meta=meta, cwm_buffer=arrs['cwm_buffer'], cwm_offsets=arrs['cwm_offsets'])


def from_cwms(meta: pd.DataFrame, cwms: Sequence[np.ndarray]) -> SeqletCollection:
    """Bundle a metadata table and its CWMs (same order) into a collection."""
    offsets = np.zeros(len(cwms) + 1, dtype=np.int32)
    np.cumsum([len(c) for c in cwms], out=offsets[1:])
    buf = np.concatenate(cwms, axis=0).astype(np.float32) if len(cwms) else np.empty((0, 4), np.float32)
    return SeqletCollection(meta=meta.reset_index(drop=True), cwm_buffer=buf, cwm_offsets=offsets)


def attach_sequences(seqlets: SeqletCollection, sequence_of: Callable[[str], str]) -> SeqletCollection:
    """
    Adds the column seq to a collection called without it. sequence_of maps a region id (coord) to its
    model input sequence, such as an adapter's `sequence`; each region is read once.
    """
    meta = seqlets.meta
    seqs = {c: sequence_of(c) for c in meta['coord'].unique()}
    meta['seq'] = [seqs[c][int(s):int(e)] for c, s, e in zip(meta['coord'], meta['start'], meta['end'])]
    return seqlets


def reverse_complement_cwm(cwm: np.ndarray) -> np.ndarray:
    """Reverse complement of an (L, 4) matrix, columns A, C, G, T."""
    return cwm[::-1, :][:, [3, 2, 1, 0]]


def contributions_from_attributions(attributions: np.ndarray, onehot: np.ndarray) -> np.ndarray:
    """(L,) contribution per position: attribution times the one-hot input, summed over bases."""
    attributions = np.asarray(attributions, dtype=np.float64)
    onehot = np.asarray(onehot, dtype=np.float64)
    if onehot.shape[0] == 4 and onehot.shape != attributions.shape:
        onehot = onehot.T
    return (attributions * onehot).sum(axis=-1)


# -- detection --------------------------------------------------------------------------------
def _find_runs(contribs: np.ndarray, cut: float, max_gap: int = 1, min_size: int = 4,
               smooth_gap: bool = True) -> List[Tuple[int, int]]:
    """Sign-aware runs of |contribution| > cut with smooth gap bridging; half-open intervals."""
    aloc = np.abs(contribs) > cut
    sign = np.sign(contribs)
    lra = len(contribs)

    def _gap_call(i, msi, avgwindow=0):
        lo = max(0, i - avgwindow)
        hi = min(lra, i + avgwindow + 1)
        return msi * np.mean(contribs[lo:hi]) < cut

    runs: List[Tuple[int, int]] = []
    gap = max_gap + 1
    msi = 1
    potloc: List[int] = []
    i = 0
    while i < lra:
        if aloc[i]:
            if len(potloc) == 0:
                msi = sign[i]
            if sign[i] == msi:
                potloc.append(i)
                gap = 0
            elif _gap_call(i, msi, avgwindow=max_gap * int(smooth_gap)):
                gap += 1
                if gap > max_gap:
                    if len(potloc) >= min_size:
                        runs.append((potloc[0], potloc[-1] + 1))
                    if len(potloc) > 0:
                        i -= gap
                    gap = max_gap + 1
                    potloc = []
        elif _gap_call(i, msi, avgwindow=max_gap * int(smooth_gap)):
            gap += 1
            if gap > max_gap:
                if len(potloc) >= min_size:
                    runs.append((potloc[0], potloc[-1] + 1))
                if len(potloc) > 0:
                    i -= gap
                gap = max_gap + 1
                potloc = []
        i += 1
    if len(potloc) >= min_size:
        runs.append((potloc[0], potloc[-1] + 1))
    return runs


def _split_at_valleys(contribs: np.ndarray, start: int, end: int, max_len: int = 30,
                      min_size: int = 4, split_frac: float = 0.3) -> List[Tuple[int, int]]:
    """Split a run longer than max_len at its deepest valley (|c| < split_frac * peak), recursively."""
    length = end - start
    span = np.abs(contribs[start:end])
    peak = span.max()
    if peak == 0:
        return []
    if length <= max_len:
        return [(start, end)]
    valley_mask = span < split_frac * peak
    if not valley_mask.any():
        return [(start, end)]
    split_pos = int(np.argmin(np.where(valley_mask, span, np.inf)))
    left_end, right_start = start + split_pos, start + split_pos + 1
    result = []
    if left_end - start >= min_size:
        result.extend(_split_at_valleys(contribs, start, left_end, max_len, min_size, split_frac))
    if end - right_start >= min_size:
        result.extend(_split_at_valleys(contribs, right_start, end, max_len, min_size, split_frac))
    return result


KEEP = ('set_name', 'contrast', 'track', 'coord')     # record columns copied to every seqlet and threshold row


def record_seqlets(rec: dict, pct: float = 0.05, max_gap: int = 1, min_size: int = 4, max_len: int = 30,
                   smooth_gap: bool = True, max_seqlets_per_record: Optional[int] = None,
                   split_frac: float = 0.3, keep: Sequence[str] = KEEP):
    """The seqlet rows and CWMs of one record (see collect_seqlets); ([], []) when its budget is <= 0."""
    pred, baseline = float(rec['pred']), float(rec['baseline'])
    budget = pred - baseline
    if budget <= 0:
        return [], []
    cut = pct * budget
    contribs = np.asarray(rec['contributions'], dtype=np.float64)
    attrs = np.asarray(rec['attributions'], dtype=np.float64)

    final_runs = []
    for start, end in _find_runs(contribs, cut, max_gap=max_gap, min_size=min_size, smooth_gap=smooth_gap):
        if end - start <= max_len:
            final_runs.append((start, end))
        else:
            final_runs.extend(_split_at_valleys(contribs, start, end, max_len=max_len,
                                                min_size=min_size, split_frac=split_frac))
    rows, cwms = [], []
    extra = {k: rec[k] for k in keep if k in rec}
    onehot = rec.get('onehot')
    mean_ab = rec.get('polarity') if rec.get('track', 'diff') == 'diff' else None     # a decomposition of the differential
    for start, end in final_runs:
        span = contribs[start:end]
        mot_max = float(span[int(np.argmax(np.abs(span)))])
        if mot_max == 0:
            continue
        mot_sum = float(span.sum())
        row = {'record': rec['record'], 'pred': pred, 'baseline': baseline, 'cut': cut,
               'start': start, 'end': end, 'mot_max': mot_max, 'mot_mean': float(span.mean()),
               'mot_sum': mot_sum, 'mot_sum_norm': mot_sum / abs(mot_max),
               'sign': int(np.sign(mot_max)), **extra}
        if onehot is not None:
            row['seq'] = decode(onehot[start:end])
        if mean_ab is not None:      # each condition's own contribution: the mean of both -/+ half the difference
            for col, c in (('mot_max_a', mean_ab[start:end] - span / 2), ('mot_max_b', mean_ab[start:end] + span / 2)):
                row[col] = float(c[int(np.argmax(np.abs(c)))])
        rows.append(row)
        cwms.append(attrs[start:end, :] / mot_max)
    if max_seqlets_per_record is not None and len(rows) > max_seqlets_per_record:
        order = sorted(range(len(rows)), key=lambda i: abs(rows[i]['mot_max']), reverse=True)
        rows = [rows[i] for i in order[:max_seqlets_per_record]]
        cwms = [cwms[i] for i in order[:max_seqlets_per_record]]
    return rows, cwms


def collect_seqlets(records: Iterable[dict], pct: float = 0.05, max_gap: int = 1, min_size: int = 4,
                    max_len: int = 30, smooth_gap: bool = True,
                    max_seqlets_per_record: Optional[int] = None, split_frac: float = 0.3,
                    keep: Sequence[str] = KEEP) -> SeqletCollection:
    """
    Detect seqlets in every record.

    Each record is a dict with
        record        : str, unique id of the (region, contrast, track)
        contributions : (L,) contribution per position
        attributions  : (L, 4) hypothetical attributions, the CWM source
        pred, baseline: the budget is pred - baseline; records with budget <= 0 are skipped
    and optionally track ('a', 'b' or 'diff'; a record without one is a 'diff' record); onehot, the
    (L, 4) input, which gives every seqlet its seq; polarity, the (L,) contributions averaged over
    both conditions, which on a 'diff' record gives mot_max_a / mot_max_b, each condition's
    contribution at its own strongest position in the seqlet (signed, never flipped by the polarity
    correction); and the columns named in `keep`, which are copied to every row.

    max_seqlets_per_record keeps the strongest seqlets of a record by |mot_max|.
    """
    kw = dict(pct=pct, max_gap=max_gap, min_size=min_size, max_len=max_len, smooth_gap=smooth_gap,
              max_seqlets_per_record=max_seqlets_per_record, split_frac=split_frac, keep=keep)
    meta_rows, cwm_list = [], []
    for rec in records:
        rows, cwms = record_seqlets(rec, **kw)
        meta_rows.extend(rows)
        cwm_list.extend(cwms)
    return _bundle(meta_rows, cwm_list, keep)


def _bundle(meta_rows, cwm_list, keep):
    if not meta_rows:
        return SeqletCollection(meta=pd.DataFrame(columns=META_COLUMNS + list(keep)),
                                cwm_buffer=np.empty((0, 4), np.float32),
                                cwm_offsets=np.zeros(1, np.int32))
    return from_cwms(pd.DataFrame(meta_rows), cwm_list)


def call_seqlets(records: Iterable[dict], pct: float, polarity: bool = True, log_every: int = 0, log=print,
                 **kw):
    """
    Streaming seqlet calling: one record at a time, so attributions are never all in memory.
    With polarity, every seqlet gets `repressive`, and a 'diff' record's seqlets the polarity
    correction (as apply_polarity does) when the record has a 'polarity' array: a differential
    seqlet that represses in both conditions has its sign flipped, so +1 reads "stronger in B". A
    condition record's seqlets keep the raw sign of their contribution, and are repressive where that
    contribution, summed over the seqlet, is below zero. Returns (SeqletCollection, threshold table).
    """
    meta_rows, cwm_list, thr = [], [], []
    keep = kw.get('keep', KEEP)
    for k, rec in enumerate(records, 1):
        rows, cwms = record_seqlets(rec, pct=pct, **kw)
        if polarity and rows:
            diff = rec.get('track', 'diff') == 'diff'
            pol = rec.get('polarity') if diff else None
            for r in rows:
                if diff:
                    rep = pol is not None and pol[int(r['start']):int(r['end'])].sum() < 0
                    if rep:
                        for c in ('mot_sum_norm', 'mot_max', 'mot_sum'):
                            r[c] = -r[c]
                else:
                    rep = r['mot_sum'] < 0
                r['repressive'] = bool(rep)
                r['sign'] = int(np.sign(r['mot_max']))
        meta_rows.extend(rows)
        cwm_list.extend(cwms)
        c = np.asarray(rec['contributions'])
        budget = float(rec['pred']) - float(rec['baseline'])
        thr.append({'record': rec['record'], **{x: rec[x] for x in keep if x in rec},
                    'signed_budget': rec.get('signed_budget', budget), 'budget': budget,
                    'budget_source': rec.get('budget_source', ''), 'cut': pct * budget,
                    'sum_contributions': float(c.sum()), 'max_abs_contribution': float(np.abs(c).max()),
                    'n_above_cut': int((np.abs(c) > pct * budget).sum()), 'n_seqlets': len(rows)})
        if log_every and k % log_every == 0:
            log(f'  {k} records, {len(meta_rows)} seqlets')
    return _bundle(meta_rows, cwm_list, keep), pd.DataFrame(thr)


def apply_polarity(seqlets: SeqletCollection, polarity: dict) -> SeqletCollection:
    """
    Orient each differential seqlet by what the motif does, not by the sign of the difference.

    polarity maps record id -> (L,) contributions averaged over both conditions. A seqlet whose
    averaged contribution sums below zero is repressive in both conditions; its difference sign is
    flipped so that `sign` always reads +1 = |effect| stronger in B, -1 = stronger in A. The CWM is
    left as it is. Adds the column `repressive`. Seqlets of a condition track (`track` 'a' or 'b')
    are left alone: their sign is that of their own contribution.
    """
    meta = seqlets.meta
    repressive = np.zeros(len(meta), dtype=bool)
    tracks = meta['track'] if 'track' in meta else ['diff'] * len(meta)
    for i, (rec, s, e, t) in enumerate(zip(meta['record'], meta['start'], meta['end'], tracks)):
        ca = polarity.get(rec) if t == 'diff' else None
        if ca is not None:
            repressive[i] = ca[int(s):int(e)].sum() < 0
    meta['repressive'] = repressive
    for c in ('mot_sum_norm', 'mot_max', 'mot_sum'):
        meta[c] = np.where(repressive, -meta[c], meta[c])
    meta['sign'] = np.sign(meta['mot_max']).astype(int)
    return seqlets


def by_size(diff, mean):
    """
    B − A oriented as apply_polarity orients a seqlet: flipped where the mean of A and B is below zero (the sequence
    represses), so it is above zero where |B| > |A| and below where |A| > |B|, whatever the sign of either. A base or
    site that represses in both, more in A, has B − A > 0 and would otherwise read as acting in B. Works per base
    (arrays) or per site (sums over its span).
    """
    diff, mean = np.asarray(diff, np.float64), np.asarray(mean, np.float64)
    return np.where(mean < 0, -diff, diff)

