"""
Contrasts: turn per-track attributions of a region into the records seqlets are called on.

A contrast compares condition B with condition A, each a group of model output tracks (one
track per condition in a two-genotype model, several cell types per group in an atlas model).
Integrated gradients is linear in the output, so the attribution of a group mean is the mean
of the track attributions, and the contrast attribution is

    hyp_B-A  = mean_B(hyp) - mean_A(hyp)          (L, 4) hypothetical
    contrib  = hyp_B-A . onehot                   (L,)   sums to dF(x) - dF(reference)

Seqlets are called on up to three tracks of a region under a contrast (TRACKS): 'a', the mean A
attribution; 'b', the mean B attribution; and 'diff', their difference. A motif active in both
conditions and equal between them has a near-zero differential and is found on the condition
tracks only; a differential motif is found on 'diff'. One record per (region, contrast, track),
told apart by its `track`, and the cluster step merges the seqlets of one site across tracks.

The budget that sets the seqlet threshold is |dF(x) - dF(reference)| of the record's own track:
for 'diff' either the model's stored prediction (exact, when the adapter has one for the contrast)
or completeness, the sum of the contributions (equal up to the integration error of IG, typically
below a few percent); for a condition track always completeness, the sum of its own
contributions, since adapters store budgets per contrast only. A condition's budget is that
condition's whole predicted signal, the contrast's the difference between two of them, so with one
`pct` the absolute cut on a condition track is much higher than on 'diff'; thresholds.csv records
each record's cut and `diffgrammar seqlets` prints the per-track counts and median cut. A condition
track with almost no signal has a near-zero cut and yields noise, so contrast_records gates the
condition tracks on their budgets (diffgrammar.calibrate derives the floor from the run itself).

A contrast without A (`single`) is a single-track run: no comparison, the attributions of B alone. Each
region then gives one record, on 'b', whose contributions sum to F_b(x) - F_b(reference); a seqlet's sign
says whether the motif raises (+1) or lowers (-1) B's signal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np

from .seqlets import contributions_from_attributions

#: the tracks of a region under a contrast that seqlets can be called on, and the default order
TRACKS = ('a', 'b', 'diff')


@dataclass
class Contrast:
    """B minus A over groups of track names. Labels are what figures call the two conditions."""
    name: str
    a: List[str]
    b: List[str]
    label_a: str = 'A'
    label_b: str = 'B'

    def __post_init__(self):
        if set(self.a) & set(self.b):
            raise ValueError(f'contrast {self.name}: tracks in both groups: {set(self.a) & set(self.b)}')
        if not self.b:
            raise ValueError(f'contrast {self.name}: condition B needs at least one track')

    @property
    def single(self) -> bool:
        """One condition and no comparison: a single-track run on B's attributions alone (no A tracks)."""
        return not self.a

    @classmethod
    def from_config(cls, name: str, cfg: dict, tracks: Optional[Sequence[str]] = None) -> 'Contrast':
        """
        cfg holds a / b as explicit track lists, or a_prefixes / b_prefixes resolved against
        `tracks`, plus optional label_a / label_b. Without a and a_prefixes the contrast is single (B alone).
        """
        def group(side):
            if side in cfg:
                return list(cfg[side])
            pre = tuple(cfg.get(f'{side}_prefixes', ()))
            if side == 'a' and not pre:
                return []
            if not pre or tracks is None:
                raise ValueError(f'contrast {name}: give {side} or {side}_prefixes with known tracks')
            return [t for t in tracks if t.startswith(pre)]
        return cls(name, group('a'), group('b'), cfg.get('label_a', 'A'), cfg.get('label_b', 'B'))


@dataclass
class RegionAttributions:
    """
    One region as an adapter delivers it.

    region       : unique id, conventionally 'chrom:start-end' of the model input window
    set_name     : the region set or class it belongs to
    onehot       : (L, 4) input sequence
    hypothetical : track name -> (L, 4) hypothetical attributions (mean over bases subtracted)
    budgets      : contrast name -> signed dF(x) - dF(reference), when the adapter knows it
    info         : anything else worth carrying into the record (target bin, fold, ...)
    """
    region: str
    set_name: str
    onehot: np.ndarray
    hypothetical: Dict[str, np.ndarray]
    budgets: Dict[str, float] = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def record_id(set_name: str, contrast: str, region: str, track: str = 'diff') -> str:
    return f'{set_name}||{contrast}||{track}||{region}'


def check_tracks(tracks: Sequence[str]) -> List[str]:
    """The track names as a list, in the order given; a ValueError names anything that is not one of TRACKS."""
    tracks = [tracks] if isinstance(tracks, str) else list(tracks)
    bad = [t for t in tracks if t not in TRACKS]
    if bad or not tracks:
        raise ValueError(f'tracks are any of {list(TRACKS)}, not {bad or tracks}')
    return tracks


def contrast_records(r: RegionAttributions, c: Contrast, budget: str = 'auto',
                     tracks: Sequence[str] = TRACKS, min_track_budget_frac: float = 0.0,
                     min_track_budget: float = 0.0, min_budget: float = 0.0) -> List[dict]:
    """
    The seqlet-calling records of one region under one contrast, one per track of `tracks` ('a', 'b',
    'diff'), in that order; [] when a track of the contrast is missing from the region.

    budget: 'stored' uses r.budgets for 'diff' and skips the region when it has none for the contrast
    (so a rerun covers exactly the regions of the run the budgets came from, on every track);
    'completeness' the sum of each record's own contributions; 'auto' stored when available, else
    completeness. A condition track has no stored budget, so its source is completeness whatever the
    mode; `budget_source` says which was used, record by record.

    Three gates on the condition budgets (|completeness| of each condition's own track), all off at 0
    (see diffgrammar.calibrate for the values a run derives from its own budgets):
    min_budget leaves the region out ([]) when its stronger condition budget is below it, the guard
    for regions that arrive without a selection; min_track_budget drops the weaker condition record
    when its budget is below it, and min_track_budget_frac when it is below that fraction of the
    stronger one. pct is a share of each record's own budget, so on a track with almost no signal
    the absolute cut is near zero and the seqlets are noise. The stronger condition track, the
    region's own signal, and the 'diff' track are never dropped (whether the region has signal at
    all is decided by the selection or min_budget).

    Every record carries `attributions` (the (L, 4) hypothetical matrix of its track, the CWM source),
    `contributions` (its (L,) per-position contribution), `onehot`, and `pred` (its budget), with
    `signed_budget`, `budget_source`, `sum_contributions` and `condition_budgets` (the region's two
    condition budgets, {'a': ..., 'b': ...}, whichever tracks are asked for). The 'diff' record also carries
    `polarity`, the contributions of the mean of A and B, which the seqlet step uses to orient
    differential seqlets (seqlets.call_seqlets) and to give each its mot_max_a / mot_max_b; a
    condition record has neither, its sign being simply that of its own contribution.
    """
    tracks = check_tracks(tracks)
    if any(t not in r.hypothetical for t in c.a + c.b):
        return []
    if budget == 'stored' and c.name not in r.budgets:
        return []
    if budget not in ('stored', 'auto', 'completeness'):
        raise ValueError(f'unknown budget mode {budget!r}')
    if c.single:
        return _single_record(r, c, budget, min_budget)
    mean_a = np.mean([np.asarray(r.hypothetical[t], np.float64) for t in c.a], axis=0)
    mean_b = np.mean([np.asarray(r.hypothetical[t], np.float64) for t in c.b], axis=0)
    hyps = {'a': mean_a, 'b': mean_b, 'diff': mean_b - mean_a}
    contribs = {t: contributions_from_attributions(hyps[t], r.onehot) for t in ('a', 'b')}
    cond = {t: abs(float(contribs[t].sum())) for t in ('a', 'b')}
    if max(cond.values()) < min_budget:
        return []
    strongest = max(cond.values())
    floor = max(min_track_budget, min_track_budget_frac * strongest)
    if floor > 0:                    # the gate decides the weaker condition track; the stronger one is the region's signal
        tracks = [t for t in tracks if t == 'diff' or cond[t] == strongest or cond[t] >= floor]
    out = []
    for track in tracks:
        hyp = hyps[track]
        contrib = contribs[track] if track in contribs else contributions_from_attributions(hyp, r.onehot)
        completeness = float(contrib.sum())
        if track == 'diff' and budget != 'completeness' and c.name in r.budgets:
            signed, source = float(r.budgets[c.name]), 'stored'
        else:
            signed, source = completeness, 'completeness'
        rec = {
            'record': record_id(r.set_name, c.name, r.region, track),
            'set_name': r.set_name, 'contrast': c.name, 'track': track, 'coord': r.region,
            'attributions': hyp, 'contributions': contrib, 'onehot': r.onehot,
            'pred': abs(signed), 'baseline': 0.0,
            'signed_budget': signed, 'budget_source': source, 'sum_contributions': completeness,
            'condition_budgets': dict(cond),
            **r.info,
        }
        if track == 'diff':
            rec['polarity'] = contributions_from_attributions(0.5 * (mean_a + mean_b), r.onehot)
        out.append(rec)
    return out


def _single_record(r: RegionAttributions, c: Contrast, budget: str, min_budget: float) -> List[dict]:
    """The one record of a region under a single contrast: B's own attribution, on track 'b', whatever was asked."""
    mean_b = np.mean([np.asarray(r.hypothetical[t], np.float64) for t in c.b], axis=0)
    contrib = contributions_from_attributions(mean_b, r.onehot)
    completeness = float(contrib.sum())
    if abs(completeness) < min_budget:
        return []
    if budget != 'completeness' and c.name in r.budgets:
        signed, source = float(r.budgets[c.name]), 'stored'
    else:
        signed, source = completeness, 'completeness'
    return [{'record': record_id(r.set_name, c.name, r.region, 'b'), 'set_name': r.set_name, 'contrast': c.name,
             'track': 'b', 'coord': r.region, 'attributions': mean_b, 'contributions': contrib, 'onehot': r.onehot,
             'pred': abs(signed), 'baseline': 0.0, 'signed_budget': signed, 'budget_source': source,
             'sum_contributions': completeness, 'condition_budgets': {'b': abs(completeness)}, **r.info}]


def contrast_record(r: RegionAttributions, c: Contrast, budget: str = 'auto', track: str = 'diff') -> Optional[dict]:
    """The record of one region under one contrast on one track (see contrast_records), or None when a track is missing.
    A single contrast has one record, on 'b', whichever track is asked for."""
    recs = contrast_records(r, c, budget, [track])
    return recs[0] if recs else None


def iter_records(regions: Iterable[RegionAttributions], contrasts: Sequence[Contrast],
                 budget: str = 'auto', tracks: Sequence[str] = TRACKS, min_track_budget_frac: float = 0.0,
                 min_track_budget: float = 0.0, min_budget: float = 0.0) -> Iterator[dict]:
    """Every record of every region: per region, per contrast, per track of `tracks` (contrast_records, with its gates)."""
    tracks = check_tracks(tracks)
    for r in regions:
        for c in contrasts:
            yield from contrast_records(r, c, budget, tracks, min_track_budget_frac, min_track_budget, min_budget)
