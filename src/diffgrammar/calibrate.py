"""
Seqlet thresholds calibrated on the run's own budgets.

`[seqlets] pct`, the cut as a share of each record's budget, and `[seqlets] min_track_budget`, the budget
below which a region's weaker condition track is not called on, are each a number or "auto". The seqlets step
first surveys the run (`survey`: one row per record with its budget, its largest contribution and the region's
two condition budgets, no seqlet called yet; a pass over the attributions of its own), then `resolve` turns
"auto" into numbers:

    pct = "auto"                the largest share at which `coverage` (default 0.95) of the regions still have
                                a position above the cut on the differential: the (1 - coverage) quantile of
                                max|contribution| / budget over the 'diff' records. A position above the cut
                                is the precondition for a seqlet, not a seqlet (that also takes min_size
                                positions in a run), so fewer regions yield one. One share for every record
                                and every set, so the sets of a run are compared at one cut; a flat
                                differential (a long window, a designed insert) gets a smaller share than a
                                peaked one, where a share tuned by hand on one run would not carry over.
    min_track_budget = "auto"   the `floor_percentile`-th (default 5) percentile of the regions' stronger
                                condition budget: a region's weaker condition track is called on only where
                                it carries at least as much budget as the weakest admitted regions' stronger
                                tracks do, that is, where it alone would have qualified the region as one
                                with signal. pct is a share of each record's own budget, so on a track with
                                almost no signal the absolute cut is near zero and its seqlets are noise,
                                and their CWMs, peak normalized, would shape the motifs as much as real
                                ones. The stronger condition track is always called on (of the tracks asked
                                for), as the region's own signal, and so is 'diff', what the downstream reads: whether a region has
                                signal at all is the selection's question (the attribute step, or
                                min_budget), and by construction floor_percentile percent of the regions
                                have even their stronger track under the floor.
    min_budget                  a number, 0 = off: a region whose stronger condition budget is below it is
                                left out. The attribute step's selection admits only regions with signal;
                                attributions from an adapter arrive unselected, so this is their guard, and
                                budgets.csv (the survey) gives the scale to set it by.
    min_track_budget_frac       a number, 0 = off: the same gate as min_track_budget, as a share of the
                                region's stronger condition budget; where both are set the higher floor holds.

Both automatic values are percentiles of the run's own distributions, so they carry over between models and
units; the free numbers are the coverage and the percentile, not a cut in model units. Each comes with a
distribution-free 95% interval (`quantile_interval`): the quantile of a small run rests on a few records (pct on
n x (1 - coverage) of them), and the interval says how far another draw of regions of the same kind could move it.
The resolved values go to <out_dir>/seqlet_settings.json (`write_settings`). `apply_settings` puts them into a
config in place of "auto" wherever a later step or the viewer needs the number and records what it put there, so
the seqlets step calibrates again whenever it runs (`requested`) unless the number was changed since.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from .contrast import Contrast, RegionAttributions, TRACKS, check_tracks, contrast_records

#: the resolved thresholds of a run, beside its seqlets
SETTINGS = 'seqlet_settings.json'
#: the survey of a run, one row per record
BUDGETS = 'budgets.csv'
#: the [seqlets] keys that take "auto"
AUTO_KEYS = ('pct', 'min_track_budget')
#: where apply_settings records the numbers it put in place of "auto"
RESOLVED = '_resolved'
#: one region under one contrast
REGION = ['contrast', 'set_name', 'coord']
#: below this many records in the tail a quantile is set by a handful of regions, and the step says so
FEW_TAIL = 30


def is_auto(value) -> bool:
    """Whether a [seqlets] value asks for calibration; any other string is an error."""
    if isinstance(value, str):
        if value != 'auto':
            raise ValueError(f'a [seqlets] threshold is a number or "auto", not {value!r}')
        return True
    return False


def requested(seqlets_cfg: dict) -> dict:
    """The [seqlets] section as the config asks for it now: "auto" wherever the number in place is still the one
    apply_settings put there; a value changed since then is the new request."""
    resolved = seqlets_cfg.get(RESOLVED, {})
    return {k: 'auto' if k in resolved and v == resolved[k] else v for k, v in seqlets_cfg.items() if k != RESOLVED}


def check(seqlets_cfg: dict) -> dict:
    """The calibration settings of a [seqlets] section (as requested), validated before any attribution is read:
    coverage, floor_percentile, min_budget and min_track_budget_frac as numbers; pct and min_track_budget are each a
    number or "auto" (is_auto raises on any other string)."""
    out = {'coverage': float(seqlets_cfg.get('coverage', 0.95)),
           'floor_percentile': float(seqlets_cfg.get('floor_percentile', 5)),
           'min_budget': float(seqlets_cfg.get('min_budget') or 0),
           'min_track_budget_frac': float(seqlets_cfg.get('min_track_budget_frac') or 0)}
    if not 0 < out['coverage'] <= 1:
        raise ValueError(f"[seqlets] coverage is a share of the regions in (0, 1], not {out['coverage']}")
    if not 0 <= out['floor_percentile'] <= 100:
        raise ValueError(f"[seqlets] floor_percentile is a percentile in [0, 100], not {out['floor_percentile']}")
    for k in AUTO_KEYS:
        is_auto(seqlets_cfg.get(k, 'auto'))
    return out


def quantile_interval(values, q: float, level: float = 0.95):
    """
    A distribution-free `level` interval for the q-quantile of the population `values` were drawn from: the order
    statistics X_(r) and X_(s) with r the lower and s - 1 the upper (1 - level) / 2 bound of a Binomial(n, q) count,
    so that P(X_(r) <= quantile <= X_(s)) >= level whatever the distribution. An end the sample is too small to
    bound is infinite: the lower one below records_to_bound(q, level) values (72 for q = 0.05). (nan, nan) for no
    values.
    """
    from scipy.stats import binom
    x = np.sort(np.asarray(values, float))
    n = len(x)
    if n == 0:
        return float('nan'), float('nan')
    a = (1 - level) / 2
    r, s = int(binom.ppf(a, n, q)), int(binom.ppf(1 - a, n, q)) + 1
    return (float(x[r - 1]) if r >= 1 else -np.inf), (float(x[s - 1]) if s <= n else np.inf)


def records_to_bound(q: float, level: float = 0.95) -> float:
    """The fewest values whose quantile_interval for the q-quantile has a lower end: (1 - q)^n below (1 - level) / 2."""
    if q <= 0:
        return np.inf
    if q >= 1:
        return 1
    return float(np.floor(np.log((1 - level) / 2) / np.log(1 - q)) + 1)


def _ends(lo: float, hi: float) -> list:
    """An interval as JSON can hold it: None for an end the sample could not bound."""
    return [v if np.isfinite(v) else None for v in (lo, hi)]


def survey(regions: Iterable[RegionAttributions], contrasts: Sequence[Contrast], budget: str = 'auto',
           tracks: Sequence[str] = TRACKS) -> pd.DataFrame:
    """
    Every record of every region (contrast_records, no gate) as one row: record (the id thresholds.csv uses), set_name,
    contrast, coord, track, budget, signed_budget, budget_source, max_abs (its largest |contribution|), max_share
    (max_abs / budget, the largest pct at which the record still has a position above the cut; NaN at a zero budget),
    and budget_a / budget_b, the region's two condition budgets, whichever tracks are surveyed.
    """
    tracks = check_tracks(tracks)
    rows = []
    for r in regions:
        for c in contrasts:
            for rec in contrast_records(r, c, budget, tracks):
                contrib = np.asarray(rec['contributions'])
                cond = rec['condition_budgets']
                rows.append({'record': rec['record'], 'set_name': rec['set_name'], 'contrast': rec['contrast'],
                             'coord': rec['coord'], 'track': rec['track'], 'budget': float(rec['pred']),
                             'signed_budget': float(rec['signed_budget']), 'budget_source': rec['budget_source'],
                             'max_abs': float(np.abs(contrib).max()), 'budget_a': cond.get('a', np.nan),
                             'budget_b': cond.get('b', np.nan)})
    s = pd.DataFrame(rows, columns=['record', 'set_name', 'contrast', 'coord', 'track', 'budget', 'signed_budget',
                                    'budget_source', 'max_abs', 'budget_a', 'budget_b'])
    s['max_share'] = s['max_abs'] / s['budget'].where(s['budget'] > 0)
    return s


def strongest(s: pd.DataFrame) -> pd.Series:
    """The stronger condition budget per region (contrast, set_name, coord), from both conditions."""
    return s.groupby(REGION)[['budget_a', 'budget_b']].first().max(axis=1)


def resolve(seqlets_cfg: dict, s: pd.DataFrame) -> dict:
    """
    The thresholds of a run from its [seqlets] section (as requested, see `requested`) and its survey: pct and
    min_track_budget as numbers (the config's, or calibrated from the survey when "auto"), min_budget and
    min_track_budget_frac as given, with what they were resolved from: pct_requested, coverage, pct_calibrated_on
    ('diff', or 'condition tracks' when no diff track was surveyed; None for a number), min_track_budget_requested,
    floor_percentile, the counts n_regions and n_regions_admitted (those whose stronger condition budget reaches
    min_budget; the calibration reads the admitted regions only), and for each "auto" value the records it was taken
    over (n_pct_records, n_floor_regions), how many of them sit in its tail (pct_tail, floor_tail) and its
    distribution-free 95% interval (pct_interval, min_track_budget_interval; see quantile_interval; None for an end
    the records cannot bound).
    """
    out = check(seqlets_cfg)
    regions = strongest(s)
    admitted = regions[regions >= out['min_budget']]
    if len(regions) and not len(admitted):
        raise ValueError(f"[seqlets] min_budget {out['min_budget']:g} leaves out all {len(regions)} regions: their stronger "
                         f"condition budget is at most {regions.max():.4g} (median {regions.median():.4g}); lower it, or "
                         f"set 0 to turn it off")
    out['n_regions'], out['n_regions_admitted'] = int(len(regions)), int(len(admitted))
    s = s[s.set_index(REGION).index.isin(admitted.index)]

    pct = seqlets_cfg.get('pct', 'auto')
    out['pct_requested'], out['pct_calibrated_on'] = pct, None
    if is_auto(pct):
        diff = s['track'] == 'diff'
        out['pct_calibrated_on'] = 'diff' if diff.any() else 'condition tracks'
        shares = s.loc[diff if diff.any() else s.index, 'max_share'].dropna()
        if shares.empty:
            raise ValueError('pct = "auto" needs records with a positive budget to calibrate on')
        q = 1 - out['coverage']
        pct = float(np.quantile(shares, q))
        out.update(n_pct_records=int(len(shares)), pct_tail=float(len(shares) * q),
                   pct_interval=_ends(*quantile_interval(shares, q)))
    out['pct'] = float(pct)

    floor = seqlets_cfg.get('min_track_budget', 'auto')
    out['min_track_budget_requested'] = floor
    if is_auto(floor):
        q = out['floor_percentile'] / 100
        floor = float(np.quantile(admitted, q)) if len(admitted) else 0.0
        out.update(n_floor_regions=int(len(admitted)), floor_tail=float(len(admitted) * q),
                   min_track_budget_interval=_ends(*quantile_interval(admitted, q)))
    out['min_track_budget'] = float(floor)
    return out


def summary(s: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """
    What the resolved thresholds do to the survey, per set and track: regions, called (records that pass the gates:
    'diff' and the stronger condition track of an admitted region always, the weaker one where it reaches the floor),
    and above_cut (called records with a position above the cut, the precondition for a seqlet).
    """
    strongest_ = strongest(s)
    rows = []
    for (contrast, set_name, track), g in s.groupby(['contrast', 'set_name', 'track']):
        strong = strongest_.reindex(pd.MultiIndex.from_arrays([g[c] for c in REGION])).to_numpy()
        admitted = strong >= settings['min_budget']
        floor = np.maximum(settings['min_track_budget'], settings['min_track_budget_frac'] * strong)
        budget = g['budget'].to_numpy()
        called = admitted & ((track == 'diff') | (budget >= strong) | (budget >= floor))
        above = called & (g['max_share'].fillna(0).to_numpy() > settings['pct'])
        rows.append({'contrast': contrast, 'set_name': set_name, 'track': track, 'regions': len(g),
                     'called': int(called.sum()), 'above_cut': int(above.sum())})
    return pd.DataFrame(rows)


def write_settings(out_dir, settings: dict) -> Path:
    p = Path(out_dir) / SETTINGS
    p.write_text(json.dumps(settings, indent=1))
    return p


def read_settings(out_dir) -> Optional[dict]:
    p = Path(out_dir) / SETTINGS
    return json.loads(p.read_text()) if p.exists() else None


def apply_settings(cfg: dict) -> bool:
    """
    Put the numbers the seqlets step resolved (seqlet_settings.json in the run directory) into cfg['seqlets'] in
    place of "auto", and record them under RESOLVED (see `requested`). True when every "auto" now has its number,
    False when the run has no settings for it yet (the values stay "auto"); a config that asks for no "auto" is
    left alone and is True.
    """
    s = cfg['seqlets']
    req = requested(s)
    s.pop(RESOLVED, None)
    auto = [k for k in AUTO_KEYS if is_auto(req.get(k))]
    if not auto:
        return True
    saved = read_settings(cfg['run']['out_dir'])
    if saved is None or any(k not in saved for k in auto):
        for k in auto:
            s[k] = 'auto'
        return False
    s[RESOLVED] = {}
    for k in auto:
        s[k] = s[RESOLVED][k] = float(saved[k])
    return True


def needs_settings(cfg: dict) -> bool:
    """Whether the run's seqlets lack the settings its config asks for: pct is "auto" and the run directory has no
    seqlet_settings.json (the seqlets step did not finish, or called its seqlets before calibration)."""
    return is_auto(requested(cfg['seqlets']).get('pct')) and read_settings(cfg['run']['out_dir']) is None


def missing_message(cfg: dict, config: str = 'CONFIG') -> str:
    """What to do about a run that needs_settings: the steps that rebuild it, in order."""
    return (f'[seqlets] pct is "auto" and {cfg["run"]["out_dir"]} has no {SETTINGS}: the seqlets step did not finish '
            f'there, or called its seqlets before the cut was calibrated. Run diffgrammar seqlets {config} --force, then '
            f'cluster, families and report; or, for seqlets called before calibration, write the pct they were called '
            f'with into [seqlets] (cut / budget in thresholds.csv; the default was 0.05)')
