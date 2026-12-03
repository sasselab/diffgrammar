"""
Contrast-level readouts of the store: cooperativity and single-motif effects averaged over the
tracks of each condition, with the B - A difference taken per background (paired), so its error
reflects the background-to-background spread of the difference itself.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .store import Store


def _mean_sem(x: np.ndarray):
    """(D, n_bg) -> mean and SEM over backgrounds."""
    n = np.sum(np.isfinite(x), axis=1)
    return np.nanmean(x, axis=1), np.nanstd(x, axis=1, ddof=1) / np.sqrt(np.maximum(n, 1))


def contrast_cooperativity(store: Store, anchor: str, partner: str, tracks_a: Sequence[str],
                           tracks_b: Sequence[str], bg: Optional[np.ndarray] = None, real_space: bool = False,
                           bins=None, labels=('A', 'B')) -> pd.DataFrame:
    """
    Per spacing: cooperativity averaged over the tracks of A and of B (mean and SEM over
    backgrounds), and the paired difference B - A.
    """
    kw = dict(bg=bg, real_space=real_space, bins=bins)
    dist, ca = store.cooperativity(anchor, partner, tracks=list(tracks_a), **kw)
    _, cb = store.cooperativity(anchor, partner, tracks=list(tracks_b), **kw)
    ga, gb = np.nanmean(ca, axis=2), np.nanmean(cb, axis=2)
    la, lb = labels
    out = {'spacing': dist}
    for name, g in ((la, ga), (lb, gb), (f'{lb} - {la}', gb - ga)):
        out[name], out[f'{name} sem'] = _mean_sem(g)
    return pd.DataFrame(out).dropna(subset=[la])


def single_effects(store: Store, anchor: str, partner: str, tracks: Sequence[str],
                   bg: Optional[np.ndarray] = None, real_space: bool = False, bins=None) -> pd.DataFrame:
    """Per spacing: anchor alone, partner alone, pair and their additive sum, each minus background."""
    dist, c = store.components(anchor, partner, tracks=list(tracks), bg=bg, real_space=real_space, bins=bins)
    b = c['background'][None]
    eff = {k: np.nanmean(np.nanmean(c[k] - b, axis=2), axis=1) for k in ('anchor', 'partner', 'pair')}
    df = pd.DataFrame({'spacing': dist, 'anchor alone': eff['anchor'], 'partner alone': eff['partner'],
                       'pair': eff['pair']})
    df['additive'] = df['anchor alone'] + df['partner alone']
    df['cooperativity'] = df['pair'] - df['additive']
    return df.dropna()


def by_condition(terms: dict, tracks: Sequence[str], contrasts: Sequence, diff: bool = False):
    """
    The track axis (last) of every array in `terms` reduced to condition columns: for each contrast the
    mean over its A tracks and over its B tracks, or with diff=True the B - A difference, taken within each
    background so its spread is paired. `tracks` names the last axis; contrasts carry name, a, b, label_a
    and label_b (diffgrammar.Contrast). Returns the reduced dict and the columns as (contrast, label). A single
    contrast (B alone) gives its B column, and nothing with diff=True.
    """
    idx = {t: i for i, t in enumerate(tracks)}
    cols, labels = [], []
    for c in contrasts:
        ia, ib = [idx[t] for t in c.a], [idx[t] for t in c.b]
        if not ia:
            if not diff:
                cols.append((ib, None))
                labels.append((c.name, c.label_b))
            continue
        if diff:
            cols.append((ia, ib))
            labels.append((c.name, f'{c.label_b} − {c.label_a}'))
        else:
            cols += [(ia, None), (ib, None)]
            labels += [(c.name, c.label_a), (c.name, c.label_b)]

    def reduce(x):
        x = np.asarray(x, np.float64)
        out = [x[..., i].mean(-1) if j is None else x[..., j].mean(-1) - x[..., i].mean(-1) for i, j in cols]
        return np.stack(out, -1) if out else np.zeros(x.shape[:-1] + (0,))
    return {k: reduce(v) for k, v in terms.items()}, labels


def contrast_tracks(contrasts: Sequence) -> list:
    """Every track the contrasts use, each once, in order."""
    return list(dict.fromkeys(t for c in contrasts for t in list(c.a) + list(c.b)))
