"""
The marginalization store on disk: one npz per experiment, conventions once in store.json.

    <store>/store.json                      tracks, model members, prediction space, backgrounds
    <store>/design.json                     the motifs and pairs it was made for
    <store>/backgrounds/sequences.npz       (n, 4, L) one-hot backgrounds
    <store>/backgrounds/sequence_metadata.csv   type and origin of each background row
    <store>/pair_spacing/<kind>__<anchor>__<partner>.npz
    <store>/pair_offset_matrix/<kind>__...npz

Each geometry has a reader that returns the same five quantities, every one at the position its motifs
hold in the combined construct: `pair` (both motifs), `first` (the anchor alone), `second` (the partner
alone), `baseline` (nothing inserted), `additive` = first + second - baseline and `cooperativity` =
pair - additive.

Every prediction array is `perbin_by_fold`, (member, *grid, background, track, bin), in the
model's output space. Reductions (tracks, bins, members, real space) happen at read time in
float64, because a cooperativity effect is a difference of similar magnitudes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

KINDS = {
    'pairwise': ('anchor', 'partner'), 'anchor_single': ('anchor', 'partner'), 'partner_single': ('partner',),
    'pairwise_2d': ('anchor', 'partner'), 'anchor_only': ('anchor',), 'partner_only': ('partner',),
}
SUBDIR = {'pairwise': 'pair_spacing', 'anchor_single': 'pair_spacing', 'partner_single': 'pair_spacing',
          'pairwise_2d': 'pair_offset_matrix', 'anchor_only': 'pair_offset_matrix',
          'partner_only': 'pair_offset_matrix'}

#: output space -> inverse transform to real signal
TO_REAL = {'log1p': np.expm1, 'log2p1': lambda x: np.exp2(x) - 1.0, 'logit': lambda x: 1.0 / (1.0 + np.exp(-x)),
           'identity': lambda x: x}


def stem(kind: str, anchor: Optional[str] = None, partner: Optional[str] = None) -> str:
    """
    File stem of an experiment. partner_single is laid out for the length of the anchor it pairs
    with, so it is shared by every anchor of that length: its anchor slot carries a length tag
    'len<n>' that is appended to the name ('partner_single__AP1__len9').
    """
    got = {'anchor': anchor, 'partner': partner}
    missing = [k for k in KINDS[kind] if got[k] is None]
    if missing:
        raise ValueError(f'{kind} needs {", ".join(KINDS[kind])}; missing {", ".join(missing)}')
    parts = [kind] + [got[k] for k in KINDS[kind]]
    if kind == 'partner_single' and anchor and anchor.startswith('len'):
        parts.append(anchor)
    return '__'.join(parts)


def length_tag(n: int) -> str:
    return f'len{int(n)}'


class Store:
    def __init__(self, path):
        self.path = Path(path)
        f = self.path / 'store.json'
        self.meta = json.loads(f.read_text()) if f.exists() else {}
        space = str(self.meta.get('prediction_space', 'identity')).split()[0].rstrip(';,')
        self.space = space if space in TO_REAL else 'identity'
        ro = self.meta.get('readout', {})
        self.default_tracks = ro.get('tracks') or self.meta.get('tracks')
        self.default_bins = slice(*ro['bins']) if 'bins' in ro else slice(None)

    # -- files ---------------------------------------------------------------------------------
    def file(self, kind, anchor=None, partner=None) -> Path:
        return self.path / SUBDIR[kind] / f'{stem(kind, anchor, partner)}.npz'

    def have(self, kind, anchor=None, partner=None) -> bool:
        return self.file(kind, anchor, partner).exists()

    def load(self, kind, anchor=None, partner=None) -> dict:
        d = np.load(self.file(kind, anchor, partner), allow_pickle=True)
        out = {k: d[k] for k in d.files}
        out.setdefault('tracks', np.array(self.meta.get('tracks', [])))
        return out

    def experiments(self) -> pd.DataFrame:
        """What is on disk, from the file names."""
        rows = []
        for sub in sorted(set(SUBDIR.values())):
            for f in sorted((self.path / sub).glob('*__*.npz')):
                kind, *names = f.stem.split('__')
                if kind in KINDS:
                    rows.append({'geometry': sub, 'kind': kind, **dict(zip(KINDS[kind], names)),
                                 'file': str(f.relative_to(self.path))})
        return pd.DataFrame(rows)

    # -- reading -------------------------------------------------------------------------------
    def _reduce(self, perbin, file_tracks, tracks, bins, real_space):
        tracks = tracks or self.default_tracks
        bins = self.default_bins if bins is None else bins
        idx = [list(map(str, file_tracks)).index(t) for t in tracks]
        x = perbin[..., idx, bins].astype(np.float64)
        if real_space:
            x = TO_REAL[self.space](x)
        return x.sum(-1).mean(0)

    def readout(self, kind, anchor=None, partner=None, tracks=None, bins=None, real_space=False):
        """(*grid, n_background, track): tracks picked, bins summed, model members averaged."""
        d = self.load(kind, anchor, partner)
        return self._reduce(d['perbin_by_fold'], d['tracks'], tracks, bins, real_space)

    def background(self, tracks=None, bins=None, real_space=False):
        """The backgrounds with nothing inserted, (n_background, track)."""
        d = np.load(self.path / 'pair_spacing' / 'background.npz', allow_pickle=True)
        return self._reduce(d['perbin_by_fold'], d['tracks'], tracks, bins, real_space)

    def backgrounds_table(self) -> pd.DataFrame:
        m = pd.read_csv(self.path / 'backgrounds' / 'sequence_metadata.csv')
        rows = self.meta.get('background_rows')
        return m.iloc[rows].reset_index(drop=True) if rows else m

    def bg_mask(self, kind: Optional[str] = None) -> np.ndarray:
        """Boolean mask over prediction rows by background type; default the figure set."""
        kind = kind or self.meta.get('figure_background')
        t = self.backgrounds_table()
        return np.ones(len(t), bool) if kind is None else (t['type'] == kind).to_numpy()

    # -- cooperativity -------------------------------------------------------------------------
    def components(self, anchor, partner, tracks=None, bins=None, real_space=False, step=None, bg=None):
        """pair, anchor alone and partner alone where they sit in the pair, and background; (D, n_bg, T)."""
        kw = dict(tracks=tracks, bins=bins, real_space=real_space)
        f = self.load('pairwise', anchor, partner)
        dist = f['distances']
        keep = np.arange(len(dist)) if step in (None, 1) else np.where(dist % step == 0)[0]
        pick = (lambda a: a[keep]) if bg is None else (lambda a: a[keep][:, bg])
        tag = length_tag(len(str(f['anchor']))) if 'anchor' in f and str(f['anchor']) else None
        comp = {'pair': pick(self._reduce(f['perbin_by_fold'], f['tracks'], tracks, bins, real_space)),
                'anchor': pick(self.readout('anchor_single', anchor, partner, **kw)),
                'partner': pick(self.readout('partner_single', tag, partner, **kw)),
                'background': self.background(**kw)[slice(None) if bg is None else bg]}
        return dist[keep], comp

    def cooperativity(self, anchor, partner, **kw):
        """pair - anchor alone - partner alone + background; 0 additive, > 0 super-additive."""
        dist, c = self.components(anchor, partner, **kw)
        return dist, c['pair'] - c['anchor'] - c['partner'] + c['background'][None]

    def cooperativity_matrix(self, anchor, partner, tracks=None, bins=None, real_space=False):
        """2D scan, (X, Y, n_bg, T): pair - anchor at X - partner at Y + background."""
        off, t = self.matrix_terms(anchor, partner, tracks=tracks, bins=bins, real_space=real_space)
        return off, t['cooperativity']

    # -- the five quantities, per geometry -------------------------------------------------------
    @staticmethod
    def _five(pair, first, second, baseline, bg=None, axis=-2) -> dict:
        """pair, first, second and baseline broadcast to one shape, plus additive and cooperativity;
        bg masks the background axis (second to last)."""
        first, second, baseline = (np.broadcast_to(x, pair.shape) for x in (first, second, baseline))
        out = {'pair': pair, 'first': first, 'second': second, 'baseline': baseline,
               'additive': first + second - baseline}
        out['cooperativity'] = pair - out['additive']
        if bg is not None:
            out = {k: np.compress(bg, v, axis=axis) for k, v in out.items()}
        return out

    def terms(self, anchor, partner, tracks=None, bins=None, real_space=False, step=None, bg=None):
        """pair_spacing: spacings and the five quantities, each (D, n_bg, track)."""
        dist, c = self.components(anchor, partner, tracks=tracks, bins=bins, real_space=real_space, step=step)
        return dist, self._five(c['pair'], c['anchor'], c['partner'], c['background'][None], bg)

    def has_terms(self, anchor, partner) -> bool:
        """True when the spacing scan of this pair and both of its singles are on disk."""
        f = self.file('pairwise', anchor, partner)
        if not f.exists():
            return False
        la = len(str(np.load(f, allow_pickle=True)['anchor']))
        return self.have('anchor_single', anchor, partner) and self.have('partner_single', length_tag(la), partner)

    def has_matrix(self, anchor, partner) -> bool:
        """True when the 2D scan of this pair and both of its singles are on disk."""
        return all(self.have(*k) for k in [('pairwise_2d', anchor, partner), ('anchor_only', anchor, None),
                                           ('partner_only', None, partner)])

    def matrix_terms(self, anchor, partner, tracks=None, bins=None, real_space=False, bg=None):
        """pair_offset_matrix: offsets and the five quantities, each (X, Y, n_bg, track), X the anchor's offset."""
        kw = dict(tracks=tracks, bins=bins, real_space=real_space)
        f = self.load('pairwise_2d', anchor, partner)
        pair = self._reduce(f['perbin_by_fold'], f['tracks'], tracks, bins, real_space)
        a, p, b = self.readout('anchor_only', anchor, None, **kw), self.readout('partner_only', None, partner, **kw), \
            self.background(**kw)
        return f['scan_offsets'], self._five(pair, a[:, None], p[None, :], b[None, None], bg)
