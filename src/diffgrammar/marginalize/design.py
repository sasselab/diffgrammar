"""
What to insert where: the motif library, the geometry of the model input, and the layouts.

A design holds two motif libraries, anchors and partners (IUPAC strings), and groups that say which
pairs to run in which geometry:

    pair_spacing           anchor then partner, the PAIR centred in the predicted window, at every
                           spacing of the grid (gap between the anchor's end and the partner's start)
    pair_offset_matrix     anchor right edge at centre - X, partner left edge at centre + Y, so the
                           GAP is centred, on a 2D grid of offsets

Each pair comes with each motif alone at the position it holds in the pair, so its cooperativity
can be read. `Design.from_pairs` builds a design from a list of pairs.

A degenerate position (N, R, ...) is filled per background row from a generator seeded by
(seed, motif string), so the pair, the anchor alone and the partner alone carry the same bases
in a given row and the cooperativity terms are exactly paired. The draw also depends on how
many rows are realised (each position draws all rows at once), so a run over a subset of a
store's backgrounds must realise the full count and index it (run.compute n_fill / fill_rows).
Mixing independently filled runs gave errors about 7 times the effect in an earlier store, which is
why this is a pure function.
"""
from __future__ import annotations

import json
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

IUPAC = {'A': 'A', 'C': 'C', 'G': 'G', 'T': 'T', 'N': 'ACGT', 'R': 'AG', 'Y': 'CT', 'S': 'GC',
         'W': 'AT', 'K': 'GT', 'M': 'AC', 'B': 'CGT', 'D': 'AGT', 'H': 'ACT', 'V': 'ACG'}
_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3}


def is_degenerate(seq: str) -> bool:
    return any(len(IUPAC[c]) > 1 for c in seq)


def _onehot(seq: str) -> np.ndarray:
    out = np.zeros((len(seq), 4), np.float32)
    for i, b in enumerate(seq):
        out[i, _IDX[b]] = 1.0
    return out


def realise(seq: str, n_bg: int, seed: int = 42):
    """
    (n_bg, L, 4) one-hot realisation of an IUPAC motif, one per background row, and the chosen
    bases at its degenerate positions (n_bg, n_degenerate) as indices into A, C, G, T.
    """
    deg = [j for j, c in enumerate(seq) if len(IUPAC[c]) > 1]
    base = _onehot(''.join(c if len(IUPAC[c]) == 1 else 'A' for c in seq))
    oh = np.broadcast_to(base, (n_bg,) + base.shape).copy()
    chosen = np.zeros((n_bg, len(deg)), np.uint8)
    if deg:
        rng = np.random.default_rng([seed, zlib.crc32(seq.encode())])
        for k, j in enumerate(deg):
            opts = IUPAC[seq[j]]
            pick = rng.integers(0, len(opts), n_bg)
            oh[:, j, :] = 0
            for b, o in enumerate(opts):
                oh[pick == b, j, _IDX[o]] = 1.0
            chosen[:, k] = [_IDX[opts[p]] for p in pick]
    return oh, chosen


@dataclass
class Geometry:
    """The model input: its length, the central window whose bins it predicts, and the grids."""
    seq_len: int = 2048
    window: int = 512
    spacings: List[int] = field(default_factory=lambda: list(range(0, 501)))
    offsets: List[int] = field(default_factory=lambda: list(range(0, 257, 8)))

    @classmethod
    def for_input(cls, seq_len: int, window: Optional[int] = None, **grids) -> 'Geometry':
        """
        Defaults scaled to a model input, the same whatever motifs a design holds (so a store can grow):
        the window is the whole input up to 512 bp; spacings run from 0 to half the window at 1 bp; offsets
        from 0 to a quarter of the window in about 32 steps, which leaves a quarter of the window for each motif.
        """
        window = int(window or min(seq_len, 512))
        grids.setdefault('spacings', list(range(0, window // 2 + 1)))
        grids.setdefault('offsets', list(range(0, window // 4 + 1, max(1, window // 128))))
        return cls(seq_len=int(seq_len), window=window, **grids)

    @property
    def centre(self) -> int:
        return self.seq_len // 2

    @property
    def window_start(self) -> int:
        return self.centre - self.window // 2

    def layout_spacing(self, la: int, lp: int, spacings=None):
        """(anchor start, partner start) per spacing; -1 where the pair does not fit the window."""
        sp = np.asarray(self.spacings if spacings is None else spacings)
        a = np.full(len(sp), -1, np.int32)
        p = np.full(len(sp), -1, np.int32)
        for i, d in enumerate(sp):
            total = la + int(d) + lp
            if total > self.window:
                continue
            pos = self.window_start + (self.window - total) // 2
            a[i], p[i] = pos, pos + la + int(d)
        return a, p

    def layout_matrix(self, la: int, lp: int):
        """Anchor right edge at centre - X, partner left edge at centre + Y, for every offset."""
        off = np.asarray(self.offsets)
        return (self.centre - off - la).astype(np.int32), (self.centre + off).astype(np.int32)

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: ([int(x) for x in v] if isinstance(v, (list, tuple, range)) else v) for k, v in d.items()}


GEOMETRIES = ('pair_spacing', 'pair_offset_matrix')
#: the scan modes of the run config and the geometry each runs
SCANS = {'line': 'pair_spacing', 'heatmap': 'pair_offset_matrix'}


@dataclass
class Design:
    anchors: Dict[str, str]
    partners: Dict[str, str]
    groups: List[dict]
    seed: int = 42
    geometry: Geometry = field(default_factory=Geometry)

    @classmethod
    def from_dict(cls, d: dict) -> 'Design':
        geo = Geometry(**d['geometry']) if 'geometry' in d else Geometry()
        groups = [{**g, 'anchors': g.get('anchors', []), 'partners': g.get('partners', [])} for g in d['groups']]
        return cls(anchors=d.get('anchors', {}), partners=d['partners'], groups=groups, seed=d.get('seed', 42),
                   geometry=geo)

    @classmethod
    def from_pairs(cls, pairs: Sequence[Sequence[str]], motifs: Dict[str, str], geometry: Geometry,
                   scans: Sequence[str] = ('line',), seed: int = 42) -> 'Design':
        """
        One group per (anchor, partner) pair and scan: 'line' (pair_spacing) and / or 'heatmap'
        (pair_offset_matrix). `motifs` maps every name in the pairs to its IUPAC sequence.
        """
        bad = [s for s in scans if s not in SCANS]
        if bad:
            raise ValueError(f'unknown scan {bad}; one of {", ".join(SCANS)}')
        missing = sorted({n for pr in pairs for n in pr} - set(motifs))
        if missing:
            raise ValueError(f'motifs without a sequence: {missing}')
        pairs = [tuple(pr) for pr in pairs]
        if any(len(pr) != 2 for pr in pairs):
            raise ValueError('every pair is [anchor, partner]')
        groups = [{'name': f'{a} + {p}', 'geometry': SCANS[s], 'anchors': [a], 'partners': [p]}
                  for s in scans for a, p in pairs]
        return cls(anchors={a: motifs[a].upper() for a, _ in pairs}, partners={p: motifs[p].upper() for _, p in pairs},
                   groups=groups, seed=seed, geometry=geometry)

    @classmethod
    def load(cls, path) -> 'Design':
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return {'seed': self.seed, 'anchors': self.anchors, 'partners': self.partners, 'groups': self.groups,
                'geometry': self.geometry.to_dict()}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + '\n')

    def pairs(self, geometry: str = 'pair_spacing') -> List[tuple]:
        """Every (anchor, partner) of the groups of one geometry, in group order, each once."""
        return list(dict.fromkeys((a, p) for g in self.groups if g['geometry'] == geometry
                                  for a in g['anchors'] for p in g['partners']))

    def check(self) -> List[str]:
        """Problems that would make a run wrong rather than slow."""
        bad = []
        for lib in (self.anchors, self.partners):
            for k, s in lib.items():
                if set(s) - set(IUPAC):
                    bad.append(f'{k}: not IUPAC: {s}')
        geo = self.geometry
        for g in self.groups:
            name, geom = g.get('name'), g.get('geometry')
            if geom not in GEOMETRIES:
                bad.append(f'group {name}: unknown geometry {geom}; one of {", ".join(GEOMETRIES)}')
                continue
            for a in g['anchors']:
                if a not in self.anchors:
                    bad.append(f'group {name}: unknown anchor {a}')
            for p in g['partners']:
                if p not in self.partners:
                    bad.append(f'group {name}: unknown partner {p}')
            if geom == 'pair_offset_matrix':
                for a in g['anchors']:
                    for p in g['partners']:
                        sa, sp = geo.layout_matrix(len(self.anchors.get(a, '')), len(self.partners.get(p, '')))
                        if sa.min() < geo.window_start or sp.max() + len(self.partners.get(p, '')) > geo.window_start + geo.window:
                            bad.append(f'group {name}: offsets up to {max(geo.offsets)} put a motif outside the '
                                       f'{geo.window} bp window')
            elif not any((geo.layout_spacing(len(self.anchors.get(a, '')), len(self.partners.get(p, '')))[0] >= 0).any()
                         for a in g['anchors'] for p in g['partners']):
                bad.append(f'group {name}: no spacing of the grid fits the {geo.window} bp window')
        if geo.window > geo.seq_len:
            bad.append(f'window {geo.window} is longer than the input ({geo.seq_len})')
        return bad
