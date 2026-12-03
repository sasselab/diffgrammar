"""
One npz per peak holding every track at once (what `diffgrammar attribute` writes).

    <root>/<fold dir>/peaks/<chrom>_<summit>.npz
        hypothetical (K, L, 4)   sequence (4, L) uint8   celltypes (K,)   metadata (JSON string)

The region set of a peak is a metadata field (`set_field`, default 'class', e.g. HepG2_high /
K562_high). A `budgets` metadata field, contrast name -> signed dF(x) - dF(reference), carries stored
budgets for `[seqlets] budget = "stored"` (attributions made outside the attribute step). The region id is '<chrom>:<start>-<end>' of the peak when the metadata gives the
coordinates, else the peak id. Seqlet positions are always in input coordinates (0..L).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

import numpy as np

from ..contrast import RegionAttributions


class PeakNpzSource:
    def __init__(self, root: str, pattern: str = '*/peaks/*.npz', set_field: str = 'class',
                 sets: Optional[Sequence[str]] = None, tracks: Optional[Sequence[str]] = None,
                 info_fields: Sequence[str] = ('fold', 'peak_id'), max_regions: Optional[int] = None):
        self.root = Path(root)
        self.pattern = pattern
        self.set_field = set_field
        self.sets = set(sets) if sets else None
        self._tracks = list(tracks) if tracks else None
        self.info_fields = list(info_fields)
        self.max_regions = max_regions

    def files(self) -> List[Path]:
        f = sorted(self.root.glob(self.pattern))
        return f[:self.max_regions] if self.max_regions else f

    @property
    def tracks(self) -> List[str]:
        if self._tracks is None:
            self._tracks = [str(t) for t in np.load(self.files()[0])['celltypes']]
        return self._tracks

    def metadata(self, path) -> dict:
        return json.loads(str(np.load(path, allow_pickle=True)['metadata']))

    def region(self, path) -> Optional[RegionAttributions]:
        """One peak file as RegionAttributions; None when its set is filtered out."""
        d = np.load(path, allow_pickle=True)
        meta = json.loads(str(d['metadata']))
        set_name = str(meta.get(self.set_field, ''))
        if self.sets is not None and set_name not in self.sets:
            return None
        names = [str(t) for t in d['celltypes']]
        keep = self._tracks or names
        hyp_all = d['hypothetical']
        hyp = {t: hyp_all[i] for i, t in enumerate(names) if t in keep}
        region = (f"{meta['chrom']}:{meta['start']}-{meta['end']}"
                  if {'chrom', 'start', 'end'} <= set(meta) else meta.get('peak_id', Path(path).stem))
        return RegionAttributions(region=region, set_name=set_name,
                                  onehot=np.asarray(d['sequence'], np.float32).T, hypothetical=hyp,
                                  budgets={k: float(v) for k, v in meta.get('budgets', {}).items()},
                                  info={k: meta[k] for k in self.info_fields if k in meta})

    def _region_of(self, path) -> str:
        m = self.metadata(path)
        return f"{m['chrom']}:{m['start']}-{m['end']}" if {'chrom', 'start', 'end'} <= set(m) else m.get('peak_id', Path(path).stem)

    def paths_for(self, coord: str) -> List[Path]:
        """
        Every file of the peak 'chrom:start-end', or of the peak id when the metadata gives no coordinates: a peak in
        several region sets has one per set. Files named <chrom>_<summit> are found by name from an index built once, and
        checked, since a neighbouring peak's summit can fall inside the window too; any other naming, and every peak id,
        falls back to an index of every file's metadata, built once.
        """
        m = re.fullmatch(r'(.+):(\d+)-(\d+)', coord)
        if m:
            chrom, start, end = m[1], int(m[2]), int(m[3])
            if not hasattr(self, '_name_index'):
                index: dict = {}
                for f in self.files():
                    c, _, tail = f.stem.rpartition('_')
                    if tail.isdigit():
                        index.setdefault(c, []).append((int(tail), f))
                self._name_index = index
            near = [(abs(summit - (start + end) // 2), str(f), f) for summit, f in self._name_index.get(chrom, []) if start <= summit <= end]
            found = [f for _, _, f in sorted(near) if self._region_of(f) == coord]
            if found:
                return found
        if not hasattr(self, '_coord_index'):
            self._coord_index = {}
            for f in self.files():
                self._coord_index.setdefault(self._region_of(f), []).append(f)
        return list(self._coord_index.get(coord, []))

    def sequence(self, coord: str) -> str:
        """The input sequence of a peak as a string, read without loading its attributions."""
        from ..sequence import decode
        return decode(np.load(self.path_for(coord))['sequence'])

    def path_for(self, coord: str) -> Path:
        """The file of the peak 'chrom:start-end' (the first, when it is in several region sets)."""
        found = self.paths_for(coord)
        if not found:
            raise KeyError(coord)
        return found[0]

    def regions(self) -> Iterator[RegionAttributions]:
        for path in self.files():
            r = self.region(path)
            if r is not None:
                yield r
