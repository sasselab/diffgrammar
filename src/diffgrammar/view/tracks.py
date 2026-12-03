"""
The region panel's tracks as one interactive canvas (tracks/index.html), as a genome browser draws them: each base's
contribution under A, under B and B − A as bars when zoomed out (the largest and smallest of each pixel once a pixel
holds several bases), as the input's letters stretched to their contribution when zoomed in (as plotting.draw_logo
draws them, negatives upside down), the seqlets marked along the top in their subfamily's colour (the Colour menu
switches to family, cluster or the condition they are stronger in) and shaded down the tracks, the genome
coordinates along the bottom. Given the hits of view.data.region_scan, the motifs a scan of the sequence alone finds
join as rows below the tracks, one per family in its colour, its subfamilies as shapes, sharing the zoom, pan and
hover. The wheel, the buttons or a double click zoom,
a drag moves, hovering reads the numbers. Everything is computed here; the page only draws.
"""
import base64
import json
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .. import plotting as P
from ..analysis import Analysis, Example
from . import data as V

PAGE = Path(__file__).with_name('tracks') / 'index.html'
TRACK_PX, GAP_PX, LANE_PX, AXIS_PX, BAR_PX = 110, 10, 46, 40, 40   # the page's layout, for the frame's height
SCAN_HEAD_PX, SCAN_ROW_PX = 18, 22                                 # the scan rows' header and one family's row
MAX_CHIPS = 12                     # seqlets offered as buttons, the strongest; hovering names every one
#: the shapes of a family's subfamilies in the sequence scan, cycled when a family has more
SCAN_SHAPES = ('circle', 'square', 'triangle-up', 'diamond', 'triangle-down', 'cross', 'triangle-right', 'triangle-left')


def _svg(path) -> str:
    """A matplotlib path as SVG path data in its own coordinates (the unit square, y up)."""
    parts = []
    for verts, code in path.iter_segments(simplify=False, curves=True):
        pts = ' '.join(f'{v:.4f}' for v in np.asarray(verts, float).ravel())
        parts.append({1: 'M', 2: 'L', 3: 'Q', 4: 'C', 79: 'Z'}[int(code)] + ('' if int(code) == 79 else ' ' + pts))
    return ' '.join(parts)


def _floats(v) -> str:
    return base64.b64encode(np.ascontiguousarray(np.asarray(v, '<f4')).tobytes()).decode()


def seqlet_colors(an: Analysis) -> dict:
    """
    One colour per family, subfamily and cluster of the contrast (plotting.family_colors, most seqlets first, ties
    by name), the same in every region. Keys 'family', 'subfamily' (only once `families` ran) and 'cluster' (ids as
    strings), each a {name: hex} map.
    """
    def load():
        meta = V.seqlet_meta(an)

        def ranked(s):
            c = s.value_counts()
            return sorted(c.index, key=lambda k: (-int(c[k]), str(k)))
        keys = ranked(meta['cluster'])
        out = {'cluster': dict(zip((str(int(k)) for k in keys), P.family_colors(len(keys))))}
        for name, col in (('family', 'group'), ('subfamily', 'subfamily')):
            if col in meta:
                keys = ranked(meta[col].dropna())
                out[name] = dict(zip(map(str, keys), P.family_colors(len(keys))))
        return out
    return an._get('view/track_colors', load)


def _scan_block(scan: Optional[pd.DataFrame], fam_col: dict) -> Optional[dict]:
    """The scan's hits (view.data.region_scan) as the page draws them: families most hits first, one shape per
    subfamily of a family (most hits first, cycled), the scanned window and threshold."""
    if scan is None or scan.empty:
        return None
    counts = scan.groupby(['family', 'key']).size().rename('n').reset_index().sort_values(
        ['family', 'n', 'key'], ascending=[True, False, True])
    counts['shape'] = counts.groupby('family').cumcount() % len(SCAN_SHAPES)
    shapes = {str(k): SCAN_SHAPES[int(i)] for k, i in zip(counts['key'], counts['shape'])}
    fams = [str(f) for f in scan['family'].value_counts().index]
    lo, hi = scan.attrs['window']
    hits = [{'start': int(h.start), 'end': int(h.end), 'key': str(h.key), 'family': str(h.family),
             'matrix': str(h.matrix), 'strand': str(h.strand), 'score': float(h.score), 'p': float(h.p)}
            for h in scan.itertuples()]
    return {'window': [int(lo), int(hi)], 'threshold': float(scan.attrs['threshold']), 'families': fams,
            'colors': {f: fam_col.get(f, '#888888') for f in fams}, 'shapes': shapes, 'hits': hits}


def _found_on(tracks, label_a: str, label_b: str) -> Optional[str]:
    """A site's `tracks` ('X:a,X:diff') in words: the conditions' labels and 'difference'; None when unknown."""
    if not isinstance(tracks, str) or not tracks:
        return None
    names = {'a': label_a, 'b': label_b, 'diff': 'difference'}
    return ', '.join(names.get(t.rsplit(':', 1)[-1], t) for t in tracks.split(','))


def track_data(an: Analysis, ex: Example, highlight: Optional[int] = None, dark: bool = False,
               scan: Optional[pd.DataFrame] = None) -> dict:
    """What the page draws for region `ex` (view.data.region): bases, tracks, seqlets, genome offset and colours,
    and with `scan` (view.data.region_scan) the sequence scan's hits as rows below the tracks."""
    r, la, lb = ex.record, an.label_a, an.label_b
    L = len(r['contributions'])
    seq = np.where(ex.onehot.max(1) > 0, np.array(list('ACGT'))[ex.onehot.argmax(1)], 'N')
    names = list(ex.tracks)                                   # A mean, B mean, B − A
    grey = ('#c8c8c8', '#7a7a7a') if dark else ('#444444', '#999999')
    cut = float(an.pct * r['pred'])
    last = len(ex.tracks) - 1 if ex.single else 2            # the row seqlets are called on, coloured by sign
    tracks = [{'name': k, 'values': _floats(v), 'label': ([an.colors[lb]] if ex.single else [an.colors[la], an.colors[lb], None])[j],
               'pos': an.colors[lb] if j == last else grey[0], 'neg': an.colors[la] if j == last else grey[1],
               'cut': cut if j == last else None} for j, (k, v) in enumerate(ex.tracks.items())]
    seqlets = []
    if ex.seqlets:
        motif = list(V.motif_names(pd.DataFrame(ex.seqlets)))
        for s, m in zip(ex.seqlets, motif):
            seqlets.append({'start': int(s['start']), 'end': int(s['end']), 'name': str(m), 'cluster': int(s['cluster']),
                            'subfamily': None if pd.isna(s.get('subfamily')) else str(s.get('subfamily')),
                            'family': None if pd.isna(s.get('group')) else str(s.get('group')),
                            'sign': int(s['sign']), 'mot_max': None if pd.isna(s['mot_max']) else float(s['mot_max']),
                            'a': None if pd.isna(s.get('mot_max_a', np.nan)) else float(s['mot_max_a']),
                            'b': None if pd.isna(s.get('mot_max_b', np.nan)) else float(s['mot_max_b']),
                            'tracks': _found_on(s.get('tracks'), la, lb),
                            'hl': highlight is not None and int(s['cluster']) == int(highlight)})
    focus = None
    if seqlets:
        pool = [k for k, s in enumerate(seqlets) if s['hl']] or list(range(len(seqlets)))
        focus = max(pool, key=lambda k: abs(seqlets[k]['mot_max'] or 0.0))
    genomic = [r['genomic_chrom'], int(r['genomic_start'])] if r.get('genomic_start') is not None else None
    region = None
    m = re.fullmatch(r'(.+):(\d+)-(\d+)', str(r['coord']))
    if genomic and m and m.group(1) == genomic[0]:
        lo, hi = int(m.group(2)) - genomic[1], int(m.group(3)) - genomic[1]
        if 0 <= lo < hi <= L:
            region = [lo, hi]
    cmap = seqlet_colors(an)
    colors = {lvl: {k: m[k] for k in {str(q['cluster']) if lvl == 'cluster' else q[lvl] for q in seqlets}
                    if k is not None and k in m} for lvl, m in cmap.items()}
    return {'length': L, 'seq': ''.join(seq), 'tracks': tracks, 'seqlets': seqlets, 'focus': focus,
            'genomic': genomic, 'region': region, 'label_a': la, 'label_b': lb,
            'colors': colors, 'color_by': 'subfamily' if 'subfamily' in colors else 'cluster',
            'color_a': an.colors[la], 'color_b': an.colors[lb], 'dark': dark, 'chips': MAX_CHIPS,
            'base_colors': P.BASE_COLORS, 'glyphs': {b: _svg(P._glyph(b)) for b in 'ACGT'},
            'scan': _scan_block(scan, cmap.get('family', {})),
            'layout': {'track': TRACK_PX, 'gap': GAP_PX, 'lane': LANE_PX, 'axis': AXIS_PX,
                       'scan_head': SCAN_HEAD_PX, 'scan_row': SCAN_ROW_PX}}


def track_view(an: Analysis, ex: Example, highlight: Optional[int] = None, dark: bool = False,
               scan: Optional[pd.DataFrame] = None) -> Tuple[str, int]:
    """The page for st.iframe and its height in CSS pixels."""
    d = track_data(an, ex, highlight, dark, scan)
    blob = json.dumps(d, separators=(',', ':')).replace('</', '<\\/')    # safe inside the page's script tag
    n = len(d['tracks'])
    h = BAR_PX + LANE_PX + n * TRACK_PX + (n - 1) * GAP_PX + AXIS_PX + 12
    if d['scan']:
        h += GAP_PX + SCAN_HEAD_PX + len(d['scan']['families']) * SCAN_ROW_PX
    return PAGE.read_text(encoding='utf-8').replace('/*DATA*/{}', blob), h
