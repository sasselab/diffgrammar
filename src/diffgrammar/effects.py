"""
One motif's effect against another's, region by region: does the model read them the same way in the same region?

    y = Motif('HNF4', tfs=['HNF4A', 'HNF4G'])
    x = Motif('FOXA', patterns={'strong': 'GTAAACA', 'weak': 'GTAAATA|GTAAGCA'})
    pair_effects(an, x, y, sets=['K562_high', 'HepG2_high'])

Each row is one region of a set with one site of each motif. A motif is either a set of clusters, named by id, subfamily,
family or best JASPAR match, whose sites are its seqlets; or sequence patterns (IUPAC, alternatives with |), whose sites
are every match in the input. Patterns also see sites too weak to be called as seqlets, at the price of reading the
attributions of those regions. By default each region takes the strongest site of each motif at any distance;
`max_dist` takes instead the pair within that many bp, not overlapping, with the largest |x| + |y|.

An effect is the signed contribution at the site's strongest position (mot_max), of the difference (value='diff') or of one
condition ('a', 'b'). The difference is taken by size, as `seqlets.apply_polarity` orients a seqlet: at a site that
represses (the mean of A and B sums below zero over it) its sign is flipped, so for seqlets and patterns alike a positive
effect means |effect| stronger in B and a site repressing in both, more in A, reads negative.

Rows name what can colour them: x_variant and y_variant (the cluster, or the pattern's name), set_name, dist, and with
`add_region_values` the budget of the region (always known) and the measurements of `selection.region_table`.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import selection as SEL
from .contrast import contrast_record
from .seqlets import by_size

IUPAC = {'A': 'A', 'C': 'C', 'G': 'G', 'T': 'T', 'R': '[AG]', 'Y': '[CT]', 'S': '[CG]', 'W': '[AT]', 'K': '[GT]',
         'M': '[AC]', 'B': '[CGT]', 'D': '[AGT]', 'H': '[ACT]', 'V': '[ACG]', 'N': '[ACGT]'}
VALUE_COLUMN = {'diff': 'mot_max', 'a': 'mot_max_a', 'b': 'mot_max_b'}


def pattern_regex(pattern: str) -> 're.Pattern':
    """An IUPAC pattern, alternatives with |, as a regular expression."""
    return re.compile('|'.join(''.join(IUPAC.get(b, b) for b in alt.strip().upper()) for alt in pattern.split('|')))


@dataclass
class Motif:
    """What one axis reads: clusters by any of their names, or sequence patterns. `colors` maps variant -> colour."""
    label: str
    clusters: Sequence[int] = ()
    subfamilies: Sequence[str] = ()
    families: Sequence[str] = ()
    tfs: Sequence[str] = ()
    patterns: Dict[str, str] = field(default_factory=dict)
    colors: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, d: dict) -> 'Motif':
        keys = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in keys})

    def cluster_ids(self, an) -> List[int]:
        """The clusters this motif names; a TF is matched on each cluster's best JASPAR match, whatever its case."""
        ids = {int(c) for c in self.clusters}
        fam = an.families
        if self.subfamilies:
            ids |= set(fam.loc[fam['subfamily'].isin(self.subfamilies), 'cluster'].astype(int))
        if self.families:
            ids |= set(fam.loc[fam['group'].isin(self.families), 'cluster'].astype(int))
        if self.tfs:
            want = {t.upper() for t in self.tfs}
            ids |= {c for c, h in an.hits.items() if h and h[0]['tf'].upper() in want}
        return sorted(ids)


def core_sequence(logo: np.ndarray, frac: float = 0.3) -> str:
    """A contribution logo in letters: the strongest base per position, the flanks below frac of the peak trimmed."""
    m = np.abs(np.asarray(logo, float))
    h = m.max(1)
    keep = np.flatnonzero(h >= frac * (h.max() or 1.0))
    if not len(keep):
        return ''
    return ''.join('ACGT'[i] if h[k] >= frac * h.max() else 'n'
                   for k, i in zip(range(keep[0], keep[-1] + 1), m[keep[0]:keep[-1] + 1].argmax(1)))


def _variant_names(an) -> Dict[int, str]:
    """cluster -> 'cl60 NFIX TTGGC': clusters of one family often share a best match, so the core tells them apart."""
    hits, logos, out = an.hits, an.logos, {}
    for c in an.clusters['cluster'].astype(int):
        tf = hits[int(c)][0]['tf'] if hits.get(int(c)) else ''
        core = core_sequence(logos[int(c)]) if int(c) in logos else ''
        out[int(c)] = ' '.join(x for x in (f'cl{c}', tf, core) if x)
    return out


def _seqlet_sites(an, motif: Motif, meta: pd.DataFrame, column: str) -> Dict[tuple, list]:
    """(set_name, coord) -> sites (effect, start, end, variant, sequence) from the seqlets of the motif's clusters."""
    names = _variant_names(an)
    sub = meta[meta['cluster'].isin(motif.cluster_ids(an))]
    sub = sub[sub[column].notna()]                   # a site equal in both conditions has no differential effect
    sites: Dict[tuple, list] = {}
    seqs = sub['seq'] if 'seq' in sub else [''] * len(sub)
    for s, c, e, st, en, cl, q in zip(sub['set_name'], sub['coord'], sub[column], sub['start'], sub['end'], sub['cluster'], seqs):
        sites.setdefault((s, c), []).append((float(e), int(st), int(en), names.get(int(cl), f'cl{cl}'), q))
    return sites


def _read_track(an, key: tuple, value: str):
    """
    (contributions of the difference or of one condition, sequence as a string, the mean of A and B) of a region of a
    set; None if absent.
    """
    from .sequence import decode
    src, (set_name, coord) = an.source, key
    paths = src.paths_for(coord) if hasattr(src, 'paths_for') else []
    regions = (src.region(p) for p in paths) if paths else (r for r in src.regions() if r.region == coord)
    for r in regions:
        if r is None or r.set_name != set_name or r.region != coord:
            continue
        rec = contrast_record(r, an.contrast, an.cfg['seqlets']['budget'])
        if rec is None:
            continue
        c, mid = rec['contributions'], rec.get('polarity')
        if mid is None:                                  # a single-track run: the track's own contributions
            return np.asarray(c), decode(rec['onehot']), None
        track = {'diff': c, 'a': mid - c / 2, 'b': mid + c / 2}[value]
        return np.asarray(track), decode(rec['onehot']), np.asarray(mid)
    return None


def _pattern_sites(an, motif: Motif, keys: Sequence[tuple], value: str, workers: int = 8):
    """Every match of the motif's patterns in the regions `keys`, in pattern order; also the keys without attributions."""
    res = {name: pattern_regex(p) for name, p in motif.patterns.items()}

    def one(key):
        got = _read_track(an, key, value)
        if got is None:
            return key, None
        track, seq, mid = got
        out = []
        for name, rx in res.items():
            for m in rx.finditer(seq):
                span = track[m.start():m.end()]
                if len(span):
                    e = float(span[int(np.argmax(np.abs(span)))])
                    if value == 'diff' and mid is not None:    # by size, as a seqlet's mot_max
                        e = float(by_size(e, mid[m.start():m.end()].sum()))
                    out.append((e, m.start(), m.end(), name, m.group()))
        return key, out
    sites, missing = {}, []
    with ThreadPoolExecutor(workers) as pool:
        for key, got in pool.map(one, keys):
            if got is None:
                missing.append(key)
            else:
                sites[key] = got
    return sites, missing


def _best_pair(xs: list, ys: list, max_dist: Optional[float]):
    if max_dist is None:
        y = max(ys, key=lambda s: abs(s[0]))
        rest = [s for s in xs if (s[1], s[2]) != (y[1], y[2])]     # one seqlet cannot be both sites
        return (max(rest, key=lambda s: abs(s[0])), y) if rest else None
    best, score = None, -1.0
    for x in xs:
        for y in ys:
            if abs((x[1] + x[2]) - (y[1] + y[2])) / 2 <= max_dist and (x[2] <= y[1] or x[1] >= y[2]):
                if abs(x[0]) + abs(y[0]) > score:
                    best, score = (x, y), abs(x[0]) + abs(y[0])
    return best


def pair_effects(an, x: Motif, y: Motif, sets: Optional[Sequence[str]] = None, max_dist: Optional[float] = None,
                 value: str = 'diff') -> pd.DataFrame:
    """
    One row per region of `sets` with a site of both motifs: set_name, coord, x, y (the effects), x_variant, y_variant,
    x_seq, y_seq, x_start, x_end, y_start, y_end and dist (between site centres). attrs['missing'] counts the regions
    a pattern could not read because their attributions are not there (an export keeps only a sample).
    """
    if value not in VALUE_COLUMN:
        raise ValueError(f"value must be one of {list(VALUE_COLUMN)}, got {value!r}")
    meta = an.seqlets.meta
    meta = meta[(meta['contrast'] == an.contrast.name) & meta['set_name'].isin(list(sets) if sets else an.sets)]
    column = VALUE_COLUMN[value]
    if column not in meta:
        raise ValueError(f'these seqlets have no {column}; rerun `seqlets`')
    seqlet_sites = {m.label: _seqlet_sites(an, m, meta, column) for m in (x, y) if not m.patterns}
    if x.patterns and y.patterns:
        keys = sorted(set(zip(meta['set_name'], meta['coord'])))
    elif x.patterns or y.patterns:
        keys = sorted(seqlet_sites[y.label if x.patterns else x.label])
    else:
        keys = sorted(set(seqlet_sites[x.label]) & set(seqlet_sites[y.label]))
    missing = []

    def sites_of(m: Motif) -> dict:
        if not m.patterns:
            return seqlet_sites[m.label]
        got, miss = _pattern_sites(an, m, keys, value)
        missing.extend(miss)
        return got
    sx, sy = sites_of(x), sites_of(y)
    rows = []
    for key in keys:
        xs, ys = sx.get(key), sy.get(key)
        if not xs or not ys:
            continue
        pair = _best_pair(xs, ys, max_dist)
        if pair is None:
            continue
        a, b = pair
        rows.append({'set_name': key[0], 'coord': key[1], 'x': a[0], 'y': b[0], 'x_variant': a[3], 'y_variant': b[3],
                     'x_seq': a[4], 'y_seq': b[4], 'x_start': a[1], 'x_end': a[2], 'y_start': b[1], 'y_end': b[2],
                     'dist': abs((a[1] + a[2]) - (b[1] + b[2])) / 2})
    out = pd.DataFrame(rows, columns=['set_name', 'coord', 'x', 'y', 'x_variant', 'y_variant', 'x_seq', 'y_seq', 'x_start',
                                      'x_end', 'y_start', 'y_end', 'dist'])
    out.attrs['missing'] = len(set(missing))
    return out


def add_region_values(table: pd.DataFrame, an) -> pd.DataFrame:
    """The table with what a region can be coloured by: x + y, its budget, and the values of `selection.region_values`."""
    thr = an.thresholds
    thr = thr[thr['contrast'] == an.contrast.name].drop_duplicates(['set_name', 'coord'])
    out = table.assign(sum=table['x'] + table['y']).merge(
        thr[['set_name', 'coord', 'signed_budget']].rename(columns={'signed_budget': 'budget'}), on=['set_name', 'coord'], how='left')
    from . import expression as X
    out = out.merge(X.region_lfc(an), on='coord', how='left')
    return out.merge(SEL.region_values(an.region_table, an.contrast.name), on=['set_name', 'coord'], how='left')


def value_label(an, column: str) -> str:
    """A colour column in words: 'meas_diff|Assay1' -> 'Measured B − A, Assay1'; units from [report] value_units."""
    la, lb = an.label_a, an.label_b
    base, _, contrast = column.partition('|')
    names = {'meas_a': f'Measured {la}', 'meas_b': f'Measured {lb}', 'meas_diff': f'Measured {lb} − {la}',
             'pred_a': f'Predicted {la}', 'pred_b': f'Predicted {lb}', 'pred_diff': f'Predicted {lb} − {la}',
             'log2fc': f'log2 fold change, {lb} / {la}',
             'budget': f'Predicted {lb} (seqlet budget)' if an.single else f'Predicted {lb} − {la} (seqlet budget)',
             'sum': 'Sum of both effects', 'dist': 'Distance between the sites (bp)', 'set_name': 'Region set',
             'gene_lfc': f'log2FC of the assigned genes ({lb} / {la})'}
    text = names.get(base, base)
    if contrast and len(an.cfg.get('contrasts', {})) > 1:
        text += f', {contrast}'
    unit = an.cfg.get('report', {}).get('value_units', {}).get(base)
    return f'{text} ({unit})' if unit else text


def color_options(an, table: pd.DataFrame, x: Motif, y: Motif) -> Dict[str, str]:
    """column -> label of everything `table` (after add_region_values) can be coloured by, categories first."""
    out = {'x_variant': f'{x.label} variant', 'y_variant': f'{y.label} variant', 'set_name': 'Region set'}
    for c in table.columns:
        if c in ('sum', 'dist', 'budget', 'gene_lfc') or '|' in c:
            if table[c].notna().any():
                out[c] = value_label(an, c)
    return out


def scatter_args(an, table: pd.DataFrame, x: Motif, y: Motif, color_by: Sequence[str], sets=None, value: str = 'diff') -> tuple:
    """The arguments of plotting.plot_effect_scatter: table, panels, rows (column, label, colours), axis labels, line."""
    la, lb = an.label_a, an.label_b
    what = {'diff': lb if an.single else f'{lb} − {la}', 'a': la, 'b': lb}[value]
    fixed = {'x_variant': x.colors, 'y_variant': y.colors, 'set_name': an.set_colors}
    labels = {'x_variant': f'{x.label} variant', 'y_variant': f'{y.label} variant'}
    rows = [(c, labels.get(c) or value_label(an, c), fixed.get(c) or {}) for c in color_by if c in table]
    panels = [s for s in (sets or an.sets) if s in set(table['set_name'])]
    return (table, panels, rows, f'{x.label} effect ({what})', f'{y.label} effect ({what})', an.set_labels,
            'sum' if value == 'diff' else 'equal')


def configured_pairs(cfg: dict) -> Dict[str, dict]:
    """name -> entry of [[report.effect_pairs]]: label x and y, optional contrast, sets, max_dist, value, color_by."""
    return {p['name']: p for p in cfg.get('report', {}).get('effect_pairs', [])}


def _safe(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '_', name)


def pair_table_path(an, name: str):
    return an.out / 'report' / f'effects_{_safe(name)}.csv'


def stored_pair(an, name: str) -> tuple:
    """(table, x, y, sets, value) of a configured pair: the report step's table when it wrote one, else computed and kept."""
    p = configured_pairs(an.cfg)[name]
    x, y = Motif.from_config(p['x']), Motif.from_config(p['y'])

    def load():
        f = pair_table_path(an, name)
        if f.exists():
            return pd.read_csv(f)
        return an.pair_effects(x, y, p.get('sets'), p.get('max_dist'), p.get('value', 'diff'))
    return an._get(f'effects/{name}', load), x, y, p.get('sets'), p.get('value', 'diff')


def write_pairs(an_for, out_dir, log=print) -> None:
    """
    The report step's part: for each configured pair its table (report/effects_<name>.csv) and figure, one row per entry
    of color_by. an_for(contrast) gives the Analysis of a contrast; a pair without `contrast` uses the first.
    """
    from . import plotting as P
    import matplotlib.pyplot as plt
    pairs = configured_pairs(an_for(None).cfg)
    for name, p in pairs.items():
        an = an_for(p.get('contrast'))
        x, y = Motif.from_config(p['x']), Motif.from_config(p['y'])
        t = an.pair_effects(x, y, p.get('sets'), p.get('max_dist'), p.get('value', 'diff'))
        t.to_csv(pair_table_path(an, name), index=False, float_format='%.6g')
        color_by = [c for c in p.get('color_by', ['x_variant']) if c in t]
        fig = P.plot_effect_scatter(*scatter_args(an, t, x, y, color_by, p.get('sets'), p.get('value', 'diff')))
        for ext in ('pdf', 'png'):
            fig.savefig(pair_table_path(an, name).with_suffix(f'.{ext}'), bbox_inches='tight')
        plt.close(fig)
        log(f'[report] effects {name}: {len(t)} regions')
