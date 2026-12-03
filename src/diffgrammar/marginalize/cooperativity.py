"""
Marginalization of a list of motif pairs, read as cooperativity in the two conditions.

`diffgrammar marginalize CONFIG` (or `run(cfg)`) inserts each pair of the `[marginalize]` list into fixed
backgrounds, together with each motif alone at the position it holds in the pair, predicts every input with the
model, and reads per condition (the mean over its tracks)

    cooperativity = both motifs - anchor alone - partner alone + background

Scans ('scans' in the config)
    line       anchor then partner at every spacing of the grid, the pair centred (pair_spacing)
    heatmap    anchor left and partner right of the centre, the two offsets moved independently (pair_offset_matrix)

Settings, in [marginalize]
    pairs        [[anchor, partner], ...], names from `motifs`
    motifs       name -> IUPAC sequence; degenerate positions are filled identically in a pair and its singles
    scans        default ['line']
    predictor, predictor_kwargs, genome, seq_len   default: those of [attribute]
    a, b, label_a, label_b     the conditions as model tracks; default: those of [attribute]
    prediction_space           the model's output space: 'identity' (default), 'log2p1', 'log1p' or 'logit'
    bins, real_space           the readout: bins summed (default all) and whether to undo the output transform first
    heatmap_sigma              smoothing of the heatmaps in offset steps (default 1; 0 for none)
    geometry                   window, spacings, offsets (default: Geometry.for_input)
    backgrounds                n_genome (100 dinucleotide-shuffled genome windows), regions (CSV of chrom, center to
                               shuffle as well), chroms, exclude_beds, seed
    store                      default <out_dir>/marginalize/store

Writes, under <out_dir>/marginalize/
    store/                       predictions: one npz per experiment, the backgrounds, design.json, store.json
    cooperativity_line.csv       anchor, partner, spacing, condition and, as mean and SEM over backgrounds:
                                 pair, anchor_alone, partner_alone, additive, baseline, cooperativity
    cooperativity_heatmap.csv    the same per anchor_offset and partner_offset
    summary.csv                  per pair, scan and condition: the largest cooperativity (in magnitude), where, and
                                 its SEM
    lines_cooperativity          one row per pair: cooperativity against spacing in A, B and B - A
    lines_predictions            one row per pair: both motifs, each alone, additive and baseline in A and B
    heatmap_<A>, heatmap_<B>     with the heatmap scan: anchors down, partners across, each panel the pair's
                                 cooperativity over both offsets; the two conditions on one colour scale
    heatmap_<B>_minus_<A>        the same for B - A, on its own scale
Figures are written as pdf and png. B - A is taken within each background, so its SEM is paired. A store is
only ever appended to: rerunning computes the pairs it does not hold yet, and recomputes a file whose motif
sequence changed.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..contrast import Contrast
from .design import SCANS, Design, Geometry
from .readout import _mean_sem, by_condition
from .store import Store

#: the five quantities of the store readers and their names in the tables
QUANTITIES = {'pair': 'pair', 'first': 'anchor_alone', 'second': 'partner_alone', 'additive': 'additive',
              'baseline': 'baseline', 'cooperativity': 'cooperativity'}
BACKGROUND_DEFAULTS = {'n_genome': 100, 'n_random': 0, 'seed': 42}


# -- settings -----------------------------------------------------------------------------------------

def settings_of(cfg: dict) -> dict:
    """The [marginalize] section with its defaults, taken from [attribute] where it has them."""
    m = dict(cfg.get('marginalize', {}))
    a = cfg.get('attribute', {})
    for k in ('predictor', 'predictor_kwargs', 'genome', 'seq_len'):
        if k not in m and k in a:
            m[k] = a[k]
    m.setdefault('predictor_kwargs', {})
    m.setdefault('scans', ['line'])
    m.setdefault('prediction_space', 'identity')
    m.setdefault('real_space', False)
    m.setdefault('store', str(Path(cfg['run']['out_dir']) / 'marginalize' / 'store'))
    m['backgrounds'] = {**BACKGROUND_DEFAULTS, **m.get('backgrounds', {})}
    m['backgrounds'].setdefault('genome', m.get('genome'))
    return m


def conditions(cfg: dict, tracks=None) -> Contrast:
    """The two conditions as model tracks: [marginalize] a / b, else those of [attribute], else the first contrast; B
    alone for a single-track run."""
    m, a = cfg.get('marginalize', {}), cfg.get('attribute', {})
    for sec in (m, a, *cfg.get('contrasts', {}).values()):
        if any(k in sec for k in ('a', 'a_prefixes', 'b', 'b_prefixes')):
            return Contrast.from_config('', sec, tracks)
    raise ValueError('[marginalize] needs the conditions: a and b (model tracks), or an [attribute] section')


def design_of(cfg: dict) -> Design:
    """The design: the [marginalize] pairs and motifs, or a design file (`design`)."""
    m = settings_of(cfg)
    if m.get('design'):
        return Design.load(m['design'])
    if not m.get('pairs') or not m.get('motifs'):
        raise ValueError('[marginalize] needs `pairs` and `motifs` (or a `design` file)')
    if not m.get('seq_len'):
        raise ValueError('[marginalize] needs `seq_len`, the model input length (or an [attribute] section)')
    geo = Geometry.for_input(int(m['seq_len']), **m.get('geometry', {}))
    return Design.from_pairs(m['pairs'], m['motifs'], geo, scans=m['scans'], seed=int(m.get('seed', 42)))


def _readout(m: dict) -> dict:
    return dict(bins=slice(*m['bins']) if m.get('bins') else None, real_space=bool(m['real_space']))


# -- tables ---------------------------------------------------------------------------------------------

def _columns(terms: dict, tracks, cond: Contrast):
    """
    terms reduced to the condition columns A, B and B - A (paired within each background). The difference is its
    own block of columns, so the figures give it its own scale. A single-track run has its one column.
    """
    each, cols = by_condition(terms, tracks, [cond])
    if cond.single:
        return each, [('Per condition', lab) for _, lab in cols]
    diff, dcols = by_condition(terms, tracks, [cond], diff=True)
    cols = [('Per condition', lab) for _, lab in cols] + [('Difference', lab) for _, lab in dcols]
    return {k: np.concatenate([each[k], diff[k]], -1) for k in each}, cols


def pair_terms(store: Store, anchor: str, partner: str, cond: Contrast, scan: str = 'line', bins=None,
               real_space: bool = False):
    """(grid, the five quantities (*grid, n_bg, column), columns) of one pair; columns A, B, B - A."""
    tracks = list(dict.fromkeys(list(cond.a) + list(cond.b)))
    read = store.terms if scan == 'line' else store.matrix_terms
    grid, tm = read(anchor, partner, tracks=tracks, bins=bins, real_space=real_space)
    tm, cols = _columns(tm, tracks, cond)
    return grid, tm, cols


def _long(grid_cols: dict, tm: dict, cols) -> pd.DataFrame:
    """Mean and SEM over backgrounds of every quantity, one row per grid point and condition column."""
    shape = tm['pair'].shape[:-2]
    frames = []
    for ci, (_, label) in enumerate(cols):
        d = {**grid_cols, 'condition': label}
        for key, name in QUANTITIES.items():
            x = tm[key][..., ci].reshape(-1, tm[key].shape[-2])
            m, s = _mean_sem(x)
            d[name], d[f'{name}_sem'] = m, s
        frames.append(pd.DataFrame(d))
    out = pd.concat(frames, ignore_index=True)
    assert len(out) == len(cols) * int(np.prod(shape))
    return out.dropna(subset=['pair'])


def tables(store: Store, design: Design, cond: Contrast, bins=None, real_space: bool = False) -> dict:
    """{'line': table, 'heatmap': table} for the scans the design holds; see the module docstring."""
    out = {}
    for scan, geom in SCANS.items():
        frames = []
        for a, p in design.pairs(geom):
            grid, tm, cols = pair_terms(store, a, p, cond, scan, bins, real_space)
            if scan == 'line':
                g = {'spacing': grid}
            else:
                x, y = np.meshgrid(grid, grid, indexing='ij')
                g = {'anchor_offset': x.ravel(), 'partner_offset': y.ravel()}
            frames.append(_long(g, tm, cols).assign(anchor=a, partner=p))
        if frames:
            t = pd.concat(frames, ignore_index=True)
            out[scan] = t[['anchor', 'partner'] + [c for c in t if c not in ('anchor', 'partner')]]
    return out


def summary(tabs: dict) -> pd.DataFrame:
    """Per pair, scan and condition: the largest cooperativity in magnitude, where it is, and its SEM."""
    rows = []
    for scan, t in tabs.items():
        at = ['spacing'] if scan == 'line' else ['anchor_offset', 'partner_offset']
        for (a, p, c), g in t.groupby(['anchor', 'partner', 'condition'], sort=False):
            i = g['cooperativity'].abs().idxmax()
            rows.append({'anchor': a, 'partner': p, 'scan': scan, 'condition': c,
                         'peak_cooperativity': g.at[i, 'cooperativity'], 'peak_sem': g.at[i, 'cooperativity_sem'],
                         **{f'at_{k}': g.at[i, k] for k in at},
                         'mean_cooperativity': g['cooperativity'].mean()})
    return pd.DataFrame(rows)


# -- figures --------------------------------------------------------------------------------------------

def _stem(label: str) -> str:
    return re.sub(r'[^A-Za-z0-9]+', '_', label).strip('_')


def figures(store: Store, design: Design, cond: Contrast, bins=None, real_space: bool = False,
            colors: Optional[dict] = None, sigma: float = 1.0, vmax_pct: float = 98.0) -> dict:
    """
    name -> figure, for the scans the design holds; see the module docstring. The heatmaps are smoothed by a
    Gaussian of `sigma` offset steps (0 for none) and share one colour scale between the two conditions, symmetric
    at the `vmax_pct` percentile of |cooperativity|; the difference has its own.
    """
    from .. import plotting as P
    from . import plots as M
    colors = colors or {}
    ca, cb = colors.get('a', P.DEFAULT_A), colors.get('b', P.DEFAULT_B)
    figs = {}
    construct = lambda a, p: [(a, design.anchors[a]), (p, design.partners[p])]
    lines = [(a, p, *pair_terms(store, a, p, cond, 'line', bins, real_space)) for a, p in design.pairs('pair_spacing')]
    if lines:
        cols = lines[0][4]
        rows = [(f'{a} + {p}', construct(a, p), x, tm) for a, p, x, tm, _ in lines]
        figs['lines_cooperativity'] = M.plot_row_lines(
            rows, cols, quantity='cooperativity', ylims=M.shared_ylims([r[3] for r in rows], ['cooperativity'], cols, sem=True),
            title='Cooperativity against spacing')
        nc = 1 if cond.single else 2                 # the conditions' own columns, not their difference
        two = [(lab, d, x, {k: v[..., :nc] for k, v in tm.items()}) for lab, d, x, tm in rows]
        keys = ['pair', 'first', 'second', 'additive', 'baseline']
        figs['lines_predictions'] = M.plot_row_lines(two, cols[:nc], quantity='absolute',
                                                     ylims=M.shared_ylims([r[3] for r in two], keys, cols[:nc]),
                                                     title='Predicted signal against spacing')
    mats = [(a, p, *pair_terms(store, a, p, cond, 'heatmap', bins, real_space)) for a, p in design.pairs('pair_offset_matrix')]
    if mats:
        from scipy.ndimage import gaussian_filter
        off, cols = mats[0][2], mats[0][4]
        anchors = list(dict.fromkeys(a for a, *_ in mats))
        partners = list(dict.fromkeys(p for _, p, *_ in mats))
        grids = [{(a, p): gaussian_filter(np.nanmean(tm['cooperativity'][..., ci], axis=2), sigma) if sigma
                  else np.nanmean(tm['cooperativity'][..., ci], axis=2) for a, p, _, tm, _ in mats}
                 for ci in range(len(cols))]
        scale = lambda gs: float(np.nanpercentile(np.abs(np.concatenate([g.ravel() for d in gs for g in d.values()])),
                                                  vmax_pct)) or 1.0
        shared = scale(grids[:2])
        space = '' if real_space or store.space == 'identity' else f' ({store.space})'
        names = ([f'heatmap_{_stem(cond.label_b)}'] if cond.single else
                 [f'heatmap_{_stem(cond.label_a)}', f'heatmap_{_stem(cond.label_b)}',
                  f'heatmap_{_stem(cond.label_b)}_minus_{_stem(cond.label_a)}'])
        for ci, ((_, label), name) in enumerate(zip(cols, names)):
            diff = ci == 2
            figs[name] = M.plot_pair_grid(grids[ci], anchors, partners, off, vmax=scale(grids[2:]) if diff else shared,
                                          cmap=P.diverging_cmap(ca, cb) if diff else 'RdBu_r',
                                          label=f'Cooperativity effect,\n{label}{space}',
                                          row_labels={a: f'{a}\n{design.anchors[a]}' for a in anchors})
    return figs


# -- the step -------------------------------------------------------------------------------------------

def init(store_path, design: Design, predictor, settings: dict, log=print) -> Store:
    """A new store: backgrounds from the genome (and regions), predicted once."""
    from .backgrounds import make_backgrounds
    from .run import init_store
    b = settings['backgrounds']
    if not b.get('genome'):
        raise ValueError('[marginalize] needs a genome for the backgrounds (or an [attribute] genome)')
    regions = pd.read_csv(b['regions']) if b.get('regions') else None
    seqs, meta = make_backgrounds(b['genome'], design.geometry.seq_len, regions=regions, n_genome=int(b['n_genome']),
                                  n_random=int(b['n_random']), chroms=b.get('chroms'),
                                  exclude_beds=b.get('exclude_beds', []), seed=int(b['seed']))
    tmp = Path(store_path) / '_backgrounds_tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp / 'sequences.npz', sequences=seqs)
    meta.to_csv(tmp / 'sequence_metadata.csv', index=False)
    store = init_store(store_path, design, predictor, tmp / 'sequences.npz', tmp / 'sequence_metadata.csv',
                       sorted(meta['type'].unique()), settings['prediction_space'])
    import shutil
    shutil.rmtree(tmp)
    log(f'[marginalize] store initialised at {store.path}: {meta["type"].value_counts().to_dict()} backgrounds')
    return store


def run(cfg: dict, predictor=None, plan_only: bool = False, log=print) -> dict:
    """
    The marginalize step: compute what the store lacks for the configured pairs, then write the tables and figures.
    `predictor` (a TorchEnsemble-like object) replaces the config's predictor factory; it is only loaded when
    something has to be computed.
    """
    import matplotlib.pyplot as plt
    from .predictor import load_predictor
    from . import run as R
    m = settings_of(cfg)
    design = design_of(cfg)
    problems = design.check()
    if problems:
        raise ValueError('design problems:\n  ' + '\n  '.join(problems))
    out = Path(cfg['run']['out_dir']) / 'marginalize'
    out.mkdir(parents=True, exist_ok=True)

    def model():
        nonlocal predictor
        if predictor is None:
            if not m.get('predictor'):
                raise ValueError('[marginalize] needs a predictor (or an [attribute] predictor)')
            predictor = load_predictor(m['predictor'], **(m['predictor_kwargs'] or {}))
        return predictor

    store = Store(m['store'])
    if not (store.path / 'store.json').exists():
        if plan_only:
            log(f'[marginalize] no store at {store.path} yet: `marginalize` creates it ({m["backgrounds"]["n_genome"]} '
                f'genome backgrounds), then computes every experiment')
            return {'n_todo': len(R.wanted(design))}
        store = init(store.path, design, model(), m, log)
    elif store.meta.get('design', {}).get('geometry') != design.geometry.to_dict():
        raise ValueError(f'{store.path} was made for another geometry (seq_len, window, spacings or offsets); '
                         f'give the new run its own `store`')
    design.save(store.path / 'design.json')
    todo = R.plan(store, design)
    n_bg, n_mem = len(store.meta['background_rows']), len(store.meta['members'])
    cost = sum(R.passes(design, k, a, p, n_bg, n_mem) for k, a, p, *_ in todo)
    log(f'[marginalize] {len(design.pairs("pair_spacing")) + len(design.pairs("pair_offset_matrix"))} pair scans, '
        f'{len(todo)} experiments to compute ({cost / 1e6:.2f} M forward passes) over {n_bg} backgrounds')
    if plan_only:
        for k, a, p, *_, st in todo:
            log(f'  {k:16s} {a or "":20s} {p or "":20s} {st}')
        return {'n_todo': len(todo), 'forward_passes': cost}
    if todo:
        pred = model()
        seqs = np.load(store.path / 'backgrounds' / 'sequences.npz')['sequences']
        bgs = np.ascontiguousarray(seqs[store.meta['background_rows']].astype(np.float32))
        for i, (k, a, p, *_) in enumerate(todo, 1):
            t0 = time.time()
            R.write(store, k, a, p, R.compute(design, k, a, p, pred, bgs))
            log(f'[marginalize] {i}/{len(todo)} {k} {a or ""} {p or ""} ({time.time() - t0:.0f} s)')

    cond = conditions(cfg, store.meta.get('tracks'))
    missing = [t for t in list(cond.a) + list(cond.b) if t not in store.meta.get('tracks', [])]
    if missing:
        raise ValueError(f'condition tracks not in the store: {missing}; it has {store.meta.get("tracks")}')
    ro = _readout(m)
    tabs = tables(store, design, cond, **ro)
    for scan, t in tabs.items():
        t.to_csv(out / f'cooperativity_{scan}.csv', index=False, float_format='%.6g')
    summ = summary(tabs)
    summ.to_csv(out / 'summary.csv', index=False, float_format='%.6g')
    rep = cfg.get('report', {})
    from .. import plotting as P
    P.style()
    figs = figures(store, design, cond, colors={k: rep[f'color_{k}'] for k in 'ab' if rep.get(f'color_{k}')},
                   sigma=float(m.get('heatmap_sigma', 1.0)), **ro)
    for name, fig in figs.items():
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'{name}.{ext}', bbox_inches='tight')
        plt.close(fig)
    log(f'[marginalize] tables and {len(figs)} figures written to {out}')
    return {'n_computed': len(todo), 'pairs': [list(p) for p in design.pairs('pair_spacing')],
            'pairs_heatmap': [list(p) for p in design.pairs('pair_offset_matrix')], 'conditions':
            {'a': {'label': cond.label_a, 'tracks': list(cond.a)}, 'b': {'label': cond.label_b, 'tracks': list(cond.b)}},
            'store': str(store.path), 'n_backgrounds': n_bg, **{k: str(v) for k, v in ro.items()}}
