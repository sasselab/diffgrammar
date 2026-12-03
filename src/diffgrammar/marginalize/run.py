"""
Inference half of the marginalization store: design -> plan() -> compute() -> files.

Deterministic throughout. An experiment already in the store is never recomputed; plan()
returns only what is missing, so adding a motif to the design and rerunning appends it.
Files are written atomically (temporary name, then rename), so an interrupted run never
leaves a partial file that looks finished.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .design import Design, realise
from .store import SUBDIR, Store, length_tag, stem

SCHEMA = 'diffgrammar-1'


def insert(backgrounds: np.ndarray, rows: np.ndarray, slots) -> np.ndarray:
    """
    Inputs (N, 4, L) for background rows `rows` with motifs set in. slots is a list of
    (starts (N,), one-hot (N, Lm, 4)); every slot is written at its start in its row.
    """
    x = backgrounds[rows]                       # fancy indexing copies, the backgrounds stay intact
    xt = x.transpose(0, 2, 1)
    r = np.arange(len(x))[:, None]
    for start, oh in slots:
        pos = start[:, None] + np.arange(oh.shape[1])[None, :]
        xt[r, pos] = oh
    return x


def _predict(predictor, backgrounds, rows, slots, batch_rows: int = 4096) -> np.ndarray:
    out = None
    for b0 in range(0, len(rows), batch_rows):
        b = slice(b0, min(b0 + batch_rows, len(rows)))
        y = predictor.predict(insert(backgrounds, rows[b], [(s[b], o[b]) for s, o in slots]))
        if out is None:
            out = np.zeros((y.shape[0], len(rows)) + y.shape[2:], np.float32)
        out[:, b] = y
    return out


def _scatter(shape, valid_idx, values):
    out = np.full((values.shape[0],) + shape + values.shape[2:], np.nan, np.float32)
    out[(slice(None),) + valid_idx] = values
    return out


def compute_background(predictor, backgrounds: np.ndarray) -> dict:
    y = predictor.predict(backgrounds)
    return dict(perbin_by_fold=y, tracks=np.array(predictor.tracks), members=np.array(predictor.members),
                kind='background', schema=SCHEMA)


def _realise_rows(seq, n_bg, seed, n_fill, fill_rows):
    if n_fill is None:
        return realise(seq, n_bg, seed)
    oh, chosen = realise(seq, n_fill, seed)
    return oh[fill_rows], chosen[fill_rows]


def compute(design: Design, kind: str, anchor: Optional[str], partner: Optional[str], predictor,
            backgrounds: np.ndarray, n_fill: Optional[int] = None, fill_rows=None) -> dict:
    """
    One experiment over every background row; returns the arrays of its file.

    Degenerate motifs are realised for n_fill rows (default: the number of backgrounds) and
    fill_rows of them are used. The draw for a row depends on how many rows are realised, so a
    check on a subset of a store's backgrounds passes the store's full row count as n_fill and
    the subset's positions as fill_rows to get the same bases the store run used.
    """
    geo = design.geometry
    n_bg = len(backgrounds)
    if n_fill is not None and (fill_rows is None or len(fill_rows) != n_bg):
        raise ValueError('n_fill needs fill_rows, one per background')
    a_seq = design.anchors[anchor] if anchor and anchor in design.anchors else None
    p_seq = design.partners[partner] if partner else None
    a_oh = _realise_rows(a_seq, n_bg, design.seed, n_fill, fill_rows)[0] if a_seq else None
    p_oh, p_fill = _realise_rows(p_seq, n_bg, design.seed, n_fill, fill_rows) if p_seq \
        else (None, np.zeros((n_bg, 0), np.uint8))
    geom = SUBDIR[kind]

    if geom == 'pair_spacing':
        # partner_single is shared by every anchor of one length; its anchor slot is the length tag
        if kind == 'partner_single':
            la = int(anchor[3:]) if anchor and anchor.startswith('len') else len(next(iter(design.anchors.values())))
            a_seq = None
        else:
            la = len(a_seq)
        lp = len(p_seq)
        a_st, p_st = geo.layout_spacing(la, lp)
        grid, axis = np.asarray(geo.spacings), 'distances'
        ok = a_st >= 0
        di, si = [v.ravel() for v in np.meshgrid(np.flatnonzero(ok), np.arange(n_bg), indexing='ij')]
        slots = []
        if kind in ('pairwise', 'anchor_single'):
            slots.append((a_st[di], a_oh[si]))
        if kind in ('pairwise', 'partner_single'):
            slots.append((p_st[di], p_oh[si]))
        shape, vidx = (len(grid), n_bg), (di, si)
        starts = {'starts_anchor': np.where(kind in ('pairwise', 'anchor_single'), a_st, -1).astype(np.int32),
                  'starts_partner': np.where(kind in ('pairwise', 'partner_single'), p_st, -1).astype(np.int32)}
        extra = {'anchor_len': la} if kind == 'partner_single' else {}
    elif geom == 'pair_offset_matrix':
        grid, axis = np.asarray(geo.offsets), 'scan_offsets'
        n = len(grid)
        a_st, _ = geo.layout_matrix(len(a_seq) if a_seq else 0, 0)
        _, p_st = geo.layout_matrix(0, len(p_seq) if p_seq else 0)
        if kind == 'pairwise_2d':
            xi, yi, si = [v.ravel() for v in np.meshgrid(np.arange(n), np.arange(n), np.arange(n_bg), indexing='ij')]
            slots = [(a_st[xi], a_oh[si]), (p_st[yi], p_oh[si])]
            shape, vidx = (n, n, n_bg), (xi, yi, si)
        else:
            oi, si = [v.ravel() for v in np.meshgrid(np.arange(n), np.arange(n_bg), indexing='ij')]
            slots = [(a_st[oi], a_oh[si])] if kind == 'anchor_only' else [(p_st[oi], p_oh[si])]
            shape, vidx = (n, n_bg), (oi, si)
        starts = {'starts_anchor': a_st, 'starts_partner': p_st}
        extra = {}
    else:
        raise NotImplementedError(geom)

    if any(np.any(s < 0) or np.any(s + o.shape[1] > geo.seq_len) for s, o in slots):
        raise ValueError(f'{kind} {anchor} {partner}: a motif falls outside the input')
    pred = _predict(predictor, backgrounds, si, slots)
    valid = np.zeros(shape, bool)
    valid[vidx] = True
    inserted_a = kind in ('pairwise', 'anchor_single', 'pairwise_2d', 'anchor_only')
    inserted_p = kind in ('pairwise', 'partner_single', 'pairwise_2d', 'partner_only')
    return dict(perbin_by_fold=_scatter(shape, vidx, pred), valid=valid, tracks=np.array(predictor.tracks),
                members=np.array(predictor.members), **{axis: grid.astype(np.int64)},
                partner_fill=p_fill if inserted_p else np.zeros((n_bg, 0), np.uint8), **starts,
                anchor=a_seq if inserted_a else '', motif=p_seq if inserted_p else '',
                anchor_name=anchor or '', partner_name=partner or '', kind=kind, geometry=geom,
                seed=design.seed, schema=SCHEMA, **extra)


def write(store: Store, kind, anchor, partner, arrays) -> Path:
    path = store.path / SUBDIR[kind] / f'{stem(kind, anchor, partner)}.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return path


def _items(design: Design, g: dict) -> List[tuple]:
    """The (kind, anchor, partner) experiments of one design group."""
    geom, A, P = g['geometry'], g.get('anchors', []), g.get('partners', [])
    if geom == 'pair_spacing':
        return [it for a in A for p in P for it in (('pairwise', a, p), ('anchor_single', a, p),
                                                   ('partner_single', length_tag(len(design.anchors[a])), p))]
    if geom == 'pair_offset_matrix':
        return [it for a in A for p in P for it in (('pairwise_2d', a, p), ('anchor_only', a, None),
                                                   ('partner_only', None, p))]
    raise NotImplementedError(geom)


def wanted(design: Design) -> List[tuple]:
    """Every (kind, anchor, partner) the design asks for, in group order, without duplicates."""
    seen, out = set(), []
    for g in design.groups:
        for it in _items(design, g):
            if it not in seen:
                seen.add(it)
                out.append(it)
    return out


def status(store: Store, design: Design, kind, anchor, partner) -> str:
    """'current' or 'missing'; a file written for other motif sequences is 'stale' and is recomputed."""
    f = store.file(kind, anchor, partner)
    if not f.exists():
        return 'missing'
    d = np.load(f, allow_pickle=True)
    want = {'anchor': design.anchors.get(anchor, '') if kind in ('pairwise', 'anchor_single', 'pairwise_2d', 'anchor_only')
            else '', 'motif': design.partners.get(partner, '') if kind != 'anchor_single' and partner else ''}
    if any(k in d.files and str(d[k]) != v for k, v in want.items() if v):
        return 'stale'
    return 'current'


def plan(store: Store, design: Design) -> List[tuple]:
    return [(*w, st) for w in wanted(design) if (st := status(store, design, *w)) in ('missing', 'stale')]


def passes(design: Design, kind, anchor, partner, n_bg: int, n_members: int) -> int:
    """Forward passes an experiment costs, for the dry-run estimate."""
    geo, geom = design.geometry, SUBDIR[kind]
    if geom == 'pair_spacing':
        la = int(anchor[3:]) if kind == 'partner_single' else len(design.anchors[anchor])
        rows = int((geo.layout_spacing(la, len(design.partners[partner]))[0] >= 0).sum())
    else:
        rows = len(geo.offsets) ** (2 if kind == 'pairwise_2d' else 1)
    return rows * n_bg * n_members


def init_store(path, design: Design, predictor, backgrounds_npz, metadata_csv, background_types,
               prediction_space: str, figure_background: Optional[str] = None,
               readout: Optional[dict] = None) -> Store:
    """Create a store: copy the backgrounds in, predict them once, write store.json."""
    path = Path(path)
    (path / 'backgrounds').mkdir(parents=True, exist_ok=True)
    seqs = np.load(backgrounds_npz)['sequences'].astype(np.float32)
    meta = pd.read_csv(metadata_csv)
    np.savez_compressed(path / 'backgrounds' / 'sequences.npz', sequences=seqs)
    meta.to_csv(path / 'backgrounds' / 'sequence_metadata.csv', index=False)
    rows = meta.index[meta['type'].isin(background_types)].tolist()
    store_json = {'description': 'In silico marginalization store written by diffgrammar.',
                  'prediction_space': prediction_space, 'tracks': list(predictor.tracks),
                  'members': list(predictor.members), 'background_rows': rows,
                  'figure_background': figure_background, 'readout': readout or {},
                  'design': design.to_dict(), 'schema': SCHEMA}
    (path / 'store.json').write_text(json.dumps(store_json, indent=2) + '\n')
    (path / 'pair_spacing').mkdir(exist_ok=True)
    np.savez_compressed(path / 'pair_spacing' / 'background.npz', **compute_background(predictor, seqs[rows]))
    return Store(path)
