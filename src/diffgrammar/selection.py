"""
Which regions a run kept and why the others were left out, in one table every project can fill.

    coord, set_name, contrast, stage        the region, and the filter that removed it ('Included' when it was kept)
    meas_a, meas_b, meas_diff               measured signal of each condition and B - A, where known
    pred_a, pred_b, pred_diff, log2fc       the same predicted, and the fold change the selection used

Any other numeric column is kept too, so it can colour a figure. The table is read from <out_dir>/regions.parquet
(or .csv), which a project with its own selection writes and `diffgrammar export` copies; without one it is built from
the `candidates.csv` of the attribute step, the stages following from the settings recorded beside it. 'Included' always
means the region reached seqlet calling, so it is taken from thresholds.csv and the counts match the run. The filters
are listed in the order they apply, each region counted at the first it fails, as in `attribute.select_regions`.

A project that scores shuffled sequences can add <out_dir>/selection_null.parquet: contrast, condition, value and cut,
the predicted signal of each sequence and the cutoff of its model. Figures then draw peaks against that null.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

INCLUDED = 'Included'
OTHER = 'Other filters'
VALUES = ['meas_a', 'meas_b', 'meas_diff', 'pred_a', 'pred_b', 'pred_diff', 'log2fc']
OUTCOMES = ['Seqlet called', 'Above the cut, run too short', 'No position above the cut']


def candidate_files(cfg: dict) -> List[Path]:
    """The candidates.csv of a run: beside the attributions, one per fold below them, or one level above them."""
    roots = [Path(cfg['attribute']['out_dir'])] if cfg.get('attribute', {}).get('out_dir') else []
    if cfg.get('attributions', {}).get('root'):
        roots.append(Path(cfg['attributions']['root']))
    for r in roots:
        for found in ([r / 'candidates.csv'], sorted(r.glob('*/candidates.csv')), [r.parent / 'candidates.csv']):
            found = [f for f in found if f.exists()]
            if found:
                return found
    return []


def _settings(folder: Path) -> dict:
    """The thresholds of a selection from the config.json beside its candidates; {} when it records none."""
    f = folder / 'config.json'
    if not f.exists():
        return {}
    d = json.loads(f.read_text())
    s = d.get('selection') if isinstance(d.get('selection'), dict) else {}
    pf = d.get('prediction_filters') if isinstance(d.get('prediction_filters'), dict) else {}
    pick = lambda *keys: next((v for src in (s, d, pf) for k in keys if isinstance(v := src.get(k), (int, float))), None)  # noqa: E731
    frac = pick('min_pred_frac', 'pred_frac', 'min_frac')
    if frac is None and isinstance(pf.get('magnitude'), str):      # written out as a rule: '|pred| >= 0.4 * |meas|'
        m = re.search(r'>=\s*([0-9.]+)\s*\*', pf['magnitude'])
        frac = float(m.group(1)) if m else None
    return {'lfc': pick('lfc', 'lfc_thresh'), 'fdr': pick('fdr', 'fdr_thresh'), 'min_signal': pick('min_signal'), 'min_pred_frac': frac}


def from_candidates(c: pd.DataFrame, contrast, settings: dict, kept: pd.DataFrame) -> pd.DataFrame:
    """
    The region table of one contrast from a candidates table. Column names follow the attribute step (meas_a, pred_a,
    log2fc, q), or carry the condition labels instead of a / b. kept: thresholds.csv, what reached seqlet calling.
    """
    la, lb = contrast.label_a.lower(), contrast.label_b.lower()

    def col(*names):
        return next((pd.to_numeric(c[n], errors='coerce') for n in names if n in c), None)
    out = pd.DataFrame({'coord': c['chrom'].astype(str) + ':' + c['start'].astype(str) + '-' + c['end'].astype(str),
                        'set_name': c['class'].astype(str), 'contrast': contrast.name})
    ma, mb = col('meas_a', f'meas_{la}'), col('meas_b', f'meas_{lb}')
    pa, pb = col('pred_a', f'pred_{la}'), col('pred_b', f'pred_{lb}')
    if ma is not None and mb is not None:
        out['meas_a'], out['meas_b'], out['meas_diff'] = ma, mb, mb - ma
    if pa is not None and pb is not None:
        out['pred_a'], out['pred_b'], out['pred_diff'] = pa, pb, pb - pa
    lfc = col('log2fc', f'log2fc_{lb}_over_{la}')
    if lfc is None and f'log2fc_{la}_over_{lb}' in c:
        lfc = -col(f'log2fc_{la}_over_{lb}')
    if lfc is not None:
        out['log2fc'] = lfc

    filters = []
    if settings.get('lfc') is not None and lfc is not None:
        filters.append(('Below the fold-change cut', lfc.abs() < settings['lfc']))
    q = col('q', 'qval')
    if settings.get('fdr') is not None and q is not None and q.notna().any():
        filters.append(('Not consistent across tracks', q > settings['fdr']))
    signal = col('signal')
    if signal is None:
        signal = out[['meas_a', 'meas_b']].max(axis=1) if 'meas_a' in out else \
            (out[['pred_a', 'pred_b']].max(axis=1) if 'pred_a' in out else None)
    if settings.get('min_signal') is not None and signal is not None:
        filters.append(('Below the signal floor', signal < settings['min_signal']))
    if 'meas_diff' in out and 'pred_diff' in out:
        filters.append(('Opposite direction', np.sign(out['pred_diff']) != np.sign(out['meas_diff'])))
        if settings.get('min_pred_frac') is not None:
            filters.append(('Insufficient magnitude', out['pred_diff'].abs() < settings['min_pred_frac'] * out['meas_diff'].abs()))
    stage = pd.Series(np.select([m.to_numpy(bool) for _, m in filters], [n for n, _ in filters], OTHER) if filters else OTHER,
                      index=out.index, dtype=object)
    keys = set(zip(kept['set_name'], kept['coord']))
    stage[[k in keys for k in zip(out['set_name'], out['coord'])]] = INCLUDED
    out['stage'] = stage
    return out


def region_table(cfg: dict, thresholds: pd.DataFrame, contrast) -> Optional[pd.DataFrame]:
    """The run's region table (see the module docstring), or None when it has none."""
    out = Path(cfg['run']['out_dir'])
    for f, read in ((out / 'regions.parquet', pd.read_parquet), (out / 'regions.csv', pd.read_csv)):
        if f.exists():
            return read(f)
    files = candidate_files(cfg)
    if not files:
        return None
    settings = _settings(files[0].parent)
    frames = [from_candidates(pd.read_csv(f), contrast, settings, thresholds[thresholds['contrast'] == contrast.name])
              for f in files]
    return pd.concat(frames, ignore_index=True)


def stage_counts(table: pd.DataFrame) -> pd.DataFrame:
    """contrast, set_name, stage, regions; the stages keep the order they first appear in, 'Included' last."""
    t = table[table['stage'].notna()]
    return t.groupby(['contrast', 'set_name', 'stage'], sort=False).size().rename('regions').reset_index()


def stage_order(counts: pd.DataFrame) -> List[str]:
    """The stages in the order they apply, however rows happen to be sorted: known filters, then others, then 'Included'."""
    known = ['Below the fold-change cut', 'Not consistent across tracks', 'Below the signal floor', 'Opposite direction',
             'Insufficient magnitude']
    seen = list(dict.fromkeys(counts['stage']))
    rest = [s for s in seen if s not in known and s not in (OTHER, INCLUDED)]
    return [s for s in known if s in seen] + rest + [s for s in (OTHER, INCLUDED) if s in seen]


def null_table(cfg: dict) -> Optional[pd.DataFrame]:
    """The predicted signal of shuffled sequences (see the module docstring), or None."""
    f = Path(cfg['run']['out_dir']) / 'selection_null.parquet'
    return pd.read_parquet(f) if f.exists() else None


def contrast_thresholds(thresholds: pd.DataFrame) -> pd.DataFrame:
    """
    thresholds.csv as one row per region and contrast: the 'diff' track's record when the run called several tracks
    (contrast.TRACKS), whose budget and cut are the contrast's and whose seqlets are the differential ones; every row
    otherwise (one track, or a run before tracks were stored). A run without a 'diff' track keeps its first track.
    """
    if 'track' not in thresholds or thresholds['track'].nunique() <= 1:
        return thresholds
    track = 'diff' if (thresholds['track'] == 'diff').any() else thresholds['track'].iloc[0]
    return thresholds[thresholds['track'] == track].reset_index(drop=True)


def seqlet_outcomes(thresholds: pd.DataFrame) -> pd.Series:
    """Per record of thresholds.csv: a seqlet was called, positions passed the cut but no run was long enough, or none did."""
    return pd.Series(np.select([thresholds['n_seqlets'] > 0, thresholds['n_above_cut'] > 0], OUTCOMES[:2], OUTCOMES[2]),
                     index=thresholds.index)


def region_values(table: Optional[pd.DataFrame], contrast_name: str) -> pd.DataFrame:
    """
    One row per (set_name, coord), one column per value and contrast: 'meas_diff|ATAC'. A figure of one contrast can then
    be coloured by the measurement of another. Every numeric column of the table is offered, not only the known ones.
    """
    if table is None or table.empty:
        return pd.DataFrame(columns=['set_name', 'coord'])
    cols = [c for c in table.columns if c not in ('coord', 'set_name', 'contrast', 'stage')
            and pd.api.types.is_numeric_dtype(table[c])]
    wide = table.drop_duplicates(['set_name', 'coord', 'contrast']).pivot(index=['set_name', 'coord'], columns='contrast', values=cols)
    wide.columns = [f'{v}|{c}' for v, c in wide.columns]
    return wide.dropna(axis=1, how='all').reset_index()
