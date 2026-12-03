"""
Attributions of a two-condition contrast, written where the pipeline reads them.

`diffgrammar attribute CONFIG` (or `run(cfg)`) picks the regions a model separates between two conditions, attributes
each condition and writes one npz per region in the layout of the `peak_npz` adapter, so `diffgrammar pipeline` runs on
the output unchanged.

Conditions
    A condition is a group of the model's output tracks, given in [attribute] the way a contrast is: `a`, `b` (track
    lists) or `a_prefixes`, `b_prefixes`, and `label_a`, `label_b`. Its target is the model's signal summed over the
    readout bins in signal space and averaged over the condition's tracks,

        F_c(x) = mean over tracks t of c of  sum over bins of  transform(model(x)[t, bin])

    `transform` undoes the model's output transform so the target is in signal space: 'pow2m1' (2^y - 1) for a model
    of log2(x + 1) coverage, such as a Borzoi-type model; 'sigmoid' for a classifier's logits; 'exp' for natural-log
    outputs; 'identity' for none.

Attributions (`integrated_gradients`)
    Integrated gradients from a uniform 0.25 reference at `n_steps` points of [0, 1] with captum's riemann_trapezoid
    weights (1 / n_steps each, the first and last halved), raw gradients (multiply_by_inputs=False): the same numbers
    as captum's IntegratedGradients with those settings (tests/test_attribute.py checks it against captum), computed
    here so one pass serves both conditions. At each position the mean over the four bases is subtracted: the hypothetical
    attributions, every base scored. Times the one-hot input they are the contributions, and a condition's
    contributions sum to F_c(x) - F_c(reference) up to the integration error (`completeness` in the metadata).
    IG is linear in its target, so attributing F_c gives exactly the mean of the per-track attributions of c's
    tracks, so one pass serves both conditions.

    How many steps are enough depends on the model: 100 suffice for a Borzoi-based coverage model, while the 200 bp
    Enformer-trunk classifier of the HepG2 vs K562 tutorial needs 2,000 (at 200 its contrast attributions are 19% off
    a 4,000-step reference). So every run first checks its own step count (`convergence`): on `check_regions`
    regions it compares n_steps with 2 n_steps and records the difference in config.json, with a warning when the
    median relative L1 of the contrast attributions is above `check_tolerance`.

Regions (`select_regions`)
    Chosen from a table of candidate regions (chrom, start, end, optionally summit) with an
    optional measured value per track (columns named by track):
    - held-out chromosomes only (`holdout_chroms`), so no region is attributed by a model that trained on it;
    - the measured effect, log2((m_b + pseudocount) / (m_a + pseudocount)) of each condition's mean measured signal,
      at least `lfc` in size;
    - consistency: Welch's t-test across each condition's member tracks, BH over regions, q at most `fdr`. Only when
      both conditions have two tracks or more; with one track each there is nothing to test;
    - a signal floor: the stronger condition's measured signal at least `min_signal`;
    - the model reproduces the difference: the predicted F_b - F_a has the measured sign and at least `min_pred_frac`
      of its size, so the attributions explain a difference the model gets right.
    Without measured values the regions are chosen on the predicted effect alone, which the metadata records. A kept
    region is `<label>_high` for the condition it favours.

One condition (`tracks`, or `b` without `a`)
    Each track on its own, no comparison: the target is F_b alone, one attribution per region, and a region is kept
    when the track's measured signal (where the table has it) is at least `min_signal` and its predicted signal at
    least `min_pred`, as `<label>_active`. `lfc`, `fdr` and `min_pred_frac` do not apply. With `tracks` listing
    several, the pipeline runs each as its own run (config.for_track).

Output, under `out_dir` (default: the [attributions] root, so the pipeline reads it as is)
    candidates.csv                 every candidate on the held-out chromosomes, its statistics and whether it was kept
    config.json                    conditions, selection, IG settings and model
    <group>/peaks/<chrom>_<centre>.npz
        hypothetical, attributions (2, L, 4)   condition a then b; hypothetical, and the contributions
        sequence      (4, L) uint8
        predicted, reference, measured  (2,)   F_c(x), F_c(reference), each condition's mean measured signal
        celltypes     (2,)                     label_a, label_b: the track names a downstream contrast uses
        metadata                               JSON: region, class, statistics, completeness, settings
    Regions already written are skipped, so a run can be resumed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

DEFAULTS = {'n_steps': 200, 'chunk': 50, 'batch_regions': 8, 'transform': 'pow2m1', 'bins': None,
            'lfc': 1.0, 'fdr': 0.05, 'min_signal': 0.0, 'min_pred_frac': 0.4, 'min_pred': 0.0, 'pseudocount': 1.0,
            'n_max': None, 'seed': 0, 'member': 0, 'group': 'heldout', 'holdout_chroms': None,
            'check_regions': 32, 'check_tolerance': 0.03}
TRANSFORMS = ('identity', 'pow2m1', 'sigmoid', 'exp')


# -- the target -------------------------------------------------------------------------------------

def signal(y, transform: str):
    """Model output to signal space; works on torch tensors and numpy arrays."""
    if transform == 'identity':
        return y
    is_np = isinstance(y, np.ndarray)
    if transform == 'pow2m1':
        return np.exp2(y) - 1.0 if is_np else y.exp2() - 1.0
    if transform == 'exp':
        return np.exp(y) if is_np else y.exp()
    if transform == 'sigmoid':
        return 1.0 / (1.0 + np.exp(-y)) if is_np else y.sigmoid()
    raise ValueError(f'transform must be one of {TRANSFORMS}, not {transform!r}')


class Target:
    """F_a and F_b from a model output (N, tracks, bins) or (N, tracks): (N, 2); F_b alone, (N, 1), without A columns."""

    def __init__(self, cols_a: Sequence[int], cols_b: Sequence[int], transform: str = 'pow2m1', bins=None):
        if transform not in TRANSFORMS:
            raise ValueError(f'transform must be one of {TRANSFORMS}, not {transform!r}')
        self.cols = [list(cols_a), list(cols_b)] if len(cols_a) else [list(cols_b)]
        self.transform = transform
        self.bins = slice(*bins) if bins is not None else slice(None)

    def __call__(self, out):
        if out.ndim == 2:
            out = out[..., None]
        y = signal(out[..., self.bins], self.transform).sum(-1)            # (N, tracks)
        cols = [y[:, c].mean(1) for c in self.cols]
        if isinstance(y, np.ndarray):
            return np.stack(cols, 1)
        import torch
        return torch.stack(cols, 1)


# -- integrated gradients ---------------------------------------------------------------------------

def integrated_gradients(forward: Callable, x: np.ndarray, target: Target, n_steps: int = 200, chunk: int = 50,
                         device: str = 'cpu'):
    """
    Hypothetical attributions of both conditions (of the one, for a single target) for one-hot inputs x (N, 4, L).

    Returns hypothetical (N, K, L, 4), F(x) (N, K) and F(reference) (K,), K the target's conditions (2, or 1). `forward` maps (M, 4, L) to the model's full
    output (M, tracks, bins); the interpolation is batched over regions and `chunk` steps at a time.
    """
    import torch
    xt = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)
    n, _, L = xt.shape
    base = torch.full((1, 4, L), 0.25, device=device)
    alphas = torch.linspace(0, 1, n_steps, device=device)
    deltas = torch.full((n_steps,), 1.0 / n_steps, device=device)
    deltas[0] /= 2
    deltas[-1] /= 2
    k_out = len(target.cols)
    acc = torch.zeros(k_out, n, 4, L, device=device)
    for s0 in range(0, n_steps, chunk):
        a, w = alphas[s0:s0 + chunk], deltas[s0:s0 + chunk]
        s = len(a)
        inp = (base.unsqueeze(1) + a.view(1, s, 1, 1) * (xt.unsqueeze(1) - base.unsqueeze(1)))
        inp = inp.reshape(n * s, 4, L).requires_grad_(True)
        out = target(forward(inp))                                          # (n s, K)
        for c in range(k_out):
            g, = torch.autograd.grad(out[:, c].sum(), inp, retain_graph=c < k_out - 1)
            acc[c] += (g.view(n, s, 4, L) * w.view(1, s, 1, 1)).sum(1)
        del inp, out
    with torch.no_grad():
        fx = target(forward(xt)).double().cpu().numpy()
        fr = target(forward(base)).double().cpu().numpy()[0]
    hyp = acc - acc.mean(dim=2, keepdim=True)                               # mean over the four bases
    return hyp.permute(1, 0, 3, 2).double().cpu().numpy(), fx, fr


def predict_targets(forward: Callable, x: np.ndarray, target: Target, batch: int = 512, device: str = 'cpu'):
    """F_a and F_b (N, 2) without gradients."""
    import torch
    out = []
    with torch.no_grad():
        for k in range(0, len(x), batch):
            xt = torch.as_tensor(np.ascontiguousarray(x[k:k + batch]), dtype=torch.float32, device=device)
            out.append(target(forward(xt)).double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(target.cols)))


def convergence(forward: Callable, x: np.ndarray, target: Target, n_steps: int, chunk: int = 50,
                batch: int = 8, device: str = 'cpu') -> dict:
    """
    How far n_steps is from 2 n_steps on these inputs, for the contrast (b minus a) contributions, or B's own for a
    single target: the median and 90th percentile of the per-region relative L1 difference, the median per-region
    correlation, and the share of regions whose contributions sum to within 5% of F_b - F_a (F_b) at each step count.
    """
    single = len(target.cols) == 1

    def contrast(n):
        cs, ds = [], []
        for k in range(0, len(x), batch):
            h, fx, fr = integrated_gradients(forward, x[k:k + batch], target, n, chunk, device)
            c = h * x[k:k + batch].transpose(0, 2, 1)[:, None]
            cs.append(c[:, 0] if single else c[:, 1] - c[:, 0])
            ds.append((fx - fr)[:, 0] if single else (fx - fr) @ np.array([-1.0, 1.0]))
        return np.concatenate(cs), np.concatenate(ds)
    lo, d = contrast(n_steps)
    hi, _ = contrast(2 * n_steps)
    l1 = np.abs(lo - hi).sum(axis=(1, 2)) / np.maximum(np.abs(hi).sum(axis=(1, 2)), 1e-12)
    r = [np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(lo, hi)]
    ok = np.abs(d) > 1e-9
    within = lambda c: float(np.mean(np.abs(c.sum(axis=(1, 2))[ok] / d[ok] - 1) <= 0.05)) if ok.any() else None
    return {'n_steps': n_steps, 'against': 2 * n_steps, 'n_regions': len(x),
            'relative_l1_median': float(np.median(l1)), 'relative_l1_p90': float(np.percentile(l1, 90)),
            'r_median': float(np.median(r)), 'complete_5pct': within(lo), 'complete_5pct_at_2n': within(hi)}


def model_from_predictor(pred, member: int = 0):
    """(forward, output column per track, device) of one member of a TorchEnsemble-like predictor."""
    m = pred.models[member]
    transform = getattr(pred, 'transform', None)

    def forward(x):
        y = m(x)
        return transform(y) if transform is not None else y

    cols = dict(zip(pred.tracks, pred.idx))
    return forward, cols, pred.device


# -- regions ----------------------------------------------------------------------------------------

def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        from scipy.stats import false_discovery_control
        q[ok] = false_discovery_control(p[ok])
    return q


def select_regions(regions: pd.DataFrame, predicted: np.ndarray, contrast, settings: dict) -> pd.DataFrame:
    """
    The candidates with their statistics, `selected` and `class` (see the module docstring). `predicted` holds F_a
    and F_b per region (N, 2); measured columns are the contrast's track names, where present.
    """
    s = {**DEFAULTS, **settings}
    if not list(contrast.a):                         # one condition (Contrast.single)
        return _select_single(regions, predicted, contrast, s)
    out = regions.copy()
    out['pred_a'], out['pred_b'] = predicted[:, 0], predicted[:, 1]
    out['pred_diff'] = out['pred_b'] - out['pred_a']
    has_meas = all(t in regions.columns for t in list(contrast.a) + list(contrast.b))
    if has_meas:
        A, B = regions[list(contrast.a)].to_numpy(float), regions[list(contrast.b)].to_numpy(float)
        out['meas_a'], out['meas_b'] = A.mean(1), B.mean(1)
        out['meas_diff'] = out['meas_b'] - out['meas_a']
        pc = s['pseudocount']
        out['log2fc'] = np.log2((out['meas_b'] + pc) / (out['meas_a'] + pc))
        if A.shape[1] >= 2 and B.shape[1] >= 2:
            from scipy.stats import ttest_ind
            p = ttest_ind(B, A, axis=1, equal_var=False).pvalue
            out['q'] = _bh(np.where(np.isfinite(p), p, 1.0))
            consistent = out['q'] <= s['fdr']
        else:
            out['q'] = np.nan
            consistent = pd.Series(True, index=out.index)
        keep = ((out['log2fc'].abs() >= s['lfc']) & consistent
                & (out[['meas_a', 'meas_b']].max(axis=1) >= s['min_signal'])
                & (np.sign(out['pred_diff']) == np.sign(out['meas_diff']))
                & (out['pred_diff'].abs() >= s['min_pred_frac'] * out['meas_diff'].abs()))
        direction = np.sign(out['log2fc'])
        out['selection'] = 'measured'
    else:
        pc = s['pseudocount']
        out['log2fc'] = np.log2((out['pred_b'].clip(lower=0) + pc) / (out['pred_a'].clip(lower=0) + pc))
        keep = (out['log2fc'].abs() >= s['lfc']) & (out[['pred_a', 'pred_b']].max(axis=1) >= s['min_signal'])
        direction = np.sign(out['log2fc'])
        out['selection'] = 'predicted'
    out['class'] = np.select([direction > 0, direction < 0], [f'{contrast.label_b}_high', f'{contrast.label_a}_high'],
                             'none')
    out['selected'] = keep.to_numpy()
    if s['n_max']:
        rng = np.random.default_rng(s['seed'])
        for cls in out.loc[out['selected'], 'class'].unique():
            ix = out.index[out['selected'] & (out['class'] == cls)]
            if len(ix) > s['n_max']:
                out.loc[rng.permutation(ix)[s['n_max']:], 'selected'] = False
    return out


def _select_single(regions: pd.DataFrame, predicted: np.ndarray, contrast, s: dict) -> pd.DataFrame:
    """
    One condition: kept where the measured signal (the mean of B's measured columns, where the table has them) is at
    least min_signal and the predicted signal F_b at least min_pred; at most n_max of them, drawn at random.
    """
    out = regions.copy()
    out['pred_b'] = predicted[:, 0]
    keep = out['pred_b'] >= s['min_pred']
    if all(t in regions.columns for t in contrast.b):
        out['meas_b'] = regions[list(contrast.b)].to_numpy(float).mean(1)
        keep &= out['meas_b'] >= s['min_signal']
        out['selection'] = 'measured'
    else:
        out['selection'] = 'predicted'
    out['class'] = np.where(keep, f'{contrast.label_b}_active', 'none')
    out['selected'] = keep.to_numpy()
    if s['n_max'] and keep.sum() > s['n_max']:
        rng = np.random.default_rng(s['seed'])
        out.loc[rng.permutation(out.index[out['selected']])[s['n_max']:], 'selected'] = False
    return out


def windows(regions: pd.DataFrame, genome: str, seq_len: int) -> tuple:
    """One-hot (N, 4, seq_len) centred on each region's summit (or centre); and which regions fit their chromosome."""
    from pyfaidx import Fasta
    from .sequence import one_hot
    fa = Fasta(genome)
    centre = (regions['summit'] if 'summit' in regions else (regions['start'] + regions['end']) // 2).to_numpy(int)
    x = np.zeros((len(regions), 4, seq_len), np.float32)
    ok = np.ones(len(regions), bool)
    for k, (c, m) in enumerate(zip(regions['chrom'], centre)):
        lo = m - seq_len // 2
        if lo < 0 or lo + seq_len > len(fa[c]):
            ok[k] = False
            continue
        x[k] = one_hot(str(fa[c][lo:lo + seq_len])).T
    return x, ok, centre


# -- the step ---------------------------------------------------------------------------------------

def settings_of(cfg: dict, need_predictor: bool = True) -> dict:
    a = dict(cfg.get('attribute', {}))
    m = cfg.get('marginalize', {})
    a.setdefault('predictor', m.get('predictor'))
    a.setdefault('predictor_kwargs', m.get('predictor_kwargs', {}))
    a.setdefault('out_dir', cfg.get('attributions', {}).get('root'))
    for k in ('predictor', 'regions', 'genome', 'seq_len', 'out_dir'):
        if not a.get(k) and (k != 'predictor' or need_predictor):
            raise ValueError(f'[attribute] needs `{k}`')
    return {**DEFAULTS, **a}


def finished(cfg: dict) -> bool:
    """True when the attribution directory holds a completed run (its config.json records the completeness)."""
    f = Path(settings_of(cfg, need_predictor=False)['out_dir']) / 'config.json'
    return f.exists() and 'completeness' in json.loads(f.read_text())


def run(cfg: dict, max_regions: Optional[int] = None, select_only: bool = False, predictor=None, log=print) -> dict:
    """
    The attribute step. `predictor` (a TorchEnsemble-like object: `models`, `tracks`, `idx`, `device`) replaces the
    config's predictor factory, so a model built in Python needs no factory file.
    """
    from .contrast import Contrast
    from .marginalize import load_predictor
    s = settings_of(cfg, need_predictor=predictor is None)
    out = Path(s['out_dir'])
    peaks_dir = out / s['group'] / 'peaks'
    peaks_dir.mkdir(parents=True, exist_ok=True)
    pred = predictor if predictor is not None else load_predictor(s['predictor'], **(s['predictor_kwargs'] or {}))
    forward, cols, device = model_from_predictor(pred, s['member'])
    contrast = Contrast.from_config('attribute', s, tracks=list(cols))
    missing = [t for t in list(contrast.a) + list(contrast.b) if t not in cols]
    if missing:
        raise ValueError(f'[attribute] tracks not in the model: {missing}; it has {list(cols)}')
    target = Target([cols[t] for t in contrast.a], [cols[t] for t in contrast.b], s['transform'], s['bins'])

    regions = pd.read_csv(s['regions'])
    if s['holdout_chroms']:
        regions = regions[regions['chrom'].isin(s['holdout_chroms'])]
    else:
        log('[attribute] no holdout_chroms: regions may include ones the model trained on')
    regions = regions.reset_index(drop=True)
    x, ok, centre = windows(regions, s['genome'], int(s['seq_len']))
    regions, x, centre = regions[ok].reset_index(drop=True), x[ok], centre[ok]
    t0 = time.time()
    predicted = predict_targets(forward, x, target, device=device)
    cand = select_regions(regions, predicted, contrast, s)
    cand['centre'] = centre
    cand.to_csv(out / 'candidates.csv', index=False, float_format='%.6g')
    sel = cand.index[cand['selected']]
    if max_regions:
        sel = sel[:max_regions]
    counts = cand.loc[sel, 'class'].value_counts().to_dict()
    log(f'[attribute] {len(cand)} candidates on {s["holdout_chroms"] or "all chromosomes"} '
        f'({cand["selection"].iloc[0] if len(cand) else "-"} selection), kept {counts}, '
        f'predicted in {time.time() - t0:.0f} s')
    conditions = {'b': {'label': contrast.label_b, 'tracks': list(contrast.b)}}
    if not contrast.single:
        conditions = {'a': {'label': contrast.label_a, 'tracks': list(contrast.a)}, **conditions}
    labels = [contrast.label_b] if contrast.single else [contrast.label_a, contrast.label_b]
    keys = ('min_signal', 'min_pred', 'n_max') if contrast.single else (
        'lfc', 'fdr', 'min_signal', 'min_pred_frac', 'pseudocount', 'n_max')
    info = {'conditions': conditions,
            'ig_target': f'mean over a condition\'s tracks of sum over bins of {s["transform"]}(model output)',
            'transform': s['transform'], 'bins': s['bins'], 'baseline': 'uniform 0.25', 'n_steps': s['n_steps'],
            'integration': 'riemann_trapezoid, captum step sizes (1/n, first and last halved)',
            'multiply_by_inputs': False, 'hypothetical': 'path-averaged gradient minus its mean over the 4 bases',
            'predictor': s['predictor'] if predictor is None else type(predictor).__name__,
            'predictor_kwargs': s['predictor_kwargs'] if predictor is None else {}, 'member': s['member'],
            'holdout_chroms': s['holdout_chroms'], 'seq_len': int(s['seq_len']), 'genome': s['genome'],
            'selection': {k: s[k] for k in keys},
            'regions': s['regions'], 'n_candidates': len(cand), 'kept': counts}
    (out / 'config.json').write_text(json.dumps(info, indent=2, default=str) + '\n')
    if select_only:
        return info

    if s['check_regions'] and len(sel):
        rng = np.random.default_rng(s['seed'])
        pick = rng.choice(np.asarray(sel), min(int(s['check_regions']), len(sel)), replace=False)
        conv = convergence(forward, x[pick], target, int(s['n_steps']), int(s['chunk']), device=device)
        info['convergence'] = conv
        (out / 'config.json').write_text(json.dumps(info, indent=2, default=str) + '\n')
        warn = conv['relative_l1_median'] > s['check_tolerance']
        log(f'[attribute] {"WARNING: " if warn else ""}{conv["n_steps"]} vs {conv["against"]} steps on '
            f'{conv["n_regions"]} regions: relative L1 median {conv["relative_l1_median"]:.3f} '
            f'(90th {conv["relative_l1_p90"]:.3f}), r {conv["r_median"]:.4f}, complete within 5% '
            f'{conv["complete_5pct"]:.2f}' + ('; raise n_steps' if warn else ''))
    todo = [i for i in sel if not (peaks_dir / f'{cand.at[i, "chrom"]}_{int(cand.at[i, "centre"])}.npz').exists()]
    log(f'[attribute] integrated gradients for {len(todo)} regions ({len(sel) - len(todo)} already written), '
        f'{s["n_steps"]} steps, ' + ('one condition' if contrast.single else 'both conditions per pass'))
    ratios, t0 = [], time.time()
    for b0 in range(0, len(todo), int(s['batch_regions'])):
        ix = todo[b0:b0 + int(s['batch_regions'])]
        xb = x[ix]
        hyp, fx, fr = integrated_gradients(forward, xb, target, int(s['n_steps']), int(s['chunk']), device)
        for k, i in enumerate(ix):
            row = cand.loc[i]
            contrib = hyp[k] * xb[k].T[None]
            sums = contrib.sum(axis=(1, 2))
            delta = fx[k] - fr
            ratio = [float(sm / d) if abs(d) > 1e-9 else float('nan') for sm, d in zip(sums, delta)]
            ratios.extend(ratio)
            stem = f'{row.chrom}_{int(row.centre)}'
            meta = {'peak_id': stem, 'chrom': row.chrom, 'start': int(row.start), 'end': int(row.end),
                    'summit': int(row.centre), 'fold': s['group'], 'class': row['class'],
                    **({'pred_b': float(row.pred_b), 'meas_b': float(row.meas_b) if 'meas_b' in cand else None}
                       if contrast.single else
                       {'log2fc': float(row.log2fc), 'q': None if pd.isna(row.get('q', np.nan)) else float(row.q),
                        'pred_diff': float(row.pred_diff),
                        'meas_diff': float(row.meas_diff) if 'meas_diff' in cand else None}),
                    'completeness': ratio, 'celltypes': labels, **info}
            meta.pop('kept', None)
            np.savez_compressed(
                peaks_dir / f'{stem}.npz',
                hypothetical=hyp[k].astype(np.float32), attributions=contrib.astype(np.float32),
                sequence=xb[k].astype(np.uint8), predicted=fx[k].astype(np.float32),
                reference=fr.astype(np.float32),
                measured=np.array([row.get('meas_b', np.nan)] if contrast.single else
                                  [row.get('meas_a', np.nan), row.get('meas_b', np.nan)], np.float32),
                celltypes=np.array(labels),
                metadata=np.array(json.dumps(meta, default=str)))
        done = min(b0 + len(ix), len(todo))
        if done == len(ix) or done % 500 < len(ix) or done == len(todo):
            rate = (time.time() - t0) / done
            log(f'[attribute] {done}/{len(todo)}  {rate:.2f} s/region  eta {(len(todo) - done) * rate / 60:.0f} min')
    r = np.asarray(ratios, float)
    r = r[np.isfinite(r)]
    info['completeness'] = {'median': float(np.median(r)) if len(r) else None,
                            'within_10pct': float(np.mean(np.abs(r - 1) <= 0.1)) if len(r) else None}
    (out / 'config.json').write_text(json.dumps(info, indent=2, default=str) + '\n')
    log(f'[attribute] done; completeness ratio median {info["completeness"]["median"]}, '
        f'within 10% for {info["completeness"]["within_10pct"]}')
    return info
