"""
Which pairs of motifs move a measured differential more, or less, than the two motifs do apart, over every region of
a table of measured log2 fold changes and not only the regions the model was attributed on.

    diffgrammar pair-regression config.toml          # writes <out_dir>/pair_regression/<source>/

Why not co-occurrence between two classes of regions: the classes are chosen by the differential the motifs cause.
Two motifs that each nearly decide a class cannot show more of it together, as the class saturates; and within a
class, one of two motifs pushing the same way already explains the region, so the second looks less needed. A
regression of the measured fold change over every region, differential or not, has neither problem.

The model, for each pair (a, b) of motif families:

    log2FC ~ every family's presence + log(1 + motif hits) + GC + [a and b both present]

so the pair term is what carrying both adds beyond the main effects of all families present in at least
`min_present` regions. It is fitted a second time with the pair split by spacing: both present with their nearest
sites at most `close` bp apart, or farther. Motifs come from scanning each region's central `window` bp
(diffgrammar.scan: the best JASPAR match of each cluster of a subfamily, FIMO p < `threshold`). Weighted by
1 / (SE^2 + tau^2), SE the fold change's standard error where the table has one and tau^2 the variance between
regions the standard errors do not cover (method of moments), so that a few very precise regions cannot carry the
fit. Standard errors are clustered by `block` bp of the genome, as neighbouring regions are not independent, with t on
(blocks - 1) degrees of freedom; BH over the pairs. The fold change is read as the contrast's B over A (`direction`),
so a negative pair term is towards A. Each pair is first tested against the main effects alone, so a pair that shares a
motif with a strong pair picks up a little of its effect; a second pass refits each pair with every pair that passed
the first (q <= `alpha`) in the base design, and a pair whose signal came from a stronger one drops out there. The
second pass can also take too much away where two families' matrices hit the same sites, as one pair then stands in
for the other; read both. A pair is skipped where one family's regions all carry the other, as the pair and that
family cannot be told apart there.

    [pair_regression]
    regions = "regions.parquet"                       # every region with a measured fold change
    columns = { coord = "coord", log2fc = "log2fc", lfcse = "lfcSE" }   # names in that table; lfcse optional
    standard_errors = "deseq2.csv"                    # optional: a second table with the standard errors,
    on = "OCR"                                        # joined to the first on this column
    exclude = { stage = ["Insufficient signal"] }     # optional: rows to leave out, by column value
    genome = "mm10.fa"                                # default: [attribute] or [marginalize] genome
    # threshold = 1e-4, window = the median interval length, min_present = 50, min_both = 30, close = 16,
    # block = 1000000, gc = "linear" ("deciles": GC deciles and CpG density, a stricter control of composition),
    # direction = "b_over_a" (the table's fold change is the contrast's B over A; "a_over_b" turns it round)

Two sources of motifs (`sources`, both by default), each fitted on its own: 'scan', every region of the table with
its motifs found by scanning, which reads the sequence whether the model uses a site or not; and 'seqlets', the
run's own seqlets, which say which sites the model uses but exist only in the regions it was attributed on. Those
were chosen by the differential, so the seqlet fit sees a selected set of regions; set the two side by side.

Writes, per source under pair_regression/<source>/, pairs.csv (one row per pair: a, b, a_label, b_label, both, pair, se, p, q; the second pass pair_cond, se_cond,
p_cond, q_cond; close, close_se, close_p, n_close; far, far_se, far_p, n_far), families.csv (each family's main effect in the base model: key, label, regions, effect,
se, p) and settings.json (what the fit saw, and the settings under `settings`).
"""
from __future__ import annotations

import json
import re
import time
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as C
from . import scan as SC

DEFAULTS = {'threshold': 1e-4, 'window': None, 'min_present': 50, 'min_both': 30, 'close': 16, 'block': 1_000_000,
            'gc': 'linear', 'alpha': 0.05, 'direction': 'b_over_a', 'sources': ['scan', 'seqlets']}
#: where the motifs of a region come from: scanning its sequence (every region of the table), or the run's seqlets
#: (only the regions the model was attributed on, as only they have seqlets)
SOURCES = ('scan', 'seqlets')


def settings(cfg: dict) -> dict:
    """[pair_regression] over DEFAULTS; the genome falls back to the one of [attribute] or [marginalize]."""
    s = {**DEFAULTS, **(cfg.get('pair_regression') or {})}
    if not s.get('regions'):
        raise SystemExit('[pair_regression] needs `regions`: a table of every region with a measured log2 fold change')
    s['genome'] = s.get('genome') or (cfg.get('attribute') or {}).get('genome') or (cfg.get('marginalize') or {}).get('genome')
    if not s['genome']:
        raise SystemExit('[pair_regression] needs `genome`, the FASTA the regions are read from')
    return s


def regions_table(s: dict) -> pd.DataFrame:
    """coord, log2fc and lfcse (NaN without standard errors) of every region the settings keep, one row per coord."""
    from .expression import read_table
    t = read_table(s['regions'])
    if s.get('standard_errors'):
        if not s.get('on'):
            raise SystemExit('[pair_regression] standard_errors needs `on`, the column both tables share')
        t = t.merge(read_table(s['standard_errors']), on=s['on'], how='inner', suffixes=('', '_se'))
    for col, values in (s.get('exclude') or {}).items():
        t = t[~t[col].isin(values if isinstance(values, list) else [values])]
    cols = {'coord': 'coord', 'log2fc': 'log2fc', 'lfcse': None, **(s.get('columns') or {})}
    out = pd.DataFrame({'coord': t[cols['coord']].astype(str).to_numpy(),
                        'log2fc': pd.to_numeric(t[cols['log2fc']], errors='coerce').to_numpy(),
                        'lfcse': pd.to_numeric(t[cols['lfcse']], errors='coerce').to_numpy() if cols['lfcse'] else np.nan})
    keep = np.isfinite(out['log2fc']) & out['coord'].str.fullmatch(r'.+:\d+-\d+')
    if cols['lfcse']:
        keep &= np.isfinite(out['lfcse']) & (out['lfcse'] > 0)
    return out[keep].drop_duplicates('coord').reset_index(drop=True)


def sequences(coords: pd.Series, genome: str, window: Optional[int] = None):
    """
    The central `window` bp (default the median interval length) of each region as one-hot (n, 4, window), with N
    past a chromosome end; GC and CpG share of each; chromosome and centre; and which regions the genome has.
    """
    from pyfaidx import Fasta
    xy = coords.str.extract(r'(.+):(\d+)-(\d+)')
    start, end = xy[1].astype(int).to_numpy(), xy[2].astype(int).to_numpy()
    w = int(window or np.median(end - start))
    centre = (start + end) // 2
    lo = centre - w // 2
    fa = Fasta(genome)
    have = xy[0].isin(set(fa.keys())).to_numpy()
    lut = np.full(256, 4, np.uint8)
    for i, ch in enumerate('ACGT'):
        lut[ord(ch)] = lut[ord(ch.lower())] = i
    codes = np.full((len(coords), w), 4, np.uint8)
    for i in np.flatnonzero(have):
        a, b = max(0, lo[i]), lo[i] + w
        s = str(fa[xy[0].iat[i]][a:b])
        codes[i, a - lo[i]:a - lo[i] + len(s)] = lut[np.frombuffer(s.encode(), np.uint8)]
    onehot = np.zeros((len(coords), 4, w), np.float32)
    n, pos = np.nonzero(codes < 4)
    onehot[n, codes[n, pos], pos] = 1.0
    gc = (onehot[:, 1] + onehot[:, 2]).mean(axis=1)
    cpg = (onehot[:, 1, :-1] * onehot[:, 2, 1:]).sum(axis=1) / max(w - 1, 1)
    return onehot, gc, cpg, xy[0].to_numpy(), centre, have


class WeightedFit:
    """
    Weighted least squares of y on a base design X, weights 1 / (se2 + tau2), errors clustered by `blocks`; test()
    adds columns to it by Frisch-Waugh-Lovell, so each pair costs one projection rather than a fit.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, se2: np.ndarray, blocks: np.ndarray, sw: Optional[np.ndarray] = None):
        if sw is None:
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            self.tau2 = max(0.0, float(np.mean((y - X @ beta) ** 2) - np.mean(se2)))
            sw = np.sqrt(1.0 / (se2 + self.tau2))
        self.sw = sw
        Xw = X * self.sw[:, None]
        self.Q, self.R = np.linalg.qr(Xw)
        yw = y * self.sw
        self.beta = np.linalg.solve(self.R, self.Q.T @ yw)
        self.ry = yw - self.Q @ (self.Q.T @ yw)
        self.g = pd.factorize(blocks)[0]
        self.G, self.n, self.p = int(self.g.max()) + 1, len(y), X.shape[1]
        self.Xw = Xw

    def _clustered(self, U: np.ndarray, e: np.ndarray, Ainv: np.ndarray, k: int):
        S = np.stack([np.bincount(self.g, weights=U[:, j] * e, minlength=self.G) for j in range(U.shape[1])])
        corr = self.G / (self.G - 1) * (self.n - 1) / (self.n - self.p - k)
        return Ainv @ (S @ S.T) @ Ainv * corr

    def base(self):
        """The base design's coefficients, clustered standard errors and p."""
        from scipy.stats import t as tdist
        Rinv = np.linalg.inv(self.R)
        cov = self._clustered(self.Xw, self.ry, Rinv @ Rinv.T, 0)
        se = np.sqrt(np.diag(cov))
        return self.beta, se, 2 * tdist.sf(np.abs(self.beta / se), self.G - 1)

    def test(self, Z: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Coefficients, clustered standard errors and p of the columns of Z (n, k) added to the base design."""
        from scipy.stats import t as tdist
        Zw = Z * self.sw[:, None]
        Rz = Zw - self.Q @ (self.Q.T @ Zw)
        A = Rz.T @ Rz
        if np.linalg.matrix_rank(A) < Z.shape[1] or np.diag(A).min() < 1e-9 * (Zw ** 2).sum(axis=0).max():
            return None                         # a column the base design already holds, to rounding
        Ainv = np.linalg.inv(A)
        b = Ainv @ (Rz.T @ self.ry)
        se = np.sqrt(np.diag(self._clustered(Rz, self.ry - Rz @ b, Ainv, Z.shape[1])))
        return b, se, 2 * tdist.sf(np.abs(b / se), self.G - 1)


def nearest_gaps(hits: pd.DataFrame, a: str, b: str) -> pd.Series:
    """For each region (seq) carrying keys a and b: the gap in bp between their nearest sites (0 where they overlap)."""
    x, y = hits[hits['key'] == a], hits[hits['key'] == b]
    m = x[['seq', 'start', 'end']].merge(y[['seq', 'start', 'end']], on='seq', suffixes=('_a', '_b'))
    gap = np.maximum(0, np.maximum(m['start_a'], m['start_b']) - np.minimum(m['end_a'], m['end_b']))
    return pd.Series(gap.to_numpy(), index=m['seq'].to_numpy()).groupby(level=0).min()


def fit_pairs(y: np.ndarray, se2: np.ndarray, P: np.ndarray, keys: list, covariates: np.ndarray, blocks: np.ndarray,
              hits: pd.DataFrame, close: int = 16, min_present: int = 50, min_both: int = 30, alpha: float = 0.05):
    """
    The pair regression on prepared inputs: y the fold changes, se2 their squared standard errors (zeros for none),
    P (regions, keys) the presence of each key, covariates (regions, c), blocks the cluster of each region, hits
    (seq, key, start, end) the sites for the spacing split. Returns (pairs, families, info); see the module docstring.
    """
    from .attribute import _bh
    use = [i for i in range(len(keys)) if P[:, i].sum() >= min_present]
    X = np.column_stack([np.ones(len(y)), P[:, use].astype(float), covariates])
    fit = WeightedFit(X, y, se2, blocks)
    beta, se, p = fit.base()
    families = pd.DataFrame({'key': [keys[i] for i in use], 'regions': P[:, use].sum(axis=0),
                             'effect': beta[1:1 + len(use)], 'se': se[1:1 + len(use)], 'p': p[1:1 + len(use)]})
    rows = []
    for x, i in enumerate(use):
        for j in use[x + 1:]:
            both = P[:, i] & P[:, j]
            if both.sum() < min_both or both.sum() in (P[:, i].sum(), P[:, j].sum()):
                continue                        # too rare, or one family's regions all carry the other
            r = fit.test(both[:, None].astype(float))
            if r is None:                       # two keys with the same sites: a matrix they share
                continue
            row = {'a': keys[i], 'b': keys[j], 'both': int(both.sum()), 'pair': r[0][0], 'se': r[1][0], 'p': r[2][0]}
            gaps = nearest_gaps(hits, keys[i], keys[j])
            near = np.zeros(len(y), bool)
            near[gaps.index[gaps.to_numpy() <= close]] = True
            near &= both
            far = both & ~near
            row.update(n_close=int(near.sum()), n_far=int(far.sum()))
            s = fit.test(np.column_stack([near, far]).astype(float)) if near.any() and far.any() else None
            if s is not None:
                row.update(close=s[0][0], close_se=s[1][0], close_p=s[2][0], far=s[0][1], far_se=s[1][1], far_p=s[2][1])
            rows.append(row)
    cols = ['a', 'b', 'both', 'pair', 'se', 'p', 'q', 'pair_cond', 'se_cond', 'p_cond', 'q_cond', 'close', 'close_se',
            'close_p', 'n_close', 'far', 'far_se', 'far_p', 'n_far']
    pairs = pd.DataFrame(rows).reindex(columns=[c for c in cols if c not in ('q', 'pair_cond', 'se_cond', 'p_cond', 'q_cond')])
    pairs['q'] = _bh(pairs['p'].to_numpy()) if len(pairs) else []
    # second pass: each pair with every first-pass pair at q <= alpha (but itself) in the base design
    at = {k: i for i, k in enumerate(keys)}
    both_of = lambda a, b: (P[:, at[a]] & P[:, at[b]]).astype(float)            # noqa: E731
    lead = {(r.a, r.b): both_of(r.a, r.b) for r in pairs[pairs['q'] <= alpha].itertuples()}
    shared = WeightedFit(np.column_stack([X] + list(lead.values())), y, se2, blocks, sw=fit.sw) if lead else fit
    cond = []
    for r in pairs.itertuples():
        f = shared
        if (r.a, r.b) in lead:
            others = [v for k, v in lead.items() if k != (r.a, r.b)]
            f = WeightedFit(np.column_stack([X] + others), y, se2, blocks, sw=fit.sw) if others else fit
        t = f.test(both_of(r.a, r.b)[:, None])
        cond.append((t[0][0], t[1][0], t[2][0]) if t is not None else (np.nan, np.nan, np.nan))
    pairs[['pair_cond', 'se_cond', 'p_cond']] = np.array(cond).reshape(-1, 3) if cond else np.empty((0, 3))
    pairs['q_cond'] = _bh(pairs['p_cond'].to_numpy()) if len(pairs) else []
    info = {'regions': int(len(y)), 'families_in_model': len(use), 'blocks': fit.G, 'tau2': fit.tau2,
            'median_se2': float(np.median(se2)), 'pairs_tested': int(len(pairs)), 'first_pass_pairs': len(lead)}
    return pairs[cols].sort_values('p', kind='stable', ignore_index=True), families, info


def run(cfg: dict, log=print) -> dict:
    """
    The pair regression of a run's config, once for each of [pair_regression] sources: writes
    <out_dir>/pair_regression/<source>/. Returns what each fit saw, by source.
    """
    from .analysis import Analysis
    from .view.data import motif_labels, motif_sites
    s = settings(cfg)
    sources = [s['sources']] if isinstance(s['sources'], str) else list(s['sources'])
    if not set(sources) <= set(SOURCES):
        raise SystemExit(f'[pair_regression] sources are among {SOURCES}, not {sources}')
    if s['direction'] not in ('b_over_a', 'a_over_b'):
        raise SystemExit(f"[pair_regression] direction is b_over_a or a_over_b, not {s['direction']!r}")
    t0 = time.time()
    an = Analysis(cfg['_path'])
    labels = motif_labels(an, 'subfamily')
    names = labels.drop_duplicates('key').set_index('key')['label']
    km = SC.key_matrices(an, labels)
    reg = regions_table(s)
    onehot, gc, cpg, chrom, centre, have = sequences(reg['coord'], s['genome'], s['window'])
    keep = np.flatnonzero(have)
    reg, onehot, gc, cpg, chrom, centre = reg.iloc[keep].reset_index(drop=True), onehot[keep], gc[keep], cpg[keep], chrom[keep], centre[keep]
    log(f'[pair_regression] {len(reg):,} regions with a fold change read from the genome ({time.time() - t0:.0f}s)')
    y = reg['log2fc'].to_numpy(float) * (1 if s['direction'] == 'b_over_a' else -1)   # always B over A from here
    se2 = reg['lfcse'].to_numpy(float) ** 2 if reg['lfcse'].notna().all() else np.zeros(len(reg))
    blocks = (pd.Series(chrom).astype(str) + ':' + (centre // int(s['block'])).astype(str)).to_numpy()
    short = [k for k, ms in km.items() if all(p.shape[1] < 7 for p in ms.values())]
    infos = {}
    for source in sources:
        t1 = time.time()
        if source == 'scan':
            rows = np.arange(len(reg))
            to_keys: Dict[str, list] = {}
            for k, ms in km.items():
                for mid in ms:
                    to_keys.setdefault(mid, []).append(k)
            pwms = {mid: next(ms[mid] for ms in km.values() if mid in ms) for mid in to_keys}
            hits = SC.scan(onehot, pwms, float(s['threshold']))
            hits = hits.assign(key=hits['matrix'].map(to_keys)).explode('key')[['seq', 'key', 'start', 'end']]
            keys = sorted(km)
        else:                                   # the run's seqlets, so only the attributed regions
            thr = an.thresholds
            thr = thr[(thr['contrast'] == an.contrast.name) & thr['set_name'].isin(an.sets)]
            rows = np.flatnonzero(reg['coord'].isin(set(thr['coord'])).to_numpy())
            at = {c: i for i, c in enumerate(reg['coord'].iloc[rows])}
            m = motif_sites(an, 'subfamily', 'seqlets')
            m = m[m['coord'].isin(at)]
            hits = pd.DataFrame({'seq': m['coord'].map(at).to_numpy(int), 'key': m['key'].to_numpy(),
                                 'start': m['start'].to_numpy(int), 'end': m['end'].to_numpy(int)})
            keys = sorted(set(labels['key']))
        P = np.zeros((len(rows), len(keys)), bool)
        P[hits['seq'].to_numpy(int), hits['key'].map({k: i for i, k in enumerate(keys)}).to_numpy()] = True
        n_hits = np.bincount(hits['seq'].to_numpy(int), minlength=len(rows)).astype(float)
        g, c = gc[rows], cpg[rows]
        if s['gc'] == 'deciles':
            edges = np.quantile(g, np.linspace(0.1, 0.9, 9))
            cov = np.column_stack([np.log1p(n_hits), g, c] + [(g > e).astype(float) for e in edges])
        else:
            cov = np.column_stack([np.log1p(n_hits), g])
        log(f'[pair_regression] {source}: {len(rows):,} regions, {len(hits):,} motif sites in {len(keys)} families; '
            'fitting every pair')
        pairs, families, info = fit_pairs(y[rows], se2[rows], P, keys, cov, blocks[rows], hits, int(s['close']),
                                          int(s['min_present']), int(s['min_both']), float(s['alpha']))
        pairs.insert(2, 'a_label', pairs['a'].map(names))
        pairs.insert(3, 'b_label', pairs['b'].map(names))
        families.insert(1, 'label', families['key'].map(names))
        out = C.out_dir(cfg) / 'pair_regression' / source
        out.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(out / 'pairs.csv', index=False, float_format='%.6g')
        families.sort_values('p').to_csv(out / 'families.csv', index=False, float_format='%.6g')
        info.update(source=source, weighted=bool(se2.any()), seconds=round(time.time() - t1),
                    families_only_short_matrices=short if source == 'scan' else [],
                    settings={k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in s.items()})
        (out / 'settings.json').write_text(json.dumps(info, indent=1, default=str))
        a = float(s['alpha'])
        log(f'[pair_regression] {source}: {len(pairs):,} pairs; {int((pairs["q"] <= a).sum())} at q <= {a:g}, '
            f'{int((pairs["q_cond"] <= a).sum())} with the others in the model -> {out} ({info["seconds"]}s)')
        infos[source] = info
    return infos
