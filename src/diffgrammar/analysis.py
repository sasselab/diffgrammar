"""
A run as one object: the steps of the command line as methods, the outputs of every step as attributes
read back from the run directory, and the tables and figures of a walkthrough.

    from diffgrammar import Analysis
    an = Analysis('config.toml', seqlets={'pct': 0.05})      # keyword arguments override config sections
    an.run_pipeline()                                         # or the steps one by one: an.run_seqlets(), ...
    an.top_motifs()

Every run_* method calls the command-line step of the same name (diffgrammar.cli), so a notebook and
`diffgrammar pipeline` write the same files and the same run.json entries. A model built in Python is
passed as `predictor` (a TorchEnsemble, see diffgrammar.marginalize.predictor) and replaces the config's
predictor factory in the attribute and marginalize steps. Outputs are read lazily from
the run directory, so a new session can tabulate and plot a finished run without recomputing it.

Figures come back closed, so a notebook shows each once; pass save='name' to any plot_* method to write
name.pdf and name.png into <run>/figures. Paths given as overrides are taken relative to the working
directory; paths in the config file stay relative to the config file.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import cli
from . import config as C
from . import plotting as P
from . import summaries as S
from .contrast import Contrast, contrast_record
from .seqlets import by_size
from .sequence import decode



def _merge(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


@dataclass
class Example:
    """One region under the run's contrast: its seqlet-calling record, its input and its seqlets with their CWMs."""
    record: dict
    onehot: np.ndarray
    seqlets: List[dict]
    cwms: List[np.ndarray]
    labels: Tuple[str, str] = ('A', 'B')

    @property
    def single(self) -> bool:
        """A single-track run's record: B's own contributions, no difference (contrast._single_record)."""
        return 'polarity' not in self.record

    @property
    def diff_name(self) -> str:
        """The name of the difference track: up where a base contributes more in B, down where more in A; the track's
        own name in a single-track run."""
        la, lb = self.labels
        return lb if self.single else f'{lb} ↑ {la} ↓'

    @property
    def tracks(self) -> Dict[str, np.ndarray]:
        """
        Per-position contributions of the mean A attribution, the mean B attribution and their difference by size
        (seqlets.by_size): B − A, flipped where the base represses on average, so a base that represses in both, more
        in A, points to A as its seqlet does. record['contributions'] keeps the plain B − A.
        """
        la, lb = self.labels
        if self.single:
            return {lb: np.asarray(self.record['contributions'])}
        c, mid = self.record['contributions'], self.record['polarity']   # polarity: mean of A and B
        return {f'{la} mean': mid - c / 2, f'{lb} mean': mid + c / 2, self.diff_name: by_size(c, mid)}

    @property
    def table(self) -> pd.DataFrame:
        return pd.DataFrame([{'start': r['start'], 'end': r['end'], 'sequence': decode(self.onehot[r['start']:r['end']]),
                              'mot_max': r['mot_max'], 'mot_sum': r['mot_sum'], 'sign': r['sign']}
                             for r in self.seqlets]).round(2)


class Analysis:
    def __init__(self, config, contrast: Optional[str] = None, predictor=None, **overrides):
        """
        config: a run config (TOML). contrast: the contrast the tables and figures read (default the first;
        the steps always run every contrast of the config). predictor: a model object for the attribute and
        marginalize steps, in place of the config's factory. overrides: config sections to update, such as
        seqlets={'pct': 0.05} or run={'out_dir': 'results_pct05'}.
        """
        self.cfg = C.load(config)
        tracks = C.tracks_of(self.cfg)
        if tracks:
            raise ValueError(f'{config} has one run per track ({", ".join(tracks)}): open them with '
                             f'Analysis.per_track(config), or one with Analysis(<out_dir>/<track>/config.toml)')
        self.predictor = predictor
        if overrides:
            extra = copy.deepcopy(overrides)
            C._resolve_paths(extra, Path.cwd())
            _merge(self.cfg, extra)
        self.out = C.out_dir(self.cfg)
        C.resolve_auto(self.cfg)                 # the numbers behind "auto" thresholds, once the seqlets step ran
        self.device = self.cfg['run']['device']
        self._static: dict = {}
        self._cache: dict = {}
        name = contrast or next(iter(self.cfg['contrasts']))
        ccfg = self.cfg['contrasts'][name]
        explicit = 'b' in ccfg and ('a' in ccfg or 'a_prefixes' not in ccfg)     # track lists, no prefixes to resolve
        self.contrast = Contrast.from_config(name, ccfg, None if explicit else self.source.tracks)
        r = self.cfg.get('report', {})
        self.single = self.contrast.single            # one condition, no comparison (a single-track run)
        self.label_a, self.label_b = self.contrast.label_a, self.contrast.label_b
        if self.single:
            self.label_a = ''
        self.colors = {self.label_a: r.get('color_a', P.DEFAULT_A), self.label_b: r.get('color_b', P.DEFAULT_B)}
        self.set_labels = r.get('set_labels', {})
        P.style()

    @classmethod
    def per_track(cls, config, predictor=None, **kw) -> Dict[str, 'Analysis']:
        """
        track -> Analysis of each run of a single-track config ([attribute] tracks): every track in its own folder,
        <out_dir>/<track>, with its config.toml written there. Each runs and reads like any Analysis
        (run_pipeline, tables, figures), and `diffgrammar view <out_dir>/<track>/config.toml` opens it.
        """
        cfg = C.load(config)
        if not C.tracks_of(cfg):
            raise ValueError(f'{config} has no [attribute] tracks: open it with Analysis(config)')
        return {t: cls(C.write_track_config(C.for_track(cfg, t)), predictor=predictor, **kw) for t in C.tracks_of(cfg)}

    def __repr__(self):
        c = self.contrast
        what = (f'{c.label_b} alone ({len(c.b)} tracks), no comparison' if self.single else
                f'{c.label_b} ({len(c.b)} tracks) minus {c.label_a} ({len(c.a)} tracks)')
        return (f"Analysis '{self.cfg['run'].get('name', '')}': {what}, {self.cfg['attributions']['adapter']} attributions, "
                f"outputs in {self.out}")

    @property
    def directions(self) -> Tuple[str, str]:
        """How a seqlet of sign -1 and of sign +1 reads: stronger in A and in B, or, for one condition, lowers and
        raises it."""
        if self.single:
            return f'lowers {self.label_b}', f'raises {self.label_b}'
        return f'stronger in {self.label_a}', f'stronger in {self.label_b}'

    # -- plumbing ------------------------------------------------------------------------------
    def _get(self, key, load, static=False):
        cache = self._static if static else self._cache
        if key not in cache:
            cache[key] = load()
        return cache[key]

    def _finish(self, fig, save: Optional[str] = None):
        import matplotlib.pyplot as plt
        if save:
            d = self.out / 'figures'
            d.mkdir(exist_ok=True)
            for ext in ('pdf', 'png'):
                fig.savefig(d / f'{save}.{ext}', bbox_inches='tight')
        plt.close(fig)
        return fig

    def _step(self, fn, *args, **kw):
        fn(self.cfg, *args, **kw)
        C.resolve_auto(self.cfg)
        self._cache.clear()

    @property
    def pct(self) -> float:
        """The seqlet cut as a share of each record's budget: the config's number, or the one the seqlets step
        resolved for "auto" (seqlet_settings.json in the run directory)."""
        v = self.cfg['seqlets']['pct']
        if isinstance(v, str):
            from .calibrate import missing_message
            raise RuntimeError(missing_message(self.cfg, Path(self.cfg['_path']).name))
        return float(v)

    def _seqlet_kw(self, pct: Optional[float] = None) -> dict:
        s = self.cfg['seqlets']
        return dict(pct=self.pct if pct is None else pct, max_gap=s['max_gap'], min_size=s['min_size'],
                    max_len=s['max_len'], max_seqlets_per_record=s['max_per_record'], split_frac=s['split_frac'])

    def show(self, path, width: Optional[int] = None):
        """A figure a step wrote, by its path inside the run directory (such as 'report/motif_bubbles.png')."""
        from IPython.display import Image
        return Image(filename=str(self.out / path), width=width)

    # -- inputs --------------------------------------------------------------------------------
    @property
    def source(self):
        from .adapters import make_source
        return self._get('source', lambda: make_source(self.cfg['attributions']), static=True)

    @property
    def sets(self) -> List[str]:
        return self.cfg.get('report', {}).get('sets') or sorted(self.thresholds['set_name'].unique())

    @property
    def set_colors(self) -> Dict[str, str]:
        r = self.cfg.get('report', {})
        if r.get('set_colors'):
            return r['set_colors']
        if len(self.sets) == 2:
            A, B = S.class_sets(self.sets, self.label_a, self.label_b)
            return {A: self.colors[self.label_a], B: self.colors[self.label_b]}
        return {s: f'C{k}' for k, s in enumerate(self.sets)}

    def describe(self) -> pd.DataFrame:
        """What the run reads: regions, tracks, input length, the contrast and how its budget is set."""
        src, c = self.source, self.contrast
        r = next(src.regions())
        return pd.Series({'regions': len(src.files()), 'tracks per region': len(src.tracks),
                          'input length (bp)': r.onehot.shape[0],
                          'contrast': (f'{c.label_b} alone ({len(c.b)} tracks)' if self.single else
                                       f'{c.label_b} ({len(c.b)} tracks) minus {c.label_a} ({len(c.a)} tracks)'),
                          'budget': self.cfg['seqlets']['budget'], 'first region': f'{r.region} ({r.set_name})'}).to_frame('')

    def sample(self, n_regions: int = 300) -> List[Tuple[dict, np.ndarray]]:
        """(record, onehot) of the first n_regions regions under the contrast, kept for the session."""
        def load():
            from .adapters import make_source
            src = make_source({**self.cfg['attributions'], 'max_regions': n_regions})
            out = []
            for r in src.regions():
                rec = contrast_record(r, self.contrast, self.cfg['seqlets']['budget'])
                if rec is not None:
                    out.append((rec, np.asarray(r.onehot, np.float32)))
            return out
        return self._get(('sample', n_regions), load, static=True)

    # -- one region ----------------------------------------------------------------------------
    def example(self, set_name: Optional[str] = None, n_regions: int = 300, quantile: float = 0.75,
                region: Optional[str] = None) -> Example:
        """
        One region to look at, by id (region) or chosen among the first n_regions of set_name: the one whose
        number of positions above the seqlet cut sits at that quantile (0.75 gives a region with a few seqlets).
        """
        from .seqlets import record_seqlets
        recs = self.sample(n_regions)
        if region is not None:
            rec, oh = next((r, o) for r, o in recs if r['coord'] == region)
        else:
            pct = self.pct
            cand = [(r, o) for r, o in recs if set_name is None or r['set_name'] == set_name]
            above = np.array([(np.abs(r['contributions']) > pct * r['pred']).sum() for r, _ in cand])
            rec, oh = cand[int(np.argmin(np.abs(above - np.quantile(above, quantile))))]
        rows, cwms = record_seqlets(rec, **self._seqlet_kw())
        g = self.genomic_offset(rec['coord'], len(rec['contributions']))
        if g:
            rec['genomic_chrom'], rec['genomic_start'] = g
        return Example(rec, oh, rows, cwms, labels=(self.label_a, self.label_b))

    def genomic_offset(self, coord: str, length: int) -> Optional[Tuple[str, int]]:
        """
        (chrom, genome position of input 0) of a region whose file carries the attribute step's metadata (summit and
        seq_len, the input being centred on the summit as attribute.windows cuts it); None otherwise, and the
        figures then label input positions.
        """
        src = self.source
        if not (hasattr(src, 'path_for') and hasattr(src, 'metadata')):
            return None
        try:
            m = src.metadata(src.path_for(coord))
        except (KeyError, FileNotFoundError, StopIteration):
            return None
        if {'chrom', 'summit', 'seq_len'} <= set(m) and int(m['seq_len']) == length:
            return str(m['chrom']), int(m['summit']) - length // 2
        return None

    def plot_example_tracks(self, ex: Example, save=None):
        la, lb = self.label_a, self.label_b
        r = ex.record
        fig = P.plot_tracks(ex.tracks, colors={ex.diff_name: (self.colors[la], self.colors[lb])},
                            title=f"{r['coord']} ({r['set_name']}): budget {r['pred']:.1f} from {r['budget_source']}")
        return self._finish(fig, save)

    def plot_example_seqlets(self, ex: Example, pad: int = 40, save=None):
        r, rows, n = ex.record, ex.seqlets, len(ex.record['contributions'])
        window = (max(0, min(s['start'] for s in rows) - pad), min(n, max(s['end'] for s in rows) + pad)) if rows else None
        cut = self.pct * r['pred']
        fig = P.plot_seqlet_window(ex.tracks[ex.diff_name], rows, window, color_a=self.colors[self.label_a],
                                   color_b=self.colors[self.label_b], label=f'Contribution, {ex.diff_name}',
                                   title=f"{r['coord']}: {len(rows)} seqlets above the cut {cut:.2f} "
                                         f"({self.pct:.0%} of the budget {r['pred']:.1f})")
        return self._finish(fig, save)

    def plot_example_cwms(self, ex: Example, save=None):
        """The region's seqlets as contribution logos (CWM times the one-hot of the input)."""
        fig = P.plot_logo_grid([[(cwm * ex.onehot[s['start']:s['end']], f"{s['start']}-{s['end']}  {'+' if s['sign'] > 0 else '−'}")
                                 for s, cwm in zip(ex.seqlets, ex.cwms)]])
        return self._finish(fig, save)

    def plot_example_logos(self, ex: Example, window: Optional[tuple] = None, pad: int = 40, max_bp: int = 1000,
                           names: Optional[Sequence[str]] = None, highlight=None,
                           share_y: bool = True, ymax: Optional[float] = None, save=None):
        """
        The region as attribution logos (plotting.plot_tracks_logos): each condition's mean contribution and B − A by size,
        every base drawn at its contribution, the seqlets shaded and the cut dotted. window: (lo, hi) in input
        coordinates; default the whole input up to max_bp bases, else the seqlets' span plus pad, centred on the
        strongest seqlet when that is still wider. names label the seqlets (one per seqlet), highlight colours the
        seqlets of that cluster. The axis is in genome coordinates when the record says where input 0 lies
        (genomic_chrom, genomic_start; the viewer reads them from the attribute step's metadata).
        """
        r, rows, L = ex.record, ex.seqlets, len(ex.record['contributions'])
        if window is None:
            if L <= max_bp or not rows:
                window = (0, min(L, max_bp))
            else:
                lo, hi = max(0, min(s['start'] for s in rows) - pad), min(L, max(s['end'] for s in rows) + pad)
                if hi - lo > max_bp:
                    best = max(rows, key=lambda s: np.nan_to_num(abs(s['mot_max'])))     # a site equal in both: weakest
                    lo = max(0, min((best['start'] + best['end']) // 2 - max_bp // 2, L - max_bp))
                    hi = lo + max_bp
                window = (lo, hi)
        la, lb = self.label_a, self.label_b
        cut = self.pct * r['pred']
        genomic = (r['genomic_chrom'], r['genomic_start']) if r.get('genomic_start') is not None else None
        shown = sum(1 for s in rows if s['end'] > window[0] and s['start'] < window[1])
        unit = 'seqlet' if len(rows) == 1 else 'seqlets'
        n = f'{len(rows)} {unit}' if shown == len(rows) else f'{shown} of {len(rows)} {unit}'
        fig = P.plot_tracks_logos(ex.onehot, ex.tracks, rows, window=window, cut=cut, names=names, highlight=highlight,
                                  row_colors={f'{la} mean': self.colors[la], f'{lb} mean': self.colors[lb]},
                                  share_y=share_y, genomic=genomic, ymax=ymax,
                                  title=f"{r['coord']} ({r['set_name']}): {n} above the cut {cut:.2f} "
                                        f"({self.pct:.0%} of the budget {r['pred']:.1f})")
        return self._finish(fig, save)

    def threshold_sweep(self, pcts: Sequence[float], n_regions: int = 300) -> pd.DataFrame:
        """Seqlets per region, regions with a seqlet and median seqlet length at each pct, on the sample."""
        from .seqlets import collect_seqlets
        recs = [r for r, _ in self.sample(n_regions)]
        ids = [r['record'] for r in recs]
        rows = []
        for pct in pcts:
            s = collect_seqlets(recs, **self._seqlet_kw(pct))
            per = s.meta.groupby('record').size().reindex(ids, fill_value=0)
            rows.append({'pct': pct, 'Seqlets per region': per.mean(), 'Regions with a seqlet (%)': 100 * (per > 0).mean(),
                         'Median seqlet length (bp)': (s.meta['end'] - s.meta['start']).median()})
        return pd.DataFrame(rows)

    def plot_threshold_sweep(self, pcts: Sequence[float], n_regions: int = 300, save=None):
        fig = P.plot_threshold_sweep(self.threshold_sweep(pcts, n_regions), current=self.pct)
        return self._finish(fig, save)

    # -- the whole run ---------------------------------------------------------------------------
    def run_pipeline(self, max_regions: Optional[int] = None, force: bool = False):
        """`diffgrammar pipeline`: every step the config asks for, attributions to marginalization."""
        self._step(cli.pipeline, max_regions=max_regions, force=force, predictor=self.predictor)
        self._static.pop('source', None)

    # -- attributions ---------------------------------------------------------------------------
    def run_attribute(self, max_regions: Optional[int] = None, select_only: bool = False) -> pd.DataFrame:
        """`diffgrammar attribute`: choose the regions of the [attribute] conditions and attribute them; the kept ones per class."""
        self._step(cli.step_attribute, max_regions=max_regions, select_only=select_only, predictor=self.predictor)
        self._static.pop('source', None)
        c = self.candidates
        return c[c['selected']].groupby('class').size().to_frame('regions')

    def _attribution_dir(self) -> Path:
        from . import attribute
        return Path(attribute.settings_of(self.cfg, need_predictor=False)['out_dir'])

    @property
    def candidates(self) -> pd.DataFrame:
        """Every candidate region of the attribute step, its statistics and whether it was kept."""
        return self._get('candidates', lambda: pd.read_csv(self._attribution_dir() / 'candidates.csv'))

    @property
    def attribution_info(self) -> dict:
        """The attribute step's record: conditions, IG settings, the step-count check (`convergence`), completeness."""
        return self._get('attribution_info', lambda: json.loads((self._attribution_dir() / 'config.json').read_text()))

    def plot_region_selection(self, save=None):
        """Measured against predicted difference of every candidate, the kept regions coloured by class."""
        fig = P.plot_region_selection(self.candidates, self.label_a, self.label_b, self.colors[self.label_a],
                                      self.colors[self.label_b])
        return self._finish(fig, save)

    @property
    def region_table(self) -> Optional[pd.DataFrame]:
        """Which regions were kept and why not, with their measured and predicted values (diffgrammar.selection); None if unknown."""
        from . import selection as SEL
        return self._get('region_table', lambda: SEL.region_table(self.cfg, self.thresholds, self.contrast))

    @property
    def expression_table(self) -> Optional[pd.DataFrame]:
        """gene, log2fc (B over A), padj, base_mean from [expression] (diffgrammar.expression); None without one."""
        from . import expression as X
        return self._get('expression_table', lambda: X.de_table(self.cfg))

    @property
    def region_genes(self) -> Optional[pd.DataFrame]:
        """coord, gene: the genes of the run's regions under [expression] assign (diffgrammar.expression); None without one."""
        from . import expression as X
        if X.settings(self.cfg) is None:
            return None
        return self._get('region_genes', lambda: X.assign_genes(self.cfg, self.seqlets.meta['coord'].unique().tolist()))

    def motif_targets(self, level: Optional[str] = None, motifs: Optional[Sequence[str]] = None, sets: Optional[Sequence[str]] = None, n: int = 8) -> tuple:
        """Fold changes of the genes of the regions carrying each motif: (table, values), see expression.motif_targets."""
        from . import expression as X
        from . import summaries as S
        level = level or self.cfg['report']['level']
        sets = list(sets or self.sets)
        if motifs is None:
            lab = S.label_seqlets(self.seqlets.meta, self.families, min_cluster_size=self.cfg['report']['min_cluster_size'])
            size = lab[lab['set_name'].isin(sets)].groupby(['set_name', level])['coord'].nunique().rename('n').reset_index()
            motifs = list(dict.fromkeys(m for s in sets for m in size[size['set_name'] == s].nlargest(n, 'n')[level]))
        return X.motif_targets(self, level, list(motifs), sets)

    def plot_motif_targets(self, level: Optional[str] = None, motifs: Optional[Sequence[str]] = None, sets: Optional[Sequence[str]] = None, n: int = 8, save=None):
        """Per motif and set, the fold change of the genes assigned to the regions carrying it; None without [expression]."""
        if self.expression_table is None or self.region_genes is None:
            return None
        from . import expression as X
        level = level or self.cfg['report']['level']
        sets = list(sets or self.sets)
        table, values = self.motif_targets(level, motifs, sets, n)
        names = [m for m in dict.fromkeys(table['motif']) if m != X.ALL_REGIONS]
        fam = self.families.sort_values('n_seqlets', ascending=False).drop_duplicates(level)
        logos = {r[level]: self.logos[r['cluster']] for _, r in fam.iterrows() if r[level] in names and r['cluster'] in self.logos}
        fig = P.plot_motif_targets(table, values, names, sets, X.ALL_REGIONS, logos, self.set_labels,
                                   f'log2FC of the assigned genes ({self.label_b} / {self.label_a})')
        return self._finish(fig, save)

    def _all_sets(self, table: pd.DataFrame) -> List[str]:
        """The sets of a table, the report's first; 'none' is the class of candidates without a direction."""
        return self.sets + [s for s in dict.fromkeys(table['set_name']) if s not in self.sets and s != 'none']

    def plot_selection_funnel(self, save=None):
        """Per contrast and set, the share of regions each filter removed and the number kept; None without a region table."""
        from . import selection as SEL
        if self.region_table is None or 'stage' not in self.region_table:
            return None
        counts = SEL.stage_counts(self.region_table)
        fig = P.plot_selection_funnel(counts, SEL.stage_order(counts), self._all_sets(counts), list(self.cfg['contrasts']), self.set_labels)
        return self._finish(fig, save)

    def plot_predicted_signal(self, save=None):
        """Predicted signal of the kept regions of each set against shuffled sequences, or all candidates; None if unknown."""
        from . import selection as SEL
        t = self.region_table
        if t is None or not {'pred_a', 'pred_b'} <= set(t.columns):
            return None
        fig = P.plot_predicted_signal(t, SEL.null_table(self.cfg), self.sets, list(self.cfg['contrasts']), self.label_a,
                                      self.label_b, self.set_labels, self.set_colors)
        return self._finish(fig, save)

    def plot_measured_predicted(self, save=None):
        """Measured against predicted difference of each set under the contrast, coloured by the filter; None if not measured."""
        t = self.region_table
        if t is None or not {'meas_diff', 'pred_diff', 'stage'} <= set(t.columns):
            return None
        from . import selection as SEL
        t = t[t['contrast'] == self.contrast.name]
        t = t[t['set_name'] != 'none']
        fig = P.plot_measured_predicted(t, self._all_sets(t), SEL.stage_order(SEL.stage_counts(t)), self.label_a, self.label_b, self.set_labels)
        return self._finish(fig, save)

    def plot_seqlet_threshold(self, save=None):
        """Per set, each region's strongest contribution against its seqlet cut, by whether a seqlet was called."""
        from . import selection as SEL
        thr = self.thresholds[self.thresholds['contrast'] == self.contrast.name]
        fig = P.plot_seqlet_threshold(thr.assign(outcome=SEL.seqlet_outcomes(thr)), self._all_sets(thr), self.pct,
                                      self.cfg['seqlets']['min_size'], self.set_labels)
        return self._finish(fig, save)

    def pair_effects(self, x, y, sets=None, max_dist=None, value='diff') -> pd.DataFrame:
        """One motif's effect against another's per region, with what can colour it (diffgrammar.effects)."""
        from . import effects as E
        out = E.pair_effects(self, x, y, sets, max_dist, value)
        missing = out.attrs.get('missing', 0)
        out = E.add_region_values(out, self)
        out.attrs['missing'] = missing
        return out

    def plot_effect_scatter(self, x, y, color_by=('x_variant',), sets=None, max_dist=None, value='diff', save=None):
        """pair_effects as a figure: one panel per set, one row per entry of color_by (a column of the table)."""
        from . import effects as E
        t = self.pair_effects(x, y, sets, max_dist, value)
        return self._finish(P.plot_effect_scatter(*E.scatter_args(self, t, x, y, color_by, sets, value)), save)

    # -- seqlets -------------------------------------------------------------------------------
    def run_seqlets(self, max_regions: Optional[int] = None) -> pd.DataFrame:
        """`diffgrammar seqlets --force`: seqlets on every region, then the counts per set and direction."""
        self._step(cli.step_seqlets, max_regions=max_regions, force=True)
        return self.seqlet_counts()

    @property
    def seqlets(self):
        """
        The differential seqlets the tables and figures read, one row per site: once `cluster` ran on seqlets called
        on several tracks, the sites with a differential seqlet (cluster.differential_sites over `sites`), each
        spanning every track's seqlet there with its differential seqlet's values; else the seqlets as called, on
        the 'diff' track. The condition tracks' own seqlets widen the sites and shape the motifs and are read nowhere
        else; `diffgrammar seqlets` output as such is seqlets/ in the run directory.
        """
        from .cluster import differential_sites
        return self._get('seqlets', lambda: differential_sites(self.sites))

    @property
    def sites(self):
        """
        Every site of the run, the ones equal in both conditions included (merged_seqlets, one row per site per
        contrast, sign 0 where no differential seqlet was called; cluster.merge_overlapping_seqlets), or the seqlets
        as called when the run has one track.
        """
        from .seqlets import SeqletCollection
        return self._get('sites', lambda: SeqletCollection.load(cli._clustered(self.cfg, self.out)))

    @property
    def thresholds(self) -> pd.DataFrame:
        """One row per region and contrast: the contrast's record (selection.contrast_thresholds); thresholds.csv has one per track."""
        from . import selection as SEL
        return self._get('thresholds', lambda: SEL.contrast_thresholds(pd.read_csv(self.out / 'thresholds.csv')))

    def seqlet_counts(self) -> pd.DataFrame:
        meta, thr = self.seqlets.meta, self.thresholds
        meta = meta[meta['contrast'] == self.contrast.name]
        thr = thr[thr['contrast'] == self.contrast.name]
        t = (meta.groupby(['set_name', 'sign']).size().unstack(fill_value=0)
             .rename(columns={-1: self.directions[0], 1: self.directions[1], 0: 'equal in both'}))
        t['regions'] = thr.groupby('set_name')['coord'].nunique()
        t['regions with a seqlet'] = meta.groupby('set_name')['coord'].nunique()
        return t

    def plot_seqlet_overview(self, save=None):
        meta = self.seqlets.meta
        fig = P.plot_seqlet_overview(meta[meta['contrast'] == self.contrast.name], self.sets, self.set_labels,
                                     self.set_colors, self.colors[self.label_a], self.colors[self.label_b],
                                     self.label_a, self.label_b, directions=self.directions)
        return self._finish(fig, save)

    def budget_diagnostics(self, bins: int = 5) -> pd.DataFrame:
        """Regions binned by budget over their strongest single contribution: seqlets and positions above the cut."""
        thr = self.thresholds.assign(budget_ratio=lambda t: t['budget'] / t['max_abs_contribution'])
        cap = self.cfg['seqlets']['max_per_record']
        low = thr['budget_ratio'] < 1
        print(f"budget below the strongest contribution: {low.sum()} regions ({low.mean():.1%}), "
              f"{thr.loc[low, 'n_seqlets'].sum() / thr['n_seqlets'].sum():.1%} of seqlets; "
              f"regions at the {cap}-seqlet cap: {(thr['n_seqlets'] >= cap).sum()}")
        return thr.groupby(pd.qcut(thr['budget_ratio'], bins), observed=True).agg(
            regions=('record', 'size'), seqlets_per_region=('n_seqlets', 'mean'),
            positions_above_cut=('n_above_cut', 'mean')).round(1)

    # -- clusters ------------------------------------------------------------------------------
    def run_cluster(self, n: int = 12) -> pd.DataFrame:
        """`diffgrammar cluster`: seqlets clustered into motifs; the n largest clusters."""
        self._step(cli.step_cluster)
        return self.clusters.head(n)

    @property
    def clusters(self) -> pd.DataFrame:
        return self._get('clusters', lambda: pd.read_csv(self.out / 'cluster_summary.csv'))

    @property
    def consensus(self) -> Dict[int, np.ndarray]:
        return self._get('consensus', lambda: {int(c): np.load(self.out / 'cluster_consensus' / f'consensus_cl{c:03d}.npy')
                                               for c in self.clusters['cluster']})

    @property
    def logos(self) -> Dict[int, np.ndarray]:
        """The contribution consensus of each cluster, what logos show (`consensus` itself for a run clustered on contributions)."""
        def load():
            ids = self.clusters['cluster'].astype(int).tolist()
            return dict(zip(ids, cli._logos(self.cfg, self.out, ids, [self.consensus[c] for c in ids])))
        return self._get('logos', load)

    @property
    def pfms(self) -> Dict[int, np.ndarray]:
        """Each cluster's sequence frequencies over its consensus frame and cli.PFM_FLANK bp on each side, (L, 4)
        (cli._consensus_pfm), saved on first use."""
        def load():
            ids = self.clusters['cluster'].astype(int).tolist()
            return dict(zip(ids, cli._consensus_pfm(self.cfg, self.out, ids, [self.consensus[c] for c in ids])))
        return self._get('pfms', load)

    def plot_cluster_sizes(self, n: int = 30, save=None):
        fig = P.plot_cluster_sizes(self.clusters, n, self.colors[self.label_a], self.colors[self.label_b], self.label_a,
                                   self.label_b, title=f'{len(self.clusters)} clusters; the {n} largest',
                                   directions=self.directions)
        return self._finish(fig, save)

    def plot_cluster_members(self, cluster: Optional[int] = None, n: int = 5, save=None):
        """A cluster's consensus (default the largest) beside n of its seqlets, each on the strand it was called."""
        cluster = int(self.clusters['cluster'].iloc[0]) if cluster is None else int(cluster)
        meta = self.seqlets.meta
        sub = cli._with_sequences(self.cfg, self.seqlets.take(np.flatnonzero(meta['cluster'].to_numpy() == cluster)[:n]))
        fig = P.plot_logo_grid([[(self.logos[cluster], f'cl{cluster} consensus')] +
                                [(sub.get_contribution(k), sub.meta['coord'].iat[k]) for k in range(len(sub))]],
                               width=7.0, title_size=5.5)
        return self._finish(fig, save)

    # -- JASPAR ----------------------------------------------------------------------------------
    def run_families(self, n: int = 10) -> pd.DataFrame:
        """`diffgrammar families`: JASPAR matches and subfamilies; the n largest clusters with their match."""
        self._step(cli.step_families)
        ann = self.annotations
        print(f'{len(ann)} JASPAR matrices in {ann["group"].nunique()} families and {ann["subfamily"].nunique()} '
              f'subfamilies; {self.families["subfamily"].nunique()} subfamilies among {len(self.families)} clusters')
        return self.families.sort_values('n_seqlets', ascending=False)[
            ['cluster', 'n_seqlets', 'tf', 'match_p', 'group', 'subfamily', 'top_tfs']].head(n)

    @property
    def families(self) -> pd.DataFrame:
        return self._get('families', lambda: pd.read_csv(self.out / 'families' / 'cluster_families.csv'))

    @property
    def annotations(self) -> pd.DataFrame:
        return self._get('annotations', lambda: pd.read_csv(self.out / 'families' / 'jaspar_subfamilies.csv'))

    @property
    def hits(self) -> Dict[int, list]:
        return self._get('hits', lambda: {int(k): v for k, v in
                                          json.loads((self.out / 'jaspar_matches.json').read_text()).items()})

    @property
    def jaspar(self):
        """(ids, names, pwms) of the JASPAR file in the config."""
        from .jaspar import load_meme
        return self._get('jaspar', lambda: load_meme(self.cfg['jaspar']['meme']), static=True)

    def plot_jaspar_matches(self, n: int = 6, save=None):
        """The n largest clusters above their best JASPAR matrix, in bits, on the strand of the consensus."""
        from .cluster import orient_like
        from .jaspar import information_content
        pwm = dict(zip(self.jaspar[0], self.jaspar[2]))
        top, bottom = [], []
        for c in self.clusters['cluster'].head(n).astype(int):
            best = self.hits[c][0]
            ic = orient_like([information_content(pwm[best['id']])], self.consensus[c], device=self.device)[0]
            top.append((self.logos[c], f'cl{c}'))
            bottom.append((ic, f"{best['tf']}  p = {best['pval']:.0e}"))
        fig = P.plot_logo_grid([top, bottom], row_labels=['consensus', 'best JASPAR'], width=7.0)
        return self._finish(fig, save)

    def plot_cluster_report(self, clusters: Optional[Sequence[int]] = None, targets: bool = False, save=None):
        """
        Per cluster and region set: its logo, its seqlets stronger in each condition, and each condition's contribution.
        clusters: these instead of the report's largest. targets: with [expression], a panel per set of the fold changes
        of the genes of the regions where each cluster has a seqlet (each gene once), the set's median dashed.
        """
        ids = self.clusters['cluster'].astype(int).tolist()
        kw = {}
        de, links = (self.expression_table, self.region_genes) if targets else (None, None)
        if de is not None and links is not None and len(links):
            from . import expression as X
            m = self.seqlets.meta
            m = m[m['contrast'] == self.contrast.name]
            shown = clusters if clusters is not None else m['cluster'].unique()
            kw = dict(targets={(int(c), s): X.target_values(de, links, m.loc[(m['cluster'] == c) & (m['set_name'] == s), 'coord'].unique())
                               for c in shown for s in self.sets},
                      target_ref={s: float(np.median(v)) if len(v) else np.nan for s in self.sets
                                  for v in [X.target_values(de, links, m.loc[m['set_name'] == s, 'coord'].unique())]},
                      target_label=f'Nearby genes\nlog2FC {self.label_b}/{self.label_a}')
        fig = cli._cluster_report(self.cfg, self.seqlets.meta, self.thresholds, ids, [self.logos[c] for c in ids], self.hits,
                                  json.loads((self.out / 'contrasts.json').read_text()), clusters=clusters, **kw)
        return self._finish(fig, save) if fig is not None else None

    def plot_cluster_logos(self, n: int = 24, save=None):
        ids = self.clusters['cluster'].astype(int).tolist()
        fig = P.plot_cluster_logos(ids, [self.logos[c] for c in ids], self.clusters, hits=self.hits, n_show=n)
        return self._finish(fig, save)

    def family_matrices(self, family: str) -> pd.DataFrame:
        """The JASPAR matrices of each subfamily of a family."""
        ann = self.annotations
        return ann[ann['group'] == family].groupby('subfamily')['name'].agg(', '.join).to_frame('JASPAR matrices')

    def family_clusters(self, family: str) -> pd.DataFrame:
        """The clusters whose best match is in a family, with their subfamily."""
        f = self.families
        return f[f['group'] == family][['cluster', 'n_seqlets', 'tf', 'subfamily', 'match_p']].sort_values(
            'n_seqlets', ascending=False)

    # -- report --------------------------------------------------------------------------------
    def run_report(self, n: int = 8) -> pd.DataFrame:
        """`diffgrammar report`: motif tables and figures; the n motifs in most regions of each set."""
        self._step(cli.step_report)
        return self.top_motifs(n)

    def top_motifs(self, n: int = 8) -> pd.DataFrame:
        """The n motifs in most regions of each set, from the report's motif table."""
        level = self.cfg['report']['level']
        t = pd.read_csv(self.out / 'report' / f'motif_table_{level}.csv')
        t = t[t['contrast'] == self.contrast.name]
        cols = [level, 'regions', 'prevalence_pct', 'median_effect', 'share_b', 'top_tfs']
        out = pd.concat({self.set_labels.get(s, s): t[t['set_name'] == s].nlargest(n, 'regions')[cols].reset_index(drop=True)
                         for s in self.sets}).round(2)
        return out.rename(columns={'share_b': 'share_raising'}) if self.single else out

    # -- marginalization -----------------------------------------------------------------------
    def run_marginalize(self, action: str = 'run') -> pd.DataFrame:
        """
        `diffgrammar marginalize`: the [marginalize] pairs, computed where the store lacks them (action 'run'),
        then the cooperativity tables and figures; 'plan' only says what is missing. The summary per pair.
        """
        self._step(cli.step_marginalize, action, predictor=self.predictor)
        return self.cooperativity_summary() if action == 'run' else None

    @property
    def store(self):
        from .marginalize import Store
        from .marginalize.cooperativity import settings_of
        return self._get('store', lambda: Store(settings_of(self.cfg)['store']))

    @property
    def design(self):
        from .marginalize.cooperativity import design_of
        return self._get('design', lambda: design_of(self.cfg))

    def cooperativity(self, scan: str = 'line') -> pd.DataFrame:
        """The cooperativity table of a scan ('line' or 'heatmap'): every quantity per position and condition."""
        return self._get(f'coop/{scan}', lambda: pd.read_csv(self.out / 'marginalize' / f'cooperativity_{scan}.csv'))

    def cooperativity_summary(self) -> pd.DataFrame:
        """Per pair, scan and condition: the largest cooperativity in magnitude, where it is and its SEM."""
        return pd.read_csv(self.out / 'marginalize' / 'summary.csv').round(3)

    def plot_marginalization(self, save: bool = False) -> dict:
        """Every marginalization figure of the step, by name; save writes them to <run>/figures."""
        from .marginalize.cooperativity import _readout, conditions, figures, settings_of
        m = settings_of(self.cfg)
        figs = figures(self.store, self.design, conditions(self.cfg, self.store.meta.get('tracks')),
                       colors={'a': self.colors[self.label_a], 'b': self.colors[self.label_b]},
                       sigma=float(m.get('heatmap_sigma', 1.0)), **_readout(m))
        return {k: self._finish(f, k if save else None) for k, f in figs.items()}

    # -- provenance ----------------------------------------------------------------------------
    def provenance(self, n: int = 6) -> pd.DataFrame:
        """The last n entries of run.json."""
        log = pd.DataFrame(json.loads((self.out / 'run.json').read_text()))
        for old, new in (('seqlet_scan_version', 'diffgrammar_version'), ('seqlet_scan_commit', 'diffgrammar_commit')):
            if old in log:      # entries written when the package was still called seqlet-scan
                log[new] = log[new].fillna(log.pop(old)) if new in log else log.pop(old)
        return log[['step', 'time', 'diffgrammar_version', 'diffgrammar_commit']].tail(n)
