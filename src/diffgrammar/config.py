"""
Run configs: one TOML file per analysis, everything a run needs to be repeated.

    [run]          name, out_dir, device
    [attribute]    compute the attributions (diffgrammar.attribute): predictor, regions, genome, seq_len,
                   a / b (or a_prefixes / b_prefixes), label_a / label_b, transform, bins, holdout_chroms,
                   n_steps, selection (lfc, fdr, min_signal, min_pred_frac), out_dir
    [attributions] adapter and its settings (see diffgrammar.adapters); default: what [attribute] writes
    [contrasts.X]  a / b track lists (or a_prefixes / b_prefixes), label_a / label_b; default: the two
                   conditions of [attribute]
    [seqlets]      pct (a share of each record's budget, or "auto": the share at which `coverage` of the regions still
                   have a position above the cut), max_gap, min_size, max_len, max_per_record, budget, polarity, tracks (the tracks
                   seqlets are called on: any of "a", "b", "diff"; default all three), min_track_budget (a region's
                   weaker condition track is called on only when its budget reaches it; "auto": the
                   `floor_percentile`-th percentile of the regions' stronger condition budget), min_budget (a region whose stronger condition budget is
                   below it is left out; 0 = off, for attributions that arrive without a selection),
                   min_track_budget_frac (the same gate as a share of the region's stronger condition track; 0 = off).
                   "auto" values are resolved by the seqlets step and kept in <out_dir>/seqlet_settings.json
                   (diffgrammar.calibrate)
    [cluster]      merge, merge_mode ("signed" or "absolute", see diffgrammar.cluster.merge_overlapping_seqlets),
                   n_subsample, distance_threshold, min_cluster_size, seed, cwm
    [jaspar]       meme, cache_dir, top_n, group_level, linkage, p_cutoff
    [report]       level, denominator, min_cluster_size, sets, set_labels, top_n, n_logos, n_clusters, colours;
                   effect_pairs (diffgrammar.effects), value_units (column -> unit, for the labels of colour bars)
    [marginalize]  optional: pairs, motifs, scans and their settings (see diffgrammar.marginalize.cooperativity)
    [expression]   optional: deseq2, direction, assign ("closest", "table" or "contacts"), genes, assignments
                   or contacts (see diffgrammar.expression)
    [cooccurrence] optional, read by the viewer: min_expected, alpha, seed, max_permutations, diff_min_expected,
                   scan_threshold, scan_window, counts_min_regions (see diffgrammar.view.data.pair_stats,
                   pair_differential and cooc_counts)
    [pair_regression] optional: regions, columns, standard_errors, on, exclude, genome, and the fit's settings
                   (see diffgrammar.pair_regression)

A config with [attribute] needs neither [attributions] nor [contrasts]: the attribute step writes one attribution
per condition, named by its label, into `[attribute] out_dir` (default <out_dir>/attributions), and the contrast is
label_b minus label_a over them.

Single-track runs: [attribute] `tracks` instead of a / b analyses each listed track on its own, no comparison. Every
track becomes its own run, <out_dir>/<track>, with its attributions in <attribute out_dir>/<track> and a config.toml
written there (for_track, write_track_config), so each opens and exports like any run. The tracks share one
marginalization store, <out_dir>/marginalize/store, as it holds every model track's predictions. A config whose [attribute]
(or contrast) has `b` and no `a` is one such run.
"""
from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
import time
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:                                    # pragma: no cover
    import tomli as tomllib

DEFAULTS = {
    'run': {'device': 'cuda', 'out_dir': 'results'},
    'seqlets': {'pct': 'auto', 'coverage': 0.95,  # the cut: the share at which 95% of the regions keep a position above it
                'max_gap': 1, 'min_size': 4, 'max_len': 30, 'max_per_record': 20,
                'split_frac': 0.3, 'budget': 'auto', 'polarity': True,
                'tracks': ['a', 'b', 'diff'],      # each condition and their difference (contrast.TRACKS)
                'min_track_budget': 'auto',        # a region's weaker condition track is called on only above the
                'floor_percentile': 5,             # 5th percentile of the regions' stronger condition budget
                'min_budget': 0.0,                 # regions below it are left out (0 = off)
                'min_track_budget_frac': 0.0},     # the floor as a share of the stronger track (0 = off; diffgrammar.calibrate)
    'cluster': {'merge': True, 'merge_mode': 'signed',       # or 'absolute'
                'n_subsample': 20000, 'distance_threshold': 0.05, 'min_cluster_size': 3, 'seed': 42,
                'cwm': 'contribution'},      # or 'hypothetical'
    'jaspar': {'top_n': 5, 'group_level': 'family', 'linkage': 'complete', 'p_cutoff': 0.05},
    'report': {'level': 'subfamily', 'denominator': 'attributed', 'min_cluster_size': 30, 'top_n': 20,
               'n_logos': 24, 'n_clusters': 26, 'color_by': 'none'},
}
#: config keys that hold paths; relative values are resolved against the config file's directory
PATH_KEYS = {'out_dir', 'root', 'genome', 'budget_table', 'meme', 'cache_dir', 'store', 'design', 'regions',
             'exclude_beds', 'predictor', 'deseq2', 'assignments', 'genes', 'standard_errors', 'contacts'}


def _resolve(value, base: Path):
    if isinstance(value, list):
        return [_resolve(v, base) for v in value]
    if not isinstance(value, str):
        return value
    if re.fullmatch(r'[A-Za-z_][\w.]*:\w+', value) and not value.split(':')[0].endswith('.py'):
        return value                                 # predictor spec 'package.module:function', not a path
    head, sep, func = value, '', ''
    if value.count('.py:') == 1:                     # predictor spec 'file.py:function'
        head, func = value.split('.py:')
        head, sep = head + '.py', ':'
    p = Path(head)
    return (str(p if p.is_absolute() else (base / p).resolve())) + (sep + func if sep else '')


def _resolve_paths(node, base: Path):
    for k, v in node.items():
        if isinstance(v, dict):
            _resolve_paths(v, base)
        elif k in PATH_KEYS:
            node[k] = _resolve(v, base)


def load(path) -> dict:
    path = Path(path)
    with open(path, 'rb') as fh:
        cfg = tomllib.load(fh)
    base = path.resolve().parent
    for section, values in DEFAULTS.items():
        cfg.setdefault(section, {})
        for k, v in values.items():
            cfg[section].setdefault(k, v)
    _resolve_paths(cfg, base)
    if 'attribute' in cfg:
        _from_attribute(cfg)
    if 'jaspar' in cfg and 'meme' not in cfg['jaspar']:
        from .jaspar import default_meme
        cfg['jaspar'].setdefault('cache_dir', str(default_meme().parent))
        cfg['jaspar']['meme'] = str(Path(cfg['jaspar']['cache_dir']) / default_meme().name)
    cfg['_path'] = str(path.resolve())
    return cfg


def _from_attribute(cfg: dict) -> None:
    """[attributions] and [contrasts] from [attribute] where the config leaves them out (not for `tracks`, whose
    runs are per track: for_track)."""
    a = cfg['attribute']
    a.setdefault('out_dir', cfg.get('attributions', {}).get('root') or str(Path(cfg['run']['out_dir']) / 'attributions'))
    if 'tracks' in a:
        return
    cfg.setdefault('attributions', {'adapter': 'peak_npz', 'root': a['out_dir'], 'pattern': '*/peaks/*.npz',
                                    'set_field': 'class'})
    lb = a.get('label_b', 'B')
    if 'a' not in a and 'a_prefixes' not in a:            # one condition: B alone, the contrast named after it
        cfg.setdefault('contrasts', {lb: {'b': [lb], 'label_b': lb}})
        return
    la = a.get('label_a', 'A')
    cfg.setdefault('contrasts', {'conditions': {'a': [la], 'b': [lb], 'label_a': la, 'label_b': lb}})


def tracks_of(cfg: dict) -> list:
    """The tracks of a single-track config ([attribute] tracks), each its own run; [] for any other config."""
    t = cfg.get('attribute', {}).get('tracks')
    return [t] if isinstance(t, str) else list(t or [])


def for_track(cfg: dict, track: str) -> dict:
    """
    The run of one track of a single-track config: [attribute] with `b = [track]` and no A, run.out_dir
    <out_dir>/<track>, its attributions in <attribute out_dir>/<track>, and [attributions] and [contrasts] from that.
    """
    tracks = tracks_of(cfg)
    if track not in tracks:
        raise ValueError(f'{track!r} is not one of [attribute] tracks {tracks}')
    c = copy.deepcopy({k: v for k, v in cfg.items() if k not in ('attributions', 'contrasts')})
    a = c['attribute']
    for k in ('tracks', 'a', 'a_prefixes', 'b_prefixes', 'label_a'):
        a.pop(k, None)
    a['b'], a['label_b'] = [track], track
    a['out_dir'] = str(Path(a['out_dir']) / track)
    run = c['run']
    if 'marginalize' in c:           # one store for every track: it holds the predictions of all the model's tracks
        c['marginalize'].setdefault('store', str(Path(run['out_dir']) / 'marginalize' / 'store'))
    run['out_dir'] = str(Path(run['out_dir']) / track)
    run['name'] = f"{run['name']} {track}" if run.get('name') else track
    c['_path'] = str(Path(run['out_dir']) / 'config.toml')
    _from_attribute(c)
    return c


def write_track_config(cfg: dict) -> Path:
    """A single track's run config as <out_dir>/config.toml (paths absolute, the run folder as `.`), so the run opens
    with `diffgrammar view` and Analysis like any other."""
    from .export import write_toml
    out = out_dir(cfg)
    c = {k: copy.deepcopy(v) for k, v in cfg.items() if not k.startswith('_')}
    c['run']['out_dir'] = '.'
    c['jaspar'] = {k: v for k, v in c.get('jaspar', {}).items() if k != 'cache_dir' or v != str(Path(c['jaspar']['meme']).parent)}
    write_toml(c, out / 'config.toml')
    return out / 'config.toml'


def out_dir(cfg) -> Path:
    p = Path(cfg['run']['out_dir'])
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_auto(cfg) -> bool:
    """The numbers behind the "auto" thresholds of [seqlets], from the run directory once the seqlets step ran
    (calibrate.apply_settings); True when the config holds numbers only."""
    from .calibrate import apply_settings
    return apply_settings(cfg)


def provenance(cfg, step: str, extra: dict | None = None) -> dict:
    """Appended to run.json in the run directory each time a step finishes."""
    import diffgrammar
    repo = Path(diffgrammar.__file__).resolve().parents[2]
    try:
        commit = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True,
                                text=True, timeout=5).stdout.strip() or 'uncommitted'
        dirty = bool(subprocess.run(['git', '-C', str(repo), 'status', '--porcelain'], capture_output=True,
                                    text=True, timeout=5).stdout.strip())
    except Exception:
        commit, dirty = 'unknown', None
    entry = {'step': step, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'diffgrammar_version': diffgrammar.__version__,
             'diffgrammar_commit': commit, 'diffgrammar_dirty': dirty, 'config': cfg['_path'], **(extra or {})}
    f = out_dir(cfg) / 'run.json'
    log = json.loads(f.read_text()) if f.exists() else []
    log.append(entry)
    f.write_text(json.dumps(log, indent=1))
    return entry
