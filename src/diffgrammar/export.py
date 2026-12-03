"""
A finished run as one small folder that opens with `diffgrammar view` anywhere: the tables of every step, the
JASPAR file, the marginalization design and tables (not the store), and the attributions of a few regions.

    diffgrammar export config.toml                      -> export_<run name>/ beside the config
    diffgrammar export config.toml --out share --n-regions 20 --n-motifs 5

Attributions are the bulk of a run (tens of GB for a large run), so the export keeps a sample: for each region set, the
`n_motifs` motifs found in most of its regions, and for each of those the `n_regions` regions carrying it with the
largest predicted difference between the conditions (the seqlet budget). Two sets x 5 motifs x 20 regions = up to
200 regions (fewer when a region carries several of the motifs). The viewer says which regions have tracks.

The export's config has relative paths only, so the folder can be zipped, downloaded and opened as it is.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import List, Optional

import pandas as pd

from . import config as C

#: files and folders of the run directory the viewer reads, copied when present
RUN_FILES = ['seqlets', 'merged_seqlets', 'merge_map.npy', 'thresholds.csv', 'budgets.csv', 'seqlet_settings.json',
             'contrasts.json', 'cluster_summary.csv',
             'cluster_consensus', 'labels.npy',
             'jaspar_matches.json', 'families', 'report', 'run.json', 'pairs/cooccurrence.csv', 'marginalize',
             'regions.parquet', 'selection_null.parquet', 'view_cache']
#: the config sections the viewer reads, copied as they are (paths are rewritten separately)
KEEP_SECTIONS = ['seqlets', 'cluster', 'report', 'cooccurrence']


def select_regions(an, n_regions: int = 20, n_motifs: int = 5) -> pd.DataFrame:
    """
    The regions whose attributions the export keeps: per set, the n_motifs clusters in most of its regions and,
    per cluster, the n_regions regions of the set carrying it with the largest budget. One row per (set, cluster,
    region); a region picked for several clusters appears once per cluster.
    """
    from .view import data as V
    mt = V.motif_table(an)
    meta = V.seqlet_meta(an)
    thr = an.thresholds
    thr = thr[thr['contrast'] == an.contrast.name].drop_duplicates('coord').set_index('coord')
    rows = []
    for s in an.sets:
        for c in mt.nlargest(n_motifs, f'n_{s}')['cluster'].astype(int):
            coords = meta.loc[(meta['cluster'] == c) & (meta['set_name'] == s), 'coord'].unique()
            budget = thr.reindex(coords)['budget'].dropna().sort_values(ascending=False).head(n_regions)
            rows += [{'set_name': s, 'cluster': c, 'coord': k, 'budget': float(v), 'rank': r + 1}
                     for r, (k, v) in enumerate(budget.items())]
    return pd.DataFrame(rows, columns=['set_name', 'cluster', 'coord', 'budget', 'rank'])


def _key(k: str) -> str:
    return k if re.fullmatch(r'[A-Za-z0-9_-]+', k) else json.dumps(k)


def _toml(value) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return '[' + ', '.join(_toml(v) for v in value) + ']'
    if isinstance(value, dict):
        return '{ ' + ', '.join(f'{_key(k)} = {_toml(v)}' for k, v in value.items()) + ' }'
    return json.dumps(str(value))


def write_toml(cfg: dict, path: Path) -> None:
    """A config as TOML: one table per section, nested dicts as sub-tables after the section's own keys."""
    lines = []

    def table(name, d):
        scalars = {k: v for k, v in d.items() if v is not None and not (isinstance(v, dict) and v and
                                                                      all(isinstance(x, dict) for x in v.values()))}
        subs = {k: v for k, v in d.items() if k not in scalars and v is not None}
        lines.append(f'[{name}]')
        lines.extend(f'{k} = {_toml(v)}' for k, v in scalars.items())
        lines.append('')
        for k, v in subs.items():
            table(f'{name}.{k}', v)

    for name, d in cfg.items():
        if isinstance(d, dict):
            table(name, d)
    path.write_text('\n'.join(lines))


def export_config(an, selected: Optional[int]) -> dict:
    """The export's config: the viewer's sections of the run config with every path relative to the export."""
    cfg = an.cfg
    out = {'run': {'name': cfg['run'].get('name', ''), 'out_dir': 'results', 'device': 'cpu'}}
    out['attributions'] = {**{k: v for k, v in cfg['attributions'].items() if k != 'max_regions'}, 'root': 'attributions'}
    out['contrasts'] = {name: {k: c[k] for k in ('a', 'b', 'label_a', 'label_b') if k in c}
                        for name, c in cfg['contrasts'].items()}
    for s in KEEP_SECTIONS:
        out[s] = {k: v for k, v in cfg.get(s, {}).items() if not str(k).startswith('_')}
    out['jaspar'] = {k: v for k, v in cfg.get('jaspar', {}).items() if k not in ('meme', 'cache_dir')}
    out['jaspar'].update(meme='jaspar.txt', cache_dir='.')
    if 'marginalize' in cfg:
        from .marginalize.cooperativity import settings_of
        m = settings_of(cfg)
        out['marginalize'] = {k: m[k] for k in ('prediction_space', 'real_space', 'bins', 'heatmap_sigma', 'seq_len')
                              if m.get(k) is not None}
        out['marginalize'].update(store='results/marginalize/store', design='design.json')
    if cfg.get('expression'):
        from . import expression as X
        out['expression'] = {'assign': 'stored', 'described': X.describe(cfg)}
    out['export'] = {'source': cfg.get('_path', ''), 'n_regions_with_attributions': selected}
    return out


def run(cfg: dict, out: Optional[str] = None, n_regions: int = 20, n_motifs: int = 5, log=print) -> Path:
    """Write the export folder of a run and return its path."""
    from .analysis import Analysis
    from .view import data as V
    an = Analysis(cfg['_path'])
    missing = [f for f in ('seqlets/meta.parquet', 'cluster_summary.csv', 'jaspar_matches.json') if not (an.out / f).exists()]
    if missing:
        raise SystemExit(f'{an.out} is not a finished run (missing {", ".join(missing)}); run seqlets, cluster and families first')
    from . import calibrate as CAL
    if CAL.needs_settings(an.cfg):
        raise SystemExit(CAL.missing_message(an.cfg, Path(cfg['_path']).name))
    dst = Path(out) if out else Path(cfg['_path']).parent / f"export_{cfg['run'].get('name') or 'run'}"
    if dst.exists():
        raise SystemExit(f'{dst} exists; remove it or give --out')
    res = dst / 'results'
    for f in RUN_FILES:
        src = an.out / f
        if src.is_dir():
            shutil.copytree(src, res / f, ignore=shutil.ignore_patterns('*.pdf', 'store'))
        elif src.exists():
            (res / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, res / f)
    shutil.copy2(cfg['jaspar']['meme'], dst / 'jaspar.txt')
    if 'marginalize' in cfg and V.coop_dir(an) is not None:
        an.design.save(dst / 'design.json')
        (res / 'marginalize' / 'store').mkdir(parents=True, exist_ok=True)
        shutil.copy2(an.store.path / 'store.json', res / 'marginalize' / 'store' / 'store.json')

    if an.region_table is not None and not (res / 'regions.parquet').exists():
        an.region_table.to_parquet(res / 'regions.parquet')      # the candidates' values, without the attributions beside them
    if an.expression_table is not None:                         # the table and the links, whichever way they were made
        an.expression_table.to_parquet(res / 'expression.parquet')
        an.region_genes.to_parquet(res / 'region_genes.parquet')
    picked = select_regions(an, n_regions, n_motifs)
    picked.to_csv(dst / 'attributions_kept.csv', index=False)
    src_root, n_files = Path(cfg['attributions']['root']), 0
    for coord in picked['coord'].unique():
        try:
            p = an.source.path_for(coord)
        except KeyError:
            log(f'[export] no attribution file for {coord}')
            continue
        target = dst / 'attributions' / p.relative_to(src_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        n_files += 1
    write_toml(export_config(an, n_files), dst / 'config.toml')
    (dst / 'README.txt').write_text(README.format(name=cfg['run'].get('name', ''), n=n_files, n_motifs=n_motifs,
                                                  n_regions=n_regions, sets=', '.join(an.sets)))
    C.load(dst / 'config.toml')                                   # the config must read back
    size = sum(f.stat().st_size for f in dst.rglob('*') if f.is_file()) / 1e6
    log(f'[export] {dst}: {size:.0f} MB, attributions of {n_files} regions '
        f'({n_motifs} motifs x {n_regions} regions per set; {len(picked)} picks, some regions shared)')
    return dst


README = '''diffgrammar run "{name}", exported for viewing.

Open it:    diffgrammar view          (in this folder; prints the address to open)
Install:    see "Viewer" in the diffgrammar README; no GPU and no model are needed.

results/        the tables of every step (seqlets, clusters, JASPAR matches, report, cooperativity)
attributions/   the attributions of {n} regions: for each set ({sets}), the {n_motifs} motifs found in most
                of its regions, and for each the {n_regions} regions carrying it with the largest predicted
                difference (attributions_kept.csv lists them). Other regions open without tracks.
jaspar.txt      the JASPAR matrices the motifs were matched against
config.toml     what the viewer reads; every path is relative to this folder
'''
