"""
The tables the viewer shows, computed in Python from the files of a finished run: one row per motif (cluster),
a motif's seqlets, regions, JASPAR matches and co-occurring partners, and one region read from the attribution
store when it is opened. The app only selects and draws; nothing here writes to the run directory but the co-occurrence cache below.

    from diffgrammar import Analysis
    from diffgrammar.view import data as V
    an = Analysis('config.toml')
    V.motif_table(an)                                 # one row per cluster
    ex = V.region(an, 'chr10:100095297-100095497')    # an analysis.Example with the region's clustered seqlets

Two statistics the report does not have are computed here. The enrichment test of motif_table: regions carrying
the motif in one set against the other, over the report's denominator (two-sided Fisher, BH over clusters). And
co-occurrence, pair_stats: how often two motifs share a region against a shuffle of the motif labels, by
permutation, tested in two stages (motifs, then their partners). Its permutation p-values are the one thing saved
beside the run, in <out_dir>/view_cache, as they take seconds to minutes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .. import summaries as S
from ..analysis import Analysis, Example
from .. import scan as _scan
from ..attribute import _bh
from ..contrast import contrast_record
from .. import seqlets as SQ

JASPAR_URL = 'https://jaspar.elixir.no/matrix/{id}/'


def has(an: Analysis, path: str) -> bool:
    """Whether the run directory holds path (a step's output), so a panel can say which step to run."""
    return (an.out / path).exists()


def ratio_sets(an: Analysis) -> Optional[List[str]]:
    """[numerator, denominator] of the prevalence ratio: B over A (differential_sets), as every comparison of the classes."""
    d = differential_sets(an)
    return [d[1], d[0]] if d else None


def seqlet_meta(an: Analysis) -> pd.DataFrame:
    """
    The seqlets of the analysis contrast (one row per site, with several tracks: Analysis.seqlets), each with idx (its
    position in an.seqlets, for its CWM) and, once `families` ran, the tf / group / subfamily of its cluster's best
    JASPAR match.
    """
    def load():
        meta = an.seqlets.meta.assign(idx=np.arange(len(an.seqlets)))
        meta = meta[meta['contrast'] == an.contrast.name]
        if has(an, 'families/cluster_families.csv'):
            meta = meta.merge(an.families[['cluster', 'tf', 'group', 'subfamily']], on='cluster', how='left')
        if an.single:                # one condition: a seqlet's own contribution is that condition's
            meta = meta.assign(mot_max_a=np.nan, mot_max_b=meta['mot_max'])
        return meta.reset_index(drop=True)
    return an._get('view/meta', load)


def motif_table(an: Analysis) -> pd.DataFrame:
    """
    One row per cluster: its best JASPAR match, seqlets, regions and prevalence (%) in each set (n_<set>,
    pct_<set>, over the report's denominator), the log2 prevalence ratio of the report (summaries.prevalence_ratio)
    with its Fisher p and BH q, the share of seqlets stronger in B and equal in both (share_b, share_equal), and the
    median contribution of each condition at the seqlets (mot_max_a, mot_max_b).
    """
    def load():
        meta = seqlet_meta(an)
        den = S.denominators(meta, an.thresholds, an.cfg['report']['denominator'])
        long = S.motif_table(meta, level='cluster', den=den)
        long = long[long['set_name'].isin(an.sets)]
        g = meta.groupby('cluster')
        t = pd.DataFrame({'seqlets': g.size(), 'regions': g['coord'].nunique(),
                          'share_b': g['sign'].apply(lambda s: float((s > 0).mean())),
                          'share_equal': g['sign'].apply(lambda s: float((s == 0).mean()))})
        if {'mot_max_a', 'mot_max_b'} <= set(meta.columns):
            t['median_a'], t['median_b'] = g['mot_max_a'].median(), g['mot_max_b'].median()
        for s in an.sets:
            ls = long[long['set_name'] == s].set_index('cluster')
            t[f'n_{s}'] = ls['regions'].reindex(t.index).fillna(0).astype(int)
            t[f'pct_{s}'] = ls['prevalence_pct'].reindex(t.index).fillna(0.0)
        rs = ratio_sets(an)
        if rs:
            t['log2_ratio'] = S.prevalence_ratio(long, 'cluster', *rs).reindex(t.index)
            t['p'] = _fisher(t, den, rs, an.contrast.name)
            t['q'] = _bh(t['p'].to_numpy())
        if has(an, 'families/cluster_families.csv'):
            fam = an.families.set_index('cluster')
            t = fam[['tf', 'subfamily', 'match_p']].join(t, how='right')
        return t.reset_index().sort_values('seqlets', ascending=False, ignore_index=True)
    return an._get('view/motifs', load)


GROUP_LEVELS = ('subfamily', 'group', 'tf')      # the families table's names for subfamily, family and best JASPAR match


def group_table(an: Analysis, level: str = 'subfamily') -> pd.DataFrame:
    """
    The clusters by subfamily, family ('group') or best JASPAR match ('tf'), for the analysis contrast, every cluster
    counted, also those under the report's min_cluster_size: one row per name with key, clusters (their ids, most
    seqlets first), n_clusters, seqlets, regions (all sets), regions|<set> and pct|<set> (the set's regions with a
    seqlet in one of its clusters, % of the report's denominator), log2_ratio (B over A, summaries.prevalence_ratio;
    with two classes), share_b and share_equal (its seqlets stronger in B, and equal in both) and top_tfs (the best
    matches of its seqlets, most first). Most regions first.
    """
    if level not in GROUP_LEVELS:
        raise ValueError(f'level is one of {GROUP_LEVELS}, not {level!r}')

    def load():
        r = an.cfg['report']
        meta, c = an.seqlets.meta, an.contrast.name
        fam = an.families
        den = S.denominators(meta, an.thresholds, r['denominator'])
        lab = S.label_seqlets(meta, fam, min_cluster_size=1)
        lab = lab[(lab['contrast'] == c) & lab['set_name'].isin(an.sets)]
        if lab.empty:
            return pd.DataFrame()
        long = S.motif_table(lab, level=level, den=den)
        sets = [s_ for s_ in an.sets if s_ in set(long['set_name'])]
        g = lab.groupby(level)
        out = pd.DataFrame({'clusters': g['cluster'].agg(lambda v: [int(k) for k in v.value_counts().index]),
                            'seqlets': g.size(), 'share_b': g['sign'].agg(lambda v: float((v > 0).mean())),
                            'share_equal': g['sign'].agg(lambda v: float((v == 0).mean())),
                            'top_tfs': g['tf'].agg(lambda v: ', '.join(v.value_counts().index[:3]))})
        out['n_clusters'] = out['clusters'].map(len)
        for s_ in sets:
            ls = long[long['set_name'] == s_].set_index(level)
            out[f'regions|{s_}'] = ls['regions'].reindex(out.index).fillna(0).astype(int)
            out[f'pct|{s_}'] = ls['prevalence_pct'].reindex(out.index).fillna(0.0)
        out['regions'] = sum(out[f'regions|{s_}'] for s_ in sets)
        pair = differential_sets(an)
        if pair:
            out['log2_ratio'] = S.prevalence_ratio(long, level, pair[1], pair[0]).reindex(out.index)
        out = out.rename_axis('key').reset_index().sort_values(['regions', 'seqlets'], ascending=False, ignore_index=True)
        out.attrs.update(level=level, sets=sets, denominator=r['denominator'])
        return out
    return an._get(f'view/groups/{level}', load)


def group_expression(an: Analysis, level: str = 'subfamily') -> Dict[str, pd.DataFrame]:
    """
    Per name of group_table at `level`, its candidate TFs in the run's expression table (expression.tf_members: the
    TFs of its JASPAR matrices and the best matches of its largest cluster): gene, log2fc (B over A), padj. Empty
    without [expression].
    """
    def load():
        de = an.expression_table
        t = group_table(an, level)
        if de is None or t.empty:
            return {}
        from .. import expression as X
        ann = an.annotations.assign(tf=an.annotations['name']) if level == 'tf' else an.annotations
        return X.tf_members(de, ann, an.families, an.hits, level, t['key'].tolist())
    return an._get(f'view/group_expression/{level}', load)


def group_report_table(an: Analysis, level: str, key: str) -> pd.DataFrame:
    """
    The numbers of the report's cluster figure (figures.group_report) for the clusters of one name of group_table, for
    a chart to draw: one row per cluster and report set, in the figure's order (stronger in B first, similar logos
    together, as cli._cluster_report orders them; `row`), with its seqlets stronger in A and in B and equal in both (n_a,
    n_b, n_eq), the box of
    each condition's contribution at them (a_ and b_ + whislo, q1, med, q3, whishi, n: matplotlib's boxplot_stats, as
    the figure draws them) and, with [expression], the box of the fold changes of the genes of the regions where it has
    a seqlet (g_ + the same; each gene once). attrs: sets, split (the rows stronger in B), header (set -> regions with
    a seqlet, regions attributed) and ref (set -> the median fold change over the set's regions). Empty for seqlets
    called before mot_max_a / mot_max_b were stored, as the figure is then None.
    """
    def load():
        from matplotlib.cbook import boxplot_stats
        from ..cluster import compute_distance_matrix
        meta = an.seqlets.meta
        if an.single:                # one condition: a seqlet's own contribution is that condition's
            meta = meta.assign(mot_max_a=np.nan, mot_max_b=meta['mot_max'])
        t = group_table(an, level)
        rows = t[t['key'] == key] if len(t) else t
        if rows.empty or not {'mot_max_a', 'mot_max_b'} <= set(meta.columns):
            return pd.DataFrame()
        clusters = list(rows['clusters'].iat[0])
        sets = an.cfg['report'].get('sets') or sorted(meta['set_name'].unique())
        in_b, in_a = S.report_clusters(meta[meta['cluster'].isin(clusters)], sets, n=len(clusters), min_seqlets=1)
        order = []
        for grp in (in_b, in_a):                                  # similar motifs together, within each direction
            if len(grp) >= 3:
                sim = 1.0 - compute_distance_matrix([an.logos[c] for c in grp], device=an.cfg['run']['device'],
                                                    metric='correlation')[0]
                order += S.order_by_similarity(grp, sim)
            else:
                order += list(grp)
        m = meta[(meta['contrast'] == an.contrast.name) & meta['set_name'].isin(sets)]
        de, links = an.expression_table, an.region_genes
        genes = de is not None and links is not None and len(links) > 0
        if genes:
            from .. import expression as X

        def box(prefix: str, v) -> dict:
            v = np.asarray(v, float)
            v = v[np.isfinite(v)]
            if not len(v):
                return {f'{prefix}n': 0}
            b = boxplot_stats(v)[0]
            return {**{f'{prefix}{k}': float(b[k]) for k in ('whislo', 'q1', 'med', 'q3', 'whishi')}, f'{prefix}n': len(v)}
        out = []
        for i, c in enumerate(order):
            for s in sets:
                g = m[(m['cluster'] == c) & (m['set_name'] == s)]
                row = {'row': i, 'cluster': int(c), 'set_name': s, 'n_a': int((g['sign'] < 0).sum()),
                       'n_b': int((g['sign'] > 0).sum()), 'n_eq': int((g['sign'] == 0).sum()),
                       **box('a_', g['mot_max_a']), **box('b_', g['mot_max_b'])}
                if genes:
                    row.update(box('g_', X.target_values(de, links, g['coord'].unique())))
                out.append(row)
        out = pd.DataFrame(out)
        for col in (f'{p}{k}' for p in ('a_', 'b_') for k in ('whislo', 'q1', 'med', 'q3', 'whishi')):
            if col not in out:       # no seqlet with that condition's value (a single-track run has no A)
                out[col] = np.nan
        attributed = an.thresholds.groupby(['set_name', 'contrast'])['coord'].nunique()
        ref = {}
        if genes:
            for s in sets:
                v = X.target_values(de, links, m.loc[m['set_name'] == s, 'coord'].unique())
                ref[s] = float(np.median(v)) if len(v) else np.nan
        out.attrs.update(sets=sets, split=len(in_b), ref=ref,
                         header={s: (int(m.loc[m['set_name'] == s, 'coord'].nunique()),
                                     int(attributed.get((s, an.contrast.name), 0))) for s in sets})
        return out
    return an._get(f'view/group_report/{level}/{key}', load)


def _fisher(t: pd.DataFrame, den: pd.Series, sets: List[str], contrast: str) -> pd.Series:
    """Two-sided Fisher test of regions with the motif in sets[0] against sets[1], each over its denominator."""
    from scipy.stats import fisher_exact
    n1, n2 = int(den.get((sets[0], contrast), 0)), int(den.get((sets[1], contrast), 0))
    a, c = t[f'n_{sets[0]}'].to_numpy(), t[f'n_{sets[1]}'].to_numpy()
    return pd.Series([fisher_exact([[x, n1 - x], [y, n2 - y]])[1] for x, y in zip(a, c)], index=t.index)


def motif_seqlets(an: Analysis, cluster: int) -> pd.DataFrame:
    """The seqlets of a cluster, with their centre in input coordinates."""
    m = seqlet_meta(an)
    m = m[m['cluster'] == cluster]
    return m.assign(centre=(m['start'] + m['end'] - 1) / 2)


def motif_regions(an: Analysis, cluster: int) -> pd.DataFrame:
    """
    The regions carrying a cluster: its seqlets there, the strongest one's mot_max (a site equal in both conditions
    has none and ranks last), every seqlet of the region, and the other motifs of the region, strongest region first.
    """
    meta = seqlet_meta(an)
    meta = meta.assign(name=motif_names(meta))
    mine = meta[meta['cluster'] == cluster]
    sub = meta[meta['coord'].isin(mine['coord'].unique())]
    top = mine.loc[mine['mot_max'].abs().fillna(0.0).groupby(mine['coord']).idxmax()].set_index('coord')
    others = sub[sub['cluster'] != cluster].groupby('coord')['name'].agg(lambda v: ', '.join(dict.fromkeys(v)))
    out = pd.DataFrame({'set_name': top['set_name'], 'seqlets': mine.groupby('coord').size(),
                        'mot_max': top['mot_max'], 'all_seqlets': sub.groupby('coord').size(),
                        'other_motifs': others}).fillna({'other_motifs': ''})
    return (out.rename_axis('coord').reset_index()
            .sort_values('mot_max', key=np.abs, ascending=False, ignore_index=True))


def motif_names(meta: pd.DataFrame) -> pd.Series:
    """Each seqlet's motif name: its cluster's best JASPAR match, else cl<id>."""
    cl = 'cl' + meta['cluster'].astype(str)
    return meta['tf'].fillna(cl) if 'tf' in meta else cl


def jaspar_hits(an: Analysis, cluster: int) -> pd.DataFrame:
    """The cluster's JASPAR matches as the families step stored them (best first), with a link to each matrix."""
    hits = pd.DataFrame(an.hits.get(int(cluster), []), columns=['tf', 'id', 'pval'])
    return hits.assign(url=hits['id'].map(lambda i: JASPAR_URL.format(id=i)))


def aligned_logos(an: Analysis, cluster: int, matrix_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    The cluster's contribution logo and a JASPAR matrix in bits, on the strand and at the offset that align it best
    to the cluster consensus (the alignment of orient_like, which plot_jaspar_matches uses for the strand only),
    both zero-padded to one frame so that aligned positions share a column.
    """
    from ..align import compare
    from ..jaspar import information_content
    from ..seqlets import reverse_complement_cwm
    ids, _, pwms = an.jaspar
    ic = information_content(dict(zip(ids, pwms))[matrix_id])
    _, off, rc = compare([ic], [an.consensus[int(cluster)]], metric='correlation_pvalue',
                                                 min_overlap=4, device='cpu', batchsize=256,
                                                 return_alignment=True)
    jas = reverse_complement_cwm(ic) if rc[0, 0] else ic
    logo, o = an.logos[int(cluster)], int(off[0, 0])         # jas[k] sits at logo position k + o
    lo, hi = min(0, o), max(len(logo), o + len(jas))
    a, b = np.zeros((hi - lo, 4)), np.zeros((hi - lo, 4))
    a[-lo:-lo + len(logo)] = logo
    b[o - lo:o - lo + len(jas)] = jas
    return a, b


def regions_with_seqlets(an: Analysis) -> pd.DataFrame:
    """Every region with a seqlet under the contrast: set, number of seqlets and the motifs present."""
    meta = seqlet_meta(an)
    return (meta.assign(name=motif_names(meta))
            .groupby('coord').agg(set_name=('set_name', 'first'), seqlets=('cluster', 'size'),
                                  motifs=('name', lambda v: ', '.join(dict.fromkeys(v))))
            .reset_index().sort_values('seqlets', ascending=False, ignore_index=True))


def available_regions(an: Analysis) -> Optional[set]:
    """
    The regions whose attribution file is present, or None when the store covers every attributed region (then
    nothing is checked). An export keeps a sample of the attributions (diffgrammar.export), so the viewer says
    which regions open with tracks.
    """
    def load():
        src = an.source
        if not hasattr(src, 'files') or len(src.files()) >= an.thresholds['coord'].nunique():
            return None
        out = set()
        for f in src.files():
            m = src.metadata(f)
            out.add(f"{m['chrom']}:{m['start']}-{m['end']}" if {'chrom', 'start', 'end'} <= set(m)
                    else m.get('peak_id', f.stem))
        return out
    return an._get('view/available', load)


def has_tracks(an: Analysis, coords: pd.Series) -> pd.Series:
    """Whether each region opens with tracks (see available_regions)."""
    avail = available_regions(an)
    return pd.Series(True, index=coords.index) if avail is None else coords.isin(avail)


def region(an: Analysis, coord: str, set_name: Optional[str] = None) -> Example:
    """
    One region under the analysis contrast, read from the attribution store, with its stored seqlets (clustered,
    polarity-corrected sign) in place of a fresh seqlet call. Example.tracks gives the A and B contributions and B − A
    by size. A region in several sets has seqlets in each: it is read in `set_name`, by default the first set holding
    the contrast.
    As in Analysis.example, the record says where input 0 lies in the genome (genomic_chrom, genomic_start) when
    the file's metadata allows it (Analysis.genomic_offset), so the figures label genome coordinates.
    """
    src = an.source
    regions = (src.region(p) for p in src.paths_for(coord)) if hasattr(src, 'paths_for') else \
        (x for x in src.regions() if x.region == coord)
    rec, r = None, None
    for r in regions:
        if r is None or r.region != coord or (set_name is not None and r.set_name != set_name):
            continue
        rec = contrast_record(r, an.contrast, an.cfg['seqlets']['budget'])
        if rec is not None:
            break
    if rec is None:
        raise KeyError(coord)
    g = an.genomic_offset(coord, len(rec['contributions']))
    if g:
        rec['genomic_chrom'], rec['genomic_start'] = g
    rows = seqlet_meta(an)
    rows = rows[(rows['coord'] == coord) & (rows['set_name'] == rec['set_name'])].sort_values('start')
    return Example(rec, np.asarray(r.onehot, np.float32), rows.to_dict('records'), [], labels=(an.label_a, an.label_b))

def seqlet_loci(ex: Example, gap: int = 200) -> List[List[dict]]:
    """The region's seqlets grouped along the input (region() sorts them): neighbours at most gap bp apart share a locus."""
    loci: List[List[dict]] = []
    for s in ex.seqlets:
        if loci and s['start'] - loci[-1][-1]['end'] <= gap:
            loci[-1].append(s)
        else:
            loci.append([s])
    return loci


def strongest_locus(loci: List[List[dict]], cluster: Optional[int] = None) -> int:
    """
    The index of the locus holding the strongest seqlet of `cluster` (of any cluster when it has none here); a site
    equal in both conditions, with no mot_max, counts as the weakest.
    """
    def best(keep):
        return max((np.nan_to_num(abs(s['mot_max'])), k) for k, l in enumerate(loci) for s in l if keep(s))[1]
    if cluster is not None and any(int(s['cluster']) == int(cluster) for l in loci for s in l):
        return best(lambda s: int(s['cluster']) == int(cluster))
    return best(lambda s: True)


def seqlet_logos(an: Analysis, rows: List[dict]) -> List[np.ndarray]:
    """The contribution of each seqlet (rows from seqlet_meta / region), as stored by the seqlets step."""
    return [an.seqlets.get_contribution(int(r['idx'])) for r in rows]


# -- the region browser (the Co-occurrence page) ----------------------------------------------------------

LEVELS = ('subfamily', 'cluster')
TOP_MOTIFS, TOP_PARTNERS = 8, 6


def motif_labels(an: Analysis, level: str = 'subfamily') -> pd.DataFrame:
    """
    One row per cluster: `key`, what the browser groups by at `level` (the JASPAR subfamily of the cluster's best
    match, or the cluster itself), `label`, a key's short text (the best-match TFs of the subfamily's clusters, two
    at most, or 'cl12 HNF4G'), and `full`, the subfamily's name.
    """
    if level not in LEVELS:
        raise ValueError(f'level is one of {LEVELS}, not {level!r}')
    cl = an.clusters[['cluster', 'n_seqlets']].astype({'cluster': int})
    fam = an.families[['cluster', 'tf', 'subfamily']] if has(an, 'families/cluster_families.csv') else \
        pd.DataFrame(columns=['cluster', 'tf', 'subfamily'])
    t = cl.merge(fam, on='cluster', how='left')
    t['tf'] = t['tf'].where(t['tf'].notna(), None)
    cid = 'cl' + t['cluster'].astype(str)
    if level == 'cluster':
        t['key'] = cid
        t['label'] = cid + t['tf'].map(lambda v: f' {v}' if v else '')
        t['full'] = t['subfamily'].where(t['subfamily'].notna(), t['label'])
    else:
        t['key'] = t['subfamily'].where(t['subfamily'].notna(), cid)
        names = (t.sort_values('n_seqlets', ascending=False).groupby('key')['tf']
                 .agg(lambda v: list(dict.fromkeys(x for x in v if x))))
        t['label'] = t['key'].map(lambda k: '/'.join(names[k][:2]) + (f' +{len(names[k]) - 2}' if len(names[k]) > 2 else '')
                                  if names[k] else k)
        t['full'] = t['key']
    return t[['cluster', 'key', 'label', 'full', 'n_seqlets']].sort_values('cluster').reset_index(drop=True)


def measured_difference(an: Analysis) -> pd.Series:
    """The measured B − A difference per region from the attribute step's candidates table; empty without one."""
    try:
        c = an.candidates
    except (FileNotFoundError, KeyError, ValueError, OSError):
        return pd.Series(dtype=float)
    if 'meas_diff' not in c:
        return pd.Series(dtype=float)
    coord = c['chrom'].astype(str) + ':' + c['start'].astype(int).astype(str) + '-' + c['end'].astype(int).astype(str)
    return pd.Series(c['meas_diff'].to_numpy(float), index=coord).groupby(level=0).first()


def region_table(an: Analysis, level: str = 'subfamily') -> pd.DataFrame:
    """
    One row per region with a seqlet, what the browser draws: set_name; n, its seqlets; best, the |mot_max| of the
    strongest; cluster, that seqlet's cluster; dominant / dominant_label, its key at `level`; partner /
    partner_label, the key of the second strongest seqlet ('alone' without one; a second site of the same motif
    reads '<key> x2'); motifs, every motif present; budget, the signed predicted B − A; measured, the measured
    difference when the run has candidates; tracks, whether the region opens in this folder; n_jitter, n spread
    a little for the map.
    """
    def load():
        lab = motif_labels(an, level).set_index('cluster')
        m = seqlet_meta(an)
        m = m.assign(name=motif_names(m), key=m['cluster'].map(lab['key']), label=m['cluster'].map(lab['label']),
                     strength=m['mot_max'].abs().fillna(0.0)).sort_values(['coord', 'strength'], ascending=[True, False])
        g = m.groupby('coord', sort=True)
        first = g.head(1).set_index('coord')
        second = g.nth(1).set_index('coord')
        out = pd.DataFrame({'set_name': first['set_name'], 'n': g.size(), 'best': first['strength'],
                            'cluster': first['cluster'].astype(int), 'dominant': first['key'],
                            'dominant_label': first['label'],
                            'motifs': g['name'].agg(lambda v: ', '.join(dict.fromkeys(v)))})
        out['partner'] = second['key'].reindex(out.index)
        out['partner_label'] = second['label'].reindex(out.index)
        same = out['partner'].notna() & (out['partner'] == out['dominant'])
        out.loc[same, 'partner'] = out.loc[same, 'dominant'] + ' x2'
        out.loc[same, 'partner_label'] = out.loc[same, 'dominant_label'] + ' \u00d72'
        out[['partner', 'partner_label']] = out[['partner', 'partner_label']].fillna('alone')
        thr = an.thresholds
        thr = thr[thr['contrast'] == an.contrast.name].drop_duplicates('coord').set_index('coord')
        out['budget'] = thr['signed_budget' if 'signed_budget' in thr else 'budget'].reindex(out.index)
        out['measured'] = measured_difference(an).reindex(out.index)
        out = out.rename_axis('coord').reset_index()
        out['tracks'] = has_tracks(an, out['coord'])
        out['n_jitter'] = out['n'] + np.random.default_rng(0).uniform(-0.3, 0.3, len(out))
        return out
    return an._get(f'view/regions/{level}', load)


def similarity_positions(an: Analysis, level: str = 'subfamily') -> pd.DataFrame:
    """
    The motif keys of `level` on one similarity axis, for the browser's colours: the clusters' consensus CWMs are
    compared at their best alignment (1 − correlation, reverse complement allowed), two keys are as far apart as
    their closest clusters, and an average-linkage tree in optimal leaf order gives the order, so neighbours on
    the axis are similar motifs. Columns: key, label, pos (0..1), n_seqlets.
    """
    def load():
        from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
        from scipy.spatial.distance import squareform
        from ..cluster import compute_distance_matrix
        lab = motif_labels(an, level)
        keys = list(dict.fromkeys(lab['key']))
        n = len(keys)
        pos = np.full(n, 0.5)
        if n > 1:
            try:
                import torch
                device = an.device if torch.cuda.is_available() else 'cpu'
            except ImportError:            # pragma: no cover
                device = 'cpu'
            D = compute_distance_matrix([an.consensus[int(c)] for c in lab['cluster']], device=device,
                                        metric='correlation')[0].astype(float)
            D = np.clip((D + D.T) / 2, 0, None)
            np.fill_diagonal(D, 0)
            members = {k: np.flatnonzero(lab['key'].to_numpy() == k) for k in keys}
            K = np.zeros((n, n))
            for a in range(n):
                for b in range(a + 1, n):
                    K[a, b] = K[b, a] = D[np.ix_(members[keys[a]], members[keys[b]])].min()
            cond = squareform(K, checks=False)
            order = leaves_list(optimal_leaf_ordering(linkage(cond, 'average'), cond)) if n > 2 else np.arange(n)
            pos[order] = np.linspace(0, 1, n)
        per = lab.drop_duplicates('key').set_index('key')['label']
        n_seq = lab.groupby('key')['n_seqlets'].sum()
        return pd.DataFrame({'key': keys, 'label': per.reindex(keys).to_numpy(), 'pos': pos,
                             'n_seqlets': n_seq.reindex(keys).to_numpy()})
    return an._get(f'view/similarity/{level}', load)


def _top(frame: pd.DataFrame, col: str, k: int, skip=()) -> list:
    """The k most frequent values of frame[col], most frequent first, without those in skip."""
    return [v for v in frame[col].value_counts().index if v not in skip][:k]


def _partition(frame: pd.DataFrame, col: str, label_col: str, keep: list, first=()) -> list:
    """(key, label, count) for the values in `first` and `keep`, then 'other' for the rest; empty values skipped."""
    counts = frame[col].value_counts()
    labels = frame.drop_duplicates(col).set_index(col)[label_col]
    items = [(k, labels[k], int(counts[k])) for k in list(first) + list(keep) if k in counts and counts[k] > 0]
    rest = int(counts.sum()) - sum(c for _, _, c in items)
    return items + ([('other', 'other', rest)] if rest > 0 else [])


def tree_cells(an: Analysis, level: str = 'subfamily', cls: Optional[str] = None, motif: Optional[str] = None,
               partner: Optional[str] = None, top: int = TOP_MOTIFS, top_partners: int = TOP_PARTNERS) -> pd.DataFrame:
    """
    The browser's tree as rectangles on a 0..1 width, one row per cell: band 0 the classes; band 1 the dominant
    motif of the regions, within the chosen class, or within each class side by side when none is chosen (the `top`
    most frequent keys, then 'other'); band 2, once a motif is chosen, the partner within it ('alone', the
    top_partners most frequent partners, 'other'). Columns: band, set_name, key, label, count, x0, x1, chosen.
    """
    reg = region_table(an, level)
    rows = []

    def band(items, b, set_name, x0, x1, chosen_key):
        total = sum(c for _, _, c in items) or 1
        x = x0
        for key, label, count in items:
            w = (x1 - x0) * count / total
            rows.append({'band': b, 'set_name': set_name, 'key': key, 'label': label, 'count': count,
                         'x0': x, 'x1': x + w, 'chosen': key == chosen_key})
            x += w

    sets = [s for s in an.sets if s in set(reg['set_name'])]
    sets += [s for s in reg['set_name'].unique() if s not in sets]
    classes = [(s, s, int((reg['set_name'] == s).sum())) for s in sets]
    band(classes, 0, None, 0.0, 1.0, cls)
    spans = {r['key']: (r['x0'], r['x1']) for r in rows}
    for s in ([cls] if cls else sets):
        sub = reg[reg['set_name'] == s]
        x0, x1 = (0.0, 1.0) if cls else spans[s]
        band(_partition(sub, 'dominant', 'dominant_label', _top(sub, 'dominant', top)), 1, s, x0, x1,
             motif if (cls or len(sets) == 1) or s == cls else None)
    if cls and motif is not None:
        sub = region_pool(an, level, cls, motif)
        band(_partition(sub, 'partner', 'partner_label', _top(sub, 'partner', top_partners, skip=('alone',)),
                        first=('alone',)), 2, cls, 0.0, 1.0, partner)
    return pd.DataFrame(rows, columns=['band', 'set_name', 'key', 'label', 'count', 'x0', 'x1', 'chosen'])


def region_pool(an: Analysis, level: str = 'subfamily', cls: Optional[str] = None, motif: Optional[str] = None,
                partner: Optional[str] = None) -> pd.DataFrame:
    """The regions on the browser's path (rows of region_table), strongest first; 'other' means outside the top keys."""
    reg = region_table(an, level)
    if cls is not None:
        reg = reg[reg['set_name'] == cls]
    if motif is not None:
        reg = reg[~reg['dominant'].isin(_top(reg, 'dominant', TOP_MOTIFS))] if motif == 'other' else reg[reg['dominant'] == motif]
    if partner is not None:
        if partner == 'other':
            reg = reg[(reg['partner'] != 'alone') & ~reg['partner'].isin(_top(reg, 'partner', TOP_PARTNERS, skip=('alone',)))]
        else:
            reg = reg[reg['partner'] == partner]
    return reg.sort_values('best', ascending=False, ignore_index=True)


# -- the explorer (the Co-occurrence page): motifs per class, co-occurrence, the graph the network component draws

def region_keys(an: Analysis, level: str = 'subfamily') -> pd.DataFrame:
    """
    One row per region with a seqlet in one of the report's classes (an.sets): set_name, keys (the motif keys at
    `level` present), best (strongest seqlet).
    """
    def load():
        lab = motif_labels(an, level).set_index('cluster')['key']
        m = seqlet_meta(an)
        m = m[m['set_name'].isin(an.sets)].assign(key=lambda d: d['cluster'].map(lab), strength=lambda d: d['mot_max'].abs().fillna(0.0))
        return (m.groupby('coord').agg(set_name=('set_name', 'first'), keys=('key', lambda v: tuple(dict.fromkeys(v))),
                                       best=('strength', 'max')).reset_index())
    return an._get(f'view/region_keys/{level}', load)


def motif_usage(an: Analysis, level: str = 'subfamily') -> pd.DataFrame:
    """Regions per class carrying each motif key: key, label, set_name, regions, share (of the class's regions with a seqlet)."""
    rk = region_keys(an, level)
    labels = motif_labels(an, level).drop_duplicates('key').set_index('key')['label']
    rows = []
    for s, g in rk.groupby('set_name'):
        counts = pd.Series([k for ks in g['keys'] for k in ks]).value_counts()
        rows += [{'key': k, 'label': labels.get(k, k), 'set_name': s, 'regions': int(n), 'share': n / len(g)} for k, n in counts.items()]
    return pd.DataFrame(rows, columns=['key', 'label', 'set_name', 'regions', 'share'])


REPEAT_SITE = 0.5        # a site is in a repeat when at least this share of its bases is soft-masked in the genome


def _genome(an: Analysis) -> Optional[str]:
    """The run's genome FASTA (from [attribute] or [marginalize]) when the file is there; None in an export."""
    g = an.cfg.get('attribute', {}).get('genome') or an.cfg.get('marginalize', {}).get('genome')
    return g if g and Path(g).exists() else None


def _region_offsets(an: Analysis, coords) -> Dict[str, Tuple[str, int]]:
    """
    coord -> (chrom, genome position of input 0): from the attribute step's candidates (centre - seq_len // 2, as
    attribute.windows cuts the input), else from each region file's metadata (summit and seq_len).
    """
    coords = list(dict.fromkeys(coords))
    out = {}
    L = an.cfg.get('attribute', {}).get('seq_len')
    try:
        c = an.candidates
        if L and {'chrom', 'start', 'end', 'centre'} <= set(c.columns):
            key = c['chrom'].astype(str) + ':' + c['start'].astype(int).astype(str) + '-' + c['end'].astype(int).astype(str)
            cen = pd.Series((c['centre'].astype(int) - int(L) // 2).to_numpy(), index=key).groupby(level=0).first()
            chrom = pd.Series(c['chrom'].astype(str).to_numpy(), index=key).groupby(level=0).first()
            out = {k: (chrom[k], int(cen[k])) for k in coords if k in cen.index}
    except (FileNotFoundError, KeyError, ValueError, OSError):
        pass
    src = an.source
    for k in coords:
        if k in out or not (hasattr(src, 'path_for') and hasattr(src, 'metadata')):
            continue
        try:
            m = src.metadata(src.path_for(k))
        except (KeyError, FileNotFoundError, StopIteration):
            continue
        if {'chrom', 'summit', 'seq_len'} <= set(m):
            out[k] = (str(m['chrom']), int(m['summit']) - int(m['seq_len']) // 2)
    return out


def seqlet_repeat_fraction(an: Analysis) -> Optional[pd.Series]:
    """
    For the seqlets of regions with two seqlets or more (those that can hold a pair), the share of their bases that
    are soft-masked (lower case, repeat) in the run's genome, indexed by seqlet idx (seqlet_meta); None without the
    genome, NaN where a region's place in the genome is not known.
    """
    def load():
        g = _genome(an)
        if g is None:
            return None
        from pyfaidx import Fasta
        m = seqlet_meta(an)
        m = m[m.groupby('coord')['coord'].transform('size') >= 2]
        offs = _region_offsets(an, m['coord'])
        fa = Fasta(g)
        out = {}
        for r in m.itertuples():
            o = offs.get(r.coord)
            if o is None or o[0] not in fa:
                out[r.idx] = np.nan
                continue
            seq = str(fa[o[0]][o[1] + int(r.start):o[1] + int(r.end)])
            out[r.idx] = sum(ch.islower() for ch in seq) / len(seq) if seq else np.nan
        return pd.Series(out, dtype=float)
    return an._get('view/repeat_fraction', load)


GAP_ADJACENT = 10        # bp: two sites this close may be one composite or extended site split into two seqlets


def _absent(N: int, M: np.ndarray, n: int) -> np.ndarray:
    """The chance that n labels drawn without replacement from N, of which M are of one kind, hold none of that kind."""
    out = np.ones(np.shape(M), dtype=float)
    for i in range(int(n)):
        out *= np.clip((N - np.asarray(M, float) - i) / (N - i), 0, None)
    return out


#: [cooccurrence] settings of the run config (see pair_stats); a config sets any of them
COOC_DEFAULTS = {'min_expected': 1.0, 'alpha': 0.05, 'seed': 0, 'max_permutations': 1_000_000}
#: [cooccurrence] settings of pair_differential only, kept apart so the saved permutations do not depend on them
COOC_DIFF_DEFAULTS = {'diff_min_expected': 5.0}
COOC_COUNT_DEFAULTS = {'counts_min_regions': 50}      # cooc_counts: motifs in at least this many regions of one class
COOC_EXCEED = 20          # a pair's permutations stop at this many draws as extreme as observed (Besag & Clifford 1991)
COOC_FIRST = 1_000        # permutations of every tested pair before only the rarer ones go on
COOC_VERSION = 1          # of the cached permutation p-values: raise it when the method changes
COOC_CACHE = 'view_cache'  # under the run directory: the permutation p-values, which take seconds to minutes
_DENSE = 400_000          # regions x pairs below which shuffles are counted in batches, in a dense presence table
_BATCH = 4_000_000        # cells of one batch's presence table
STATUS = ('passes', 'does not pass', 'motifs not selected', 'not tested')


def cooc_settings(an) -> dict:
    """The [cooccurrence] section of the run config over COOC_DEFAULTS, COOC_DIFF_DEFAULTS, COOC_COUNT_DEFAULTS and
    scan.SCAN_DEFAULTS."""
    cfg = getattr(an, 'cfg', None) or {}
    return {**COOC_DEFAULTS, **COOC_DIFF_DEFAULTS, **COOC_COUNT_DEFAULTS, **_scan.SCAN_DEFAULTS,
            **(cfg.get('cooccurrence') or {})}


def _interval_centre(coord: str) -> float:
    """The genome centre of a region named chrom:start-end; NaN for a name without coordinates."""
    m = re.fullmatch(r'[^:]+:(\d+)-(\d+)', str(coord))
    return (int(m.group(1)) + int(m.group(2))) / 2 if m else np.nan


def unique_sites(an: Analysis) -> pd.DataFrame:
    """
    The analysis contrast's seqlets (seqlet_meta), one per genomic site: where the inputs of neighbouring regions
    overlap, a site that several of them saw stays only with the region whose input centre is nearest to it, so one
    region does not count a neighbour's motif; the seqlets of one region are all kept, however much they overlap. Adds
    chrom, g_start, g_end, dist (bp from the centre of its region's input; from the centre of the region's interval
    when the input length cannot be read) and n_windows (how many regions saw the site). Regions the run cannot place
    in the genome keep every seqlet.
    """
    def load():
        m = seqlet_meta(an)
        off = _region_offsets(an, m['coord'].unique())
        placed = m[m['coord'].isin(off)].copy()
        rest = m[~m['coord'].isin(off)]
        if placed.empty:
            return m.assign(n_windows=1)
        base = placed['coord'].map(lambda k: off[k][1])
        placed['chrom'] = placed['coord'].map(lambda k: off[k][0])
        placed['g_start'], placed['g_end'] = base + placed['start'], base + placed['end']
        try:
            half = next(an.source.regions()).onehot.shape[0] / 2          # inputs are centred on their region
        except (StopIteration, AttributeError, OSError, KeyError, ValueError):
            half = None
        placed['dist'] = (((placed['start'] + placed['end']) / 2 - half).abs() if half is not None else
                          ((placed['g_start'] + placed['g_end']) / 2 - placed['coord'].map(_interval_centre)).abs())
        placed = placed.sort_values(['chrom', 'g_start'], kind='stable')
        group = np.zeros(len(placed), dtype=np.int64)
        gid, prev_end, prev_chrom = -1, None, None
        for k, (ch, lo, hi) in enumerate(zip(placed['chrom'], placed['g_start'], placed['g_end'])):
            if ch != prev_chrom or prev_end is None or lo >= prev_end:
                gid, prev_end = gid + 1, hi
            else:
                prev_end = max(prev_end, hi)
            group[k], prev_chrom = gid, ch
        placed['site'] = group
        placed['n_windows'] = placed.groupby('site')['coord'].transform('nunique')
        shared = placed[placed['n_windows'] > 1]
        best = shared.sort_values(['site', 'dist'], kind='stable', na_position='last').groupby('site', sort=False).head(1)
        kept = pd.concat([placed[placed['n_windows'] == 1], best]).drop(columns='site')
        return pd.concat([kept, rest.assign(n_windows=1)]).sort_values('idx', ignore_index=True)
    return an._get('view/unique_sites', load)


def cooc_counts(an: Analysis, level: str = 'subfamily', source: str = 'seqlets', min_regions: Optional[float] = None) -> dict:
    """
    Motif co-occurrence as absolute region counts per class, a Fisher test per class and Woolf's test between two
    classes on the same tables (figures.cooc_counts and the Co-occurrence page). source 'seqlets': the seqlets, each
    genomic site once (unique_sites), with two classes sign-matched: each class counts the seqlets that push its way (B:
    stronger in B, A: stronger in A; a site equal in both counts for neither). source 'scan': the sites a scan finds
    (motif_sites), every one: JASPAR matrices at the
    subfamily level, each cluster's own matrix at the cluster level. keys, labels, families: the motifs in at least min_regions regions of one class (default [cooccurrence]
    counts_min_regions), ordered by the JASPAR hierarchy (class, then family, then subfamily number, then regions carried);
    a family is the JASPAR family at the subfamily level, the subfamily at the cluster level. panels, one per class in
    the report's order: set_name, regions (with any site), sign, with (regions carrying each motif) and n x n arrays:
    both (regions carrying both, diagonal 0), expected (under independence), log2_or (0.5 added to every cell), p and q
    (two-sided Fisher test of the pair's 2x2 table over the class's regions, BH over its pairs), sig (+1 or -1 where
    q < [cooccurrence] alpha: more or fewer than independence). woolf, with two classes: sets ([A, B]) and n x n diff
    (log2 odds ratio in B minus A), p, q (Woolf's test, BH over the pairs compared), compared (every cell of both
    tables expected to hold at least [cooccurrence] diff_min_expected regions). Neither test allows for regions that
    carry many motifs, which carry more pairs by chance.
    """
    if level not in LEVELS:
        raise ValueError(f'level is one of {LEVELS}, not {level!r}')
    if source not in SOURCES:
        raise ValueError(f'source is one of {SOURCES}, not {source!r}')
    stt = cooc_settings(an)
    n_min = float(stt['counts_min_regions'] if min_regions is None else min_regions)

    def load():
        from scipy.stats import fisher_exact, norm
        alpha, e_min = float(stt['alpha']), float(stt['diff_min_expected'])
        pair = differential_sets(an)
        lab = motif_labels(an, level).drop_duplicates('cluster').set_index('cluster')
        if source == 'seqlets':
            sites = unique_sites(an)
            sites = sites[sites['set_name'].isin(an.sets)].assign(key=lambda d: d['cluster'].map(lab['key']))
            want = {pair[1]: 1, pair[0]: -1} if pair else {}
        else:
            sites, want = motif_sites(an, level, 'scan'), {}
        sites = sites.dropna(subset=['key'])
        sets = [s_ for s_ in an.sets if s_ in set(sites['set_name'])]
        per = {}
        for s_ in sets:
            g = sites[sites['set_name'] == s_]
            use = g[g['sign'] == want[s_]] if s_ in want else g
            per[s_] = (int(g['coord'].nunique()), {k: set(v) for k, v in use.groupby('key')['coord']})
        every = set().union(*(per[s_][1] for s_ in sets)) if sets else set()
        most = {k: max(len(per[s_][1].get(k, ())) for s_ in sets) for k in every}
        total = {k: sum(len(per[s_][1].get(k, ())) for s_ in sets) for k in every}
        keys = [k for k in every if most[k] >= n_min]
        if level == 'subfamily':
            fam_of = an.families.drop_duplicates('subfamily').set_index('subfamily')['group'].to_dict()
            sub_of = {k: k for k in keys}
        else:
            fam_of = {f'cl{int(c)}': sf for c, sf in zip(an.families['cluster'], an.families['subfamily'])}
            sub_of = fam_of
        ann = an.annotations.drop_duplicates('subfamily').set_index('subfamily')
        cls_of, grp_of = ann['class'].str.split('; ').str[0].to_dict(), ann['group'].to_dict()

        def rank(k):
            s = sub_of.get(k)
            base, _, num = str(s).rpartition('.')
            return (cls_of.get(s, '~'), str(grp_of.get(s, s)), (base, int(num)) if num.isdigit() else (str(s), 0))
        keys = sorted(keys, key=lambda k: (*rank(k), -total[k], str(k)))
        n = len(keys)
        labels = lab.drop_duplicates('key').set_index('key')['label']
        upper = [(i, j) for i in range(n) for j in range(i + 1, n)]
        panels, cells = [], {}
        for s_ in sets:
            R, regions = per[s_]
            of = [regions.get(k, set()) for k in keys]
            w = np.array([len(x) for x in of], int)
            both = np.zeros((n, n), int)
            for i, j in upper:
                both[i, j] = both[j, i] = len(of[i] & of[j])
            c = np.zeros((4, len(upper)))                        # both, i only, j only, neither
            for k, (i, j) in enumerate(upper):
                c[:, k] = both[i, j], w[i] - both[i, j], w[j] - both[i, j], R - w[i] - w[j] + both[i, j]
            cells[s_] = c
            full = lambda v: np.full((n, n), np.nan) if v is None else v      # noqa: E731
            expected, lor, pv, qv, sig = full(None), full(None), full(None), full(None), np.zeros((n, n), int)
            tested = [k for k, (i, j) in enumerate(upper) if w[i] and w[j]]
            ps = [fisher_exact(c[:, k].reshape(2, 2), alternative='two-sided')[1] for k in tested]
            qs = _bh(np.asarray(ps, float)) if ps else []
            for k, p_, q_ in zip(tested, ps, qs):
                i, j = upper[k]
                e = w[i] * w[j] / max(R, 1)
                l_ = float(_log2_or(c[:, [k]])[0])
                for a, b in ((i, j), (j, i)):
                    expected[a, b], lor[a, b], pv[a, b], qv[a, b] = e, l_, p_, q_
                    if q_ < alpha:
                        sig[a, b] = 1 if both[i, j] > e else -1
            panels.append({'set_name': s_, 'regions': R, 'sign': want.get(s_, 0), 'with': w.tolist(), 'both': both,
                           'expected': expected, 'log2_or': lor, 'p': pv, 'q': qv, 'sig': sig})
        woolf = None
        if pair and set(pair) <= set(cells) and upper:
            A, B = pair
            ca, cb = cells[A], cells[B]

            def smallest(c):                                     # the smallest cell expected from the table's margins
                tot = c.sum(axis=0)
                r1, k1 = c[0] + c[1], c[0] + c[2]
                return np.stack([r1 * k1, r1 * (tot - k1), (tot - r1) * k1, (tot - r1) * (tot - k1)]).min(axis=0) / np.maximum(tot, 1)
            comp = (smallest(ca) >= e_min) & (smallest(cb) >= e_min)
            se = np.hypot(np.sqrt((1 / (ca + 0.5)).sum(axis=0)), np.sqrt((1 / (cb + 0.5)).sum(axis=0))) / np.log(2)
            d = _log2_or(cb) - _log2_or(ca)
            p_all = 2 * norm.sf(np.abs(d / se))
            q_all = np.full(len(upper), np.nan)
            if comp.any():
                q_all[comp] = _bh(p_all[comp])
            diff, pw, qw, compared = (np.full((n, n), np.nan), np.full((n, n), np.nan), np.full((n, n), np.nan),
                                      np.zeros((n, n), bool))
            for k, (i, j) in enumerate(upper):
                for a, b in ((i, j), (j, i)):
                    diff[a, b], compared[a, b] = d[k], comp[k]
                    if comp[k]:
                        pw[a, b], qw[a, b] = p_all[k], q_all[k]
            woolf = {'sets': [A, B], 'diff': diff, 'p': pw, 'q': qw, 'compared': compared}
        return {'keys': keys, 'labels': [k if level == 'subfamily' else labels.get(k, k) for k in keys],
                'families': [fam_of.get(k, k) for k in keys], 'panels': panels, 'woolf': woolf, 'level': level,
                'source': source, 'min_regions': n_min, 'alpha': float(stt['alpha']), 'min_expected': e_min}
    return an._get(f'view/cooc_counts/{level}/{source}/{n_min:g}', load)


#: where the co-occurrence tables read which motifs a region carries (motif_sites)
SOURCES = ('seqlets', 'scan')


def _sequence_reader(an):
    """coord -> the region's input sequence, from the attribution store, for scanning."""
    if not hasattr(an.source, 'sequence'):
        raise ValueError('scanning needs the input sequences, and this attribution store cannot give them')
    return an.source.sequence


def motif_sites(an, level: str = 'subfamily', source: str = 'seqlets') -> pd.DataFrame:
    """
    Where the regions of the report's classes carry each motif key, what the co-occurrence tables count: set_name,
    coord, key, start, end, idx (a row id: for seqlets their index in an.seqlets, which the repeat lookup uses).
    source 'seqlets': the clustered seqlets, at `level`. 'scan': FIMO hits in the central part of every attributed
    region of the classes (diffgrammar.scan; [cooccurrence] scan_threshold, default 1e-4, and scan_window, default
    the whole input) of each key's best JASPAR matrices at the subfamily level (scan.key_matrices),
    and of each cluster's own sequence frequencies at the cluster level, where clusters that share a best match must
    stay apart (scan.cluster_matrices; the frequencies are computed and saved on first use).
    """
    if source not in SOURCES:
        raise ValueError(f'source is one of {SOURCES}, not {source!r}')
    lab = motif_labels(an, level)
    if source == 'seqlets':
        m = seqlet_meta(an)
        return m[m['set_name'].isin(an.sets)].assign(key=lambda d: d['cluster'].map(lab.set_index('cluster')['key']))
    st = cooc_settings(an)

    def load():
        thr = an.thresholds
        thr = thr[(thr['contrast'] == an.contrast.name) & thr['set_name'].isin(an.sets)]
        matrices = _scan.cluster_matrices(an, lab) if level == 'cluster' else _scan.key_matrices(an, lab)
        hits = _scan.region_hits(thr[['coord', 'set_name']], matrices, _sequence_reader(an),
                                 st['scan_window'], float(st['scan_threshold']))
        return hits.assign(idx=np.arange(len(hits)))
    return an._get(f"view/scan/{level}/{st['scan_threshold']}/{st['scan_window']}", load)


def unscannable(an: Analysis, level: str = 'subfamily') -> List[str]:
    """
    The motif keys at `level` without a matrix that can reach the scan threshold (diffgrammar.scan.reachable: fewer than
    7 bp of information at 1e-4, or no JASPAR match), which a scan never finds, by label.
    """
    lab = motif_labels(an, level)
    mats = _scan.cluster_matrices(an, lab) if level == 'cluster' else _scan.key_matrices(an, lab)
    thr = float(cooc_settings(an)['scan_threshold'])
    name = lab.drop_duplicates('key').set_index('key')['label']
    return sorted(name[k] for k in name.index if not _scan.reachable(mats.get(k, {}), thr))


def region_scan(an: Analysis, coord: str) -> pd.DataFrame:
    """
    FIMO hits of every subfamily's best JASPAR matrices (scan.key_matrices) in the central part of one region's input
    sequence, under the co-occurrence scan's settings ([cooccurrence] scan_threshold and scan_window): key (the
    subfamily), family (its family, the key itself for a cluster without one), matrix, start, end (input coordinates,
    as seqlets), strand, score, p. attrs['window'] is the scanned part in input coordinates, attrs['threshold'] the
    p cut.
    """
    st = cooc_settings(an)

    def load():
        seq = _sequence_reader(an)
        matrices = _scan.key_matrices(an, motif_labels(an, 'subfamily'))
        hits = _scan.region_hits(pd.DataFrame({'coord': [coord], 'set_name': ['']}), matrices, seq,
                                 st['scan_window'], float(st['scan_threshold']))
        fam = an.families.dropna(subset=['subfamily']).drop_duplicates('subfamily').set_index('subfamily')['group']
        t = hits.drop(columns=['set_name']).assign(family=hits['key'].map(fam).fillna(hits['key']))
        part = _scan.central(coord, len(seq(coord)), st['scan_window'])
        t.attrs['window'] = (part.start, part.stop)
        t.attrs['threshold'] = float(st['scan_threshold'])
        return t
    return an._get(f"view/region_scan/{coord}/{st['scan_threshold']}/{st['scan_window']}", load)


def _log2_or(cells) -> np.ndarray:
    """log2 odds ratio of 2x2 tables given as rows (both, a only, b only, neither), 0.5 added to every cell (Haldane)."""
    c = np.asarray(cells, float) + 0.5
    return np.log2(c[0] * c[3] / (c[1] * c[2]))


def _perm_tails(blocks: list, R: int, K: int, A: np.ndarray, B: np.ndarray, obs: np.ndarray, up: np.ndarray,
                n_max: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    Monte Carlo tail probabilities of the shared counts of the pairs (A[i], B[i]) under the shuffle of motif labels
    within each block (one stratum: region index and motif index of each of its seqlets). Sequential as in Besag &
    Clifford (1991): a pair stops at COOC_EXCEED draws as extreme as observed, with tail COOC_EXCEED / draws, else
    goes on to n_max draws, with tail (extreme + 1) / (n_max + 1). Extreme: shared >= observed where `up`, <= elsewhere.
    Every pair takes the first COOC_FIRST draws; later rounds, twice as long each time, shuffle only the labels of
    the motifs of the pairs still going, which is the same shuffle seen through those motifs. Returns (tail, draws).
    """
    import scipy.sparse as sp
    m = len(A)
    hits, draws, done = np.zeros(m, int), np.zeros(m, int), np.zeros(m, bool)
    total, size = 0, COOC_FIRST
    while total < n_max and not done.all():
        act = np.flatnonzero(~done)
        use = np.unique(np.r_[A[act], B[act]])
        u_of = np.full(K, -1)
        u_of[use] = np.arange(len(use))
        parts = []
        for reg, lab in blocks:
            sel = u_of[lab] >= 0
            if sel.any():
                parts.append((reg, u_of[lab[sel]], len(reg), int(sel.sum())))
        au, bu, ob, ua = u_of[A[act]], u_of[B[act]], obs[act], up[act]
        Ku = len(use)
        dense = R * len(act) <= _DENSE                 # few pairs left: many shuffles at once in a presence table
        batch = max(1, _BATCH // (R * max(Ku, len(act)))) if dense else 1
        h = hits[act].copy()
        fin, fin_at = np.zeros(len(act), bool), np.zeros(len(act), int)
        n_round = min(size, n_max - total)
        i = 0
        while i < n_round:
            nb = min(batch, n_round - i)
            if dense:
                M = np.zeros((nb, R, Ku), bool)
                for reg, labu, N, n in parts:
                    pos = np.stack([rng.permutation(N)[:n] if 4 * n > N else rng.choice(N, n, replace=False)
                                    for _ in range(nb)])
                    M[np.arange(nb)[:, None], reg[pos], labu[None, :]] = True
                c = np.count_nonzero(M[:, :, au] & M[:, :, bu], axis=1)
            else:
                rs, us = [], []
                for reg, labu, N, n in parts:
                    pos = rng.permutation(N)[:n] if 4 * n > N else rng.choice(N, n, replace=False)
                    rs.append(reg[pos])
                    us.append(labu)
                r, u = np.concatenate(rs), np.concatenate(us)
                P = sp.csr_matrix((np.ones(len(r), np.float32), (r, u)), shape=(R, Ku))
                P.sum_duplicates()
                P.data[:] = 1.0
                c = (P.T @ P).toarray()[au, bu][None, :]
            ext = np.where(ua, c >= ob, c <= ob) & ~fin
            cum = h + np.cumsum(ext, axis=0)
            reach = cum >= COOC_EXCEED
            new = reach.any(axis=0) & ~fin
            fin_at[new] = total + i + np.argmax(reach, axis=0)[new] + 1
            h = np.where(new, COOC_EXCEED, cum[-1])
            fin |= new
            i += nb
        total += n_round
        hits[act] = h
        draws[act] = np.where(fin, fin_at, total)
        done[act[fin]] = True
        size *= 2
    return np.where(done, COOC_EXCEED / np.maximum(draws, 1), (hits + 1) / (total + 1)), draws


def _simes(p: np.ndarray) -> float:
    """Simes' combination of a family's p-values: the smallest m p_(i) / i."""
    p = np.sort(np.asarray(p, float))
    return float(min(1.0, np.min(len(p) * p / np.arange(1, len(p) + 1))))


def _stagewise(a: np.ndarray, b: np.ndarray, p: np.ndarray, alpha: float):
    """
    The two stages of pair_stats on the tested pairs (a[i], b[i]) of one class. Stage 1: per motif, Simes over its
    pairs, BH over the motifs; a motif is selected at q <= alpha. Stage 2: within each of the R selected motifs out
    of K, BH over its pairs, times K / R (the level alpha R / K of Benjamini & Bogomolov 2014). Returns (q_a, q_b: a
    pair's stage-2 value within the partners of a and of b, NaN where that motif is not selected; the motifs: key,
    n_tested, p (Simes), q, selected).
    """
    keys = np.unique(np.r_[a, b])
    fams = [np.flatnonzero((a == k) | (b == k)) for k in keys]
    pf = np.array([_simes(p[i]) for i in fams])
    qf = _bh(pf)
    sel = qf <= alpha
    R, K = int(sel.sum()), len(keys)
    q_a, q_b = np.full(len(p), np.nan), np.full(len(p), np.nan)
    for k, idx, s in zip(keys, fams, sel):
        if s:
            qw = np.minimum(1.0, _bh(p[idx]) * K / R)
            first = a[idx] == k
            q_a[idx[first]], q_b[idx[~first]] = qw[first], qw[~first]
    motifs = pd.DataFrame({'key': keys, 'n_tested': [len(i) for i in fams], 'p': pf, 'q': qf, 'selected': sel})
    return q_a, q_b, motifs


def _cooc_fingerprint(m: pd.DataFrame, level: str, max_stratum: int, settings: dict) -> str:
    """What the cached permutation p-values depend on: every seqlet's class, region and motif, and the settings."""
    import hashlib
    h = hashlib.sha1(pd.util.hash_pandas_object(m[['set_name', 'coord', 'key']].astype(str), index=False).to_numpy().tobytes())
    h.update(json.dumps([COOC_VERSION, COOC_EXCEED, COOC_FIRST, level, max_stratum,
                         {k: settings[k] for k in sorted(COOC_DEFAULTS)}], sort_keys=True).encode())
    return h.hexdigest()


def _cooc_cache(an, level: str, source: str = 'seqlets') -> Optional[Tuple[Path, Path]]:
    out = getattr(an, 'out', None)
    name = f'cooccurrence_{level}' + ('' if source == 'seqlets' else f'_{source}')
    return None if out is None else (Path(out) / COOC_CACHE / f'{name}.parquet', Path(out) / COOC_CACHE / f'{name}.json')


def _read_cooc_cache(an, level: str, fingerprint: str, source: str = 'seqlets') -> Optional[pd.DataFrame]:
    f = _cooc_cache(an, level, source)
    try:
        if f and f[1].exists() and json.loads(f[1].read_text()).get('fingerprint') == fingerprint:
            return pd.read_parquet(f[0])
    except (OSError, ValueError):
        pass
    return None


def _write_cooc_cache(an, level: str, fingerprint: str, t: pd.DataFrame, summary: pd.DataFrame,
                      source: str = 'seqlets') -> None:
    """Saved beside the run, so the next session reads it; a folder that cannot be written is left as it is."""
    f = _cooc_cache(an, level, source)
    if f is None:
        return
    try:
        f[0].parent.mkdir(exist_ok=True)
        tmp = f[0].with_suffix('.tmp')
        t.to_parquet(tmp, index=False)
        tmp.replace(f[0])
        f[1].write_text(json.dumps({'fingerprint': fingerprint, 'version': COOC_VERSION,
                                    'classes': summary.to_dict('records')}, indent=1, default=str))
    except OSError:
        pass


def pair_stats(an: Analysis, level: str = 'subfamily', max_stratum: int = 4, source: str = 'seqlets') -> pd.DataFrame:
    """
    Every pair of motif keys a < b present in a class of the report (an.sets), one row per pair and class: shared
    (regions carrying both), expected (the regions expected to carry both by chance, see below), log2_ratio (log2 of
    shared + 0.5 over expected + 0.5), pct (shared as % of the class's regions with a seqlet), a_regions and b_regions
    (regions of the class carrying each), n_regions, median_gap (bp between the two nearest sites, median over the
    regions with both; NaN without one), repeat_share (in the regions with both, the share where both of the two
    nearest sites lie in soft-masked repeat sequence; NaN without the genome), and the test: tested, p, n_perm,
    by_chance, q_a, q_b, q and status, below. cooc_motifs gives the motifs' first stage, cooc_summary each class's
    counts, pair_differential the comparison of two classes.

    Chance: the motif labels shuffled among the seqlets of regions with the same number of seqlets (1, 2, 3, and
    max_stratum or more). Each motif keeps how often it sits alone, and only which seqlet is which motif moves, so a
    motif that tends to be a region's single site does not make its partners look rare. The expected count is exact
    under that shuffle: a region of n seqlets in a stratum of N seqlets, N_a of them motif a, lacks a with chance
    h(N_a) = prod over i < n of (N - N_a - i) / (N - i), and carries a and b with chance
    1 - h(N_a) - h(N_b) + h(N_a + N_b); summed over regions. Both motifs count when called as seqlets above the
    region's cut; two sites at most GAP_ADJACENT bp apart may be one composite or extended site split into two
    seqlets, and a pair whose sites mostly sit in repeats may be one repeat element rather than a regulatory
    arrangement. The shuffle sees neither.

    The test, per class, with the [cooccurrence] settings (cooc_settings):
      tested    expected >= min_expected (default 1). Below it the pair is not tested (p and q NaN, status 'not
                tested'): too rare to be depleted, and its excess would rest on a region or two. The expected count is
                fixed by the shuffle, whatever the pair's observed count, so leaving such pairs out before the
                correction keeps it valid (independent filtering, Bourgon, Gentleman & Huber 2010) and spares the
                pairs that can be told apart a correction over the many that cannot.
      p         two-sided permutation p-value: twice the tail on the side of the expected count where the observed
                one lies, the tail estimated by shuffling the labels as above (_perm_tails; seed `seed`, one stream
                per class and level). A pair stops after COOC_EXCEED shuffles as extreme as observed; the rarer
                ones go on to n_perm = min(max_permutations, 2 K m / alpha) shuffles (K motifs with a tested pair, m
                the most tested pairs of one motif), so the smallest reachable p, 2 / (n_perm + 1), can pass both
                stages even when one motif has one partner. by_chance: p times the class's tested pairs, the number
                of pairs as extreme that noise alone would give.
      q         stage-wise, matching how the viewer is read (a motif, then its partners). Stage 1: each motif's
                tested pairs combined by Simes, BH over the motifs; a motif with q <= alpha is selected. Stage 2:
                within each selected motif, BH over its pairs at level alpha R / K, R the selected motifs
                (Benjamini & Bogomolov 2014; stageR, Van den Berge et al. 2017, uses Holm here, a stricter error
                rate). q_a and q_b: the pair's stage-2 value among the partners of a and of b, scaled so that q <= alpha
                rejects (NaN where that motif is not selected). A pair belongs to both of its motifs, so it is tested
                in both lists; q = min(q_a, q_b), the pair passes when either list keeps it (status 'passes', 'does
                not pass', or 'motifs not selected' when neither motif passed stage 1). Error rate: the expected
                average, over the selected motifs, of the false share of each motif's kept partners is at most alpha,
                as Benjamini & Bogomolov prove for independent families. Here a pair's two lists overlap and pairs
                of one motif are mildly dependent, so the bound is expected to hold approximately, not proven, and
                the pooled list of pairs has no separate guarantee.

    The permutation p-values are saved in <out_dir>/view_cache (COOC_CACHE) with a fingerprint of the seqlets and
    the settings, and read back while both match. source: where the motifs come from (motif_sites): the seqlets, or
    'scan' for the hits of a scan with matrices, each hit then standing for a seqlet throughout.
    """
    return _cooc(an, level, max_stratum, source)['pairs']


def cooc_motifs(an: Analysis, level: str = 'subfamily', max_stratum: int = 4, source: str = 'seqlets') -> pd.DataFrame:
    """Stage 1 of pair_stats per class and motif: set_name, key, label, n_tested, p (Simes), q (BH), selected."""
    return _cooc(an, level, max_stratum, source)['motifs']


def cooc_summary(an: Analysis, level: str = 'subfamily', max_stratum: int = 4, source: str = 'seqlets') -> pd.DataFrame:
    """
    Per class: n_pairs (pairs of motifs present), n_tested, n_left_out (expected below min_expected), n_pass,
    n_p05 (tested pairs at p < 0.05) and its noise level 0.05 n_tested, n_motifs (with a tested pair), n_selected
    (passing stage 1), n_perm (the most shuffles a pair took) and p_floor (the smallest p they can give).
    """
    return _cooc(an, level, max_stratum, source)['summary']


def _cooc(an: Analysis, level: str, max_stratum: int, source: str = 'seqlets', test: bool = True) -> dict:
    """pair_stats and its two companions; test=False gives the counts alone (p, q NaN, status 'not tested')."""
    def load():
        import itertools
        import zlib
        import scipy.sparse as sp
        st = cooc_settings(an)
        alpha = float(st['alpha'])
        lab = motif_labels(an, level)
        labels = lab.drop_duplicates('key').set_index('key')['label']
        m = motif_sites(an, level, source)
        repeat = seqlet_repeat_fraction(an) if source == 'seqlets' and 'idx' in m else None
        fingerprint = _cooc_fingerprint(m, level, max_stratum, st)
        cached = _read_cooc_cache(an, level, fingerprint, source) if test else None
        frames, motif_frames, summary, perm_rows = [], [], [], []
        for s in [x for x in an.sets if x in set(m['set_name'])]:
            g = m[m['set_name'] == s]
            keys = sorted(g['key'].unique())
            K = len(keys)
            if K < 2:
                continue
            ki = g['key'].map({k: i for i, k in enumerate(keys)}).to_numpy()
            ri = g['coord'].astype('category').cat.codes.to_numpy()
            R = int(ri.max()) + 1
            P = sp.csr_matrix((np.ones(len(ri)), (ri, ki)), shape=(R, K))
            P.sum_duplicates()
            P.data[:] = 1.0                                           # presence of each motif in each region
            obs = (P.T @ P).toarray()
            n_r = np.bincount(ri, minlength=R)
            stratum = np.minimum(n_r, max_stratum)
            e = np.zeros((K, K))
            for sv in np.unique(stratum[stratum >= 2]):
                regs = stratum == sv
                within = regs[ri]
                N = int(within.sum())
                Nk = np.bincount(ki[within], minlength=K).astype(float)
                sizes, count = np.unique(n_r[regs], return_counts=True)
                for n, c in zip(sizes, count):
                    h = _absent(N, Nk, n)
                    e += c * (1 - h[:, None] - h[None, :] + _absent(N, Nk[:, None] + Nk[None, :], n))
            gaps, reps = {}, {}
            starts, ends = g['start'].to_numpy(), g['end'].to_numpy()
            rf = repeat.reindex(g['idx']).to_numpy(float) if repeat is not None else np.full(len(g), np.nan)
            order = np.argsort(ri, kind='stable')
            for idx in np.split(order, np.flatnonzero(np.diff(ri[order])) + 1):
                kk = ki[idx]
                present = sorted(set(kk))
                for a, b in itertools.combinations(present, 2):
                    ia, ib = idx[kk == a], idx[kk == b]
                    gap, x, y = min((max(0, max(starts[x], starts[y]) - min(ends[x], ends[y])), x, y) for x in ia for y in ib)
                    gaps.setdefault((a, b), []).append(gap)
                    if not (np.isnan(rf[x]) or np.isnan(rf[y])):
                        reps.setdefault((a, b), []).append(rf[x] >= REPEAT_SITE and rf[y] >= REPEAT_SITE)
            iu = np.triu_indices(K, 1)
            o, ex = obs[iu], e[iu]
            ka, kb = np.array(keys, dtype=object)[iu[0]], np.array(keys, dtype=object)[iu[1]]
            tested = ex >= float(st['min_expected'])
            ti = np.flatnonzero(tested)
            pval, n_perm = np.full(len(o), np.nan), np.zeros(len(o), int)
            q_a, q_b = np.full(len(o), np.nan), np.full(len(o), np.nan)
            n_max = needed = 0
            mot = pd.DataFrame(columns=['key', 'n_tested', 'p', 'q', 'selected'])
            if test and len(ti):
                per_motif = np.bincount(np.r_[iu[0][ti], iu[1][ti]], minlength=K)
                needed = int(np.ceil(2 * (per_motif > 0).sum() * per_motif.max() / alpha))
                n_max = int(min(int(st['max_permutations']), needed))
                hit = None
                if cached is not None:
                    c = cached[cached['set_name'] == s].set_index(['a', 'b'])
                    want = pd.MultiIndex.from_arrays([ka[ti], kb[ti]])
                    if len(c) == len(ti) and want.isin(c.index).all():
                        hit = c.reindex(want)
                if hit is not None:
                    tail, draws = hit['tail'].to_numpy(float), hit['n_perm'].to_numpy(int)
                else:
                    multi = n_r[ri] >= 2
                    sv = np.minimum(n_r[ri[multi]], max_stratum)
                    blocks = [(ri[multi][sv == v], ki[multi][sv == v]) for v in np.unique(sv)]
                    rng = np.random.default_rng([int(st['seed']), zlib.crc32(f'{level}|{s}'.encode())])
                    tail, draws = _perm_tails(blocks, R, K, iu[0][ti], iu[1][ti], o[ti], o[ti] >= ex[ti], n_max, rng)
                perm_rows.append(pd.DataFrame({'set_name': s, 'a': ka[ti], 'b': kb[ti], 'tail': tail, 'n_perm': draws}))
                pval[ti], n_perm[ti] = np.minimum(1.0, 2 * tail), draws
                q_a[ti], q_b[ti], mot = _stagewise(ka[ti], kb[ti], pval[ti], alpha)
            q = np.fmin(q_a, q_b)
            status = np.select([~tested | (not test), q <= alpha, np.isnan(q)],
                               ['not tested', 'passes', 'motifs not selected'], 'does not pass')
            if len(mot):
                motif_frames.append(mot.assign(set_name=s, label=mot['key'].map(lambda k: labels.get(k, k))))
            summary.append({'set_name': s, 'n_pairs': len(o), 'n_tested': len(ti), 'n_left_out': len(o) - len(ti),
                            'n_pass': int((status == 'passes').sum()), 'n_p05': int((pval[ti] < 0.05).sum()),
                            'p05_by_chance': 0.05 * len(ti), 'n_motifs': len(mot), 'n_selected': int(mot['selected'].sum()),
                            'n_perm': n_max, 'n_perm_needed': needed, 'p_floor': 2 / (n_max + 1) if n_max else np.nan,
                            'min_expected': float(st['min_expected']), 'alpha': alpha})
            frames.append(pd.DataFrame({
                'set_name': s, 'a': ka, 'b': kb, 'a_label': [labels.get(x, x) for x in ka],
                'b_label': [labels.get(x, x) for x in kb], 'shared': o.astype(int), 'expected': ex,
                'log2_ratio': np.log2((o + 0.5) / (ex + 0.5)), 'pct': 100 * o / R,
                'a_regions': np.diag(obs)[iu[0]].astype(int), 'b_regions': np.diag(obs)[iu[1]].astype(int), 'n_regions': R,
                'median_gap': [float(np.median(gaps[(a, b)])) if (a, b) in gaps else np.nan for a, b in zip(*iu)],
                'repeat_share': [float(np.mean(reps[(a, b)])) if (a, b) in reps else np.nan for a, b in zip(*iu)],
                'tested': tested, 'p': pval, 'n_perm': n_perm, 'by_chance': pval * len(ti), 'q_a': q_a, 'q_b': q_b,
                'q': q, 'status': status}))
        cols = ['set_name', 'a', 'b', 'a_label', 'b_label', 'shared', 'expected', 'log2_ratio', 'pct', 'a_regions',
                'b_regions', 'n_regions', 'median_gap', 'repeat_share', 'tested', 'p', 'n_perm', 'by_chance', 'q_a', 'q_b',
                'q', 'status']
        summ = pd.DataFrame(summary, columns=['set_name', 'n_pairs', 'n_tested', 'n_left_out', 'n_pass', 'n_p05',
                                              'p05_by_chance', 'n_motifs', 'n_selected', 'n_perm', 'n_perm_needed',
                                              'p_floor', 'min_expected', 'alpha'])
        if cached is None and perm_rows:
            _write_cooc_cache(an, level, fingerprint, pd.concat(perm_rows, ignore_index=True), summ, source)
        motifs = (pd.concat(motif_frames, ignore_index=True) if motif_frames else
                  pd.DataFrame(columns=['key', 'n_tested', 'p', 'q', 'selected', 'set_name', 'label']))
        return {'pairs': pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols),
                'motifs': motifs[['set_name', 'key', 'label', 'n_tested', 'p', 'q', 'selected']], 'summary': summ}
    return an._get(f'view/cooc/{level}/{max_stratum}' + ('' if source == 'seqlets' else f'/{source}') +
                   ('' if test else '/counts'), load)


def pair_counts(an: Analysis, level: str = 'subfamily') -> pd.DataFrame:
    """
    The pairs of motif keys that share a region, per class (the rows of pair_stats with shared > 0): set_name, a, b
    (a < b), shared, expected (see pair_stats), log2_ratio, a_regions, b_regions, p, q, status, median_gap.
    """
    ps = pair_stats(an, level)
    keep = ['set_name', 'a', 'b', 'shared', 'expected', 'log2_ratio', 'a_regions', 'b_regions', 'p', 'q', 'status',
            'median_gap', 'repeat_share']
    return ps.loc[ps['shared'] > 0, keep].reset_index(drop=True)


def significant_pairs(an: Analysis, level: str = 'subfamily', source: str = 'seqlets') -> pd.DataFrame:
    """
    Every pair that passes (pair_stats status 'passes'), across the classes: set_name, a, b, a_label, b_label,
    shared, expected, obs_exp, log2_ratio, p, q, found_by (the motif, or both, whose partner list keeps it),
    median_gap, repeat_share. By q, then by the size of the effect (|log2 observed / expected|). source: as pair_stats.
    """
    ps = pair_stats(an, level, source=source)
    t = ps[ps['status'] == 'passes'].copy()
    alpha = float(cooc_settings(an)['alpha'])
    t['found_by'] = [' and '.join(x for x, v in ((r.a_label, r.q_a), (r.b_label, r.q_b)) if v <= alpha) for r in t.itertuples()]
    t['obs_exp'] = 2.0 ** t['log2_ratio']
    t['effect'] = t['log2_ratio'].abs()
    t = t.sort_values(['q', 'effect'], ascending=[True, False], kind='stable')
    return t[['set_name', 'a', 'b', 'a_label', 'b_label', 'shared', 'expected', 'obs_exp', 'log2_ratio', 'p', 'q',
              'found_by', 'median_gap', 'repeat_share']].reset_index(drop=True)


def pair_wide(an: Analysis, level: str = 'subfamily', source: str = 'seqlets') -> pd.DataFrame:
    """
    One row per pair present in any class of the report: a, b, a_label, b_label, per class shared|<set>,
    expected|<set>, log2_ratio|<set>, pct|<set>, q|<set>, status|<set>, median_gap|<set> (shared 0 and pct 0 where a
    motif is absent from the class), total_shared, more_in and less_in (the classes where the pair passes, more or
    less often than chance; see pair_stats). source: as pair_stats.
    """
    ps = pair_stats(an, level, source=source)
    if ps.empty:
        return pd.DataFrame()
    sets = [s for s in an.sets if s in set(ps['set_name'])]
    base = ps.drop_duplicates(['a', 'b'])[['a', 'b', 'a_label', 'b_label']].set_index(['a', 'b'])
    for s in sets:
        g = ps[ps['set_name'] == s].set_index(['a', 'b'])
        for c in ('shared', 'expected', 'log2_ratio', 'pct', 'q', 'status', 'median_gap', 'repeat_share'):
            base[f'{c}|{s}'] = g[c].reindex(base.index)
        base[f'shared|{s}'] = base[f'shared|{s}'].fillna(0).astype(int)
        base[f'pct|{s}'] = base[f'pct|{s}'].fillna(0.0)
    base['total_shared'] = sum(base[f'shared|{s}'] for s in sets)
    sig = {s: base[f'status|{s}'] == 'passes' for s in sets}
    base['more_in'] = [tuple(s for s in sets if sig[s].iat[i] and base[f'shared|{s}'].iat[i] > base[f'expected|{s}'].iat[i])
                       for i in range(len(base))]
    base['less_in'] = [tuple(s for s in sets if sig[s].iat[i] and base[f'shared|{s}'].iat[i] < base[f'expected|{s}'].iat[i])
                       for i in range(len(base))]
    return base.reset_index()


def differential_sets(an) -> List[str]:
    """The report's two classes as [A, B] (summaries.class_sets), the order of every comparison. Empty unless two."""
    return S.class_sets(an.sets, getattr(an, 'label_a', '') or '', getattr(an, 'label_b', '') or '')


def class_regions(an) -> Dict[str, int]:
    """
    The regions of each class under the report's denominator ([report] denominator: by default every attributed
    region, those without a seqlet too; or only the regions with a seqlet), for the 2x2 tables of pair_differential
    and pair_contingency. Empty when the run cannot say (then those take the regions with a seqlet).
    """
    try:
        mode = an.cfg['report']['denominator']
        den = S.denominators(seqlet_meta(an) if mode == 'with_seqlet' else None, an.thresholds, mode)
        contrast = an.contrast.name
    except (AttributeError, KeyError, ValueError, FileNotFoundError):
        return {}
    return {s: int(n) for (s, c), n in den.items() if c == contrast}


def _cells(t: pd.DataFrame, regions: Optional[Dict[str, int]] = None) -> np.ndarray:
    """
    The 2x2 table of each pair_stats row as rows (both, a only, b only, neither), over `regions` of its class (see
    class_regions) where given, else over the class's regions with a seqlet.
    """
    n = t['n_regions'] if not regions else np.maximum(t['set_name'].map(regions).fillna(t['n_regions']), t['n_regions'])
    return np.stack([t['shared'], t['a_regions'] - t['shared'], t['b_regions'] - t['shared'],
                     n - t['a_regions'] - t['b_regions'] + t['shared']]).astype(float)


def pair_differential(an: Analysis, level: str = 'subfamily', source: str = 'seqlets') -> pd.DataFrame:
    """
    Whether two motifs co-occur more in one class than in the other (two-class runs): Woolf's test of the two classes'
    odds ratios, each read directly off the class's 2x2 table of regions (both motifs, a only, b only, neither, from
    pair_stats' counts). The regions of a class are those of the report's denominator (class_regions): by default
    every attributed region, so a region where no motif was called counts as neither. Counting only regions with a
    seqlet would keep a region because some motif was found in it, which lowers every pair's odds ratio, the more so
    in the class with more regions without one. One row per pair whose motifs are both present in both classes: a, b,
    a_label, b_label; per class S of A, B (differential_sets) shared|S, a_only|S, b_only|S, neither|S, n_regions|S
    (the class's regions), log2_or|S (0.5 added to every cell), or_se|S (its Woolf standard error, log2),
    median_gap|S, repeat_share|S; then
      tested    in both classes every cell expected under independence (row total x column total / regions) holds at
                least [cooccurrence] diff_min_expected regions (default 5). Those follow from the margins alone, not from
                how often the two motifs meet, so leaving the other pairs out before the correction keeps it valid, and
                the normal approximation of the test holds for the pairs kept.
      diff      log2_or|B - log2_or|A.
      se, z, p  se = sqrt(or_se|A^2 + or_se|B^2), z = diff / se, p two-sided (normal).
      q         BH over the tested pairs, one family; prefers: B or A, the class with the larger odds ratio, at
                q <= alpha, else ''.
    Tested pairs first, by p. A pair shares its motifs with other pairs, so the pairs that pass can rest on a few
    motifs. An odds ratio of regions also follows how many motifs a region holds: regions with more seqlets hold more
    pairs, and a seqlet of one motif is one its partner does not have, so classes that differ in region complexity
    differ in their odds ratios without any pairing. On simulated runs without any pairing, 42 to 56% of the pairs
    compared had p < 0.05 where the two classes differed in region complexity, 4 to 5% where they matched. attrs: sets
    ([A, B]), n_pairs (present in both classes), n_tested, min_expected, alpha, all_regions (whether the tables count
    the report's regions, rather than only those with a seqlet), source. source: where the motifs come from
    (motif_sites), the seqlets or a scan with matrices. Empty unless the report has two classes.
    """
    def load():
        from scipy.stats import norm
        st = cooc_settings(an)
        alpha, e_min = float(st['alpha']), float(st['diff_min_expected'])
        sets = differential_sets(an)
        ps = _cooc(an, level, 4, source, test=False)['pairs']
        if len(sets) != 2 or ps.empty or not set(sets) <= set(ps['set_name']):
            return pd.DataFrame()
        A, B = sets
        regions = class_regions(an)
        parts = []
        for s in sets:
            g = ps[ps['set_name'] == s].set_index(['a', 'b'])
            c = _cells(g, regions)
            n = c.sum(axis=0)
            with_a, with_b = c[0] + c[1], c[0] + c[2]
            smallest = np.stack([with_a * with_b, with_a * (n - with_b), (n - with_a) * with_b,
                                 (n - with_a) * (n - with_b)]).min(axis=0) / n
            parts.append(pd.DataFrame({
                'shared': g['shared'], 'a_only': c[1].astype(int), 'b_only': c[2].astype(int), 'neither': c[3].astype(int),
                'n_regions': n.astype(int), 'log2_or': _log2_or(c), 'or_se': np.sqrt((1 / (c + 0.5)).sum(axis=0)) / np.log(2),
                'smallest': smallest, 'median_gap': g['median_gap'], 'repeat_share': g['repeat_share']},
                index=g.index).add_suffix(f'|{s}'))
        names = ps.drop_duplicates(['a', 'b']).set_index(['a', 'b'])[['a_label', 'b_label']]
        d = names.join(parts[0].join(parts[1], how='inner'), how='inner')
        t = (d[f'smallest|{A}'] >= e_min) & (d[f'smallest|{B}'] >= e_min)
        d = d.drop(columns=[f'smallest|{A}', f'smallest|{B}']).assign(tested=t)
        d['diff'] = d[f'log2_or|{B}'] - d[f'log2_or|{A}']
        d['se'] = np.hypot(d[f'or_se|{A}'], d[f'or_se|{B}'])
        d['z'] = np.where(t, d['diff'] / d['se'], np.nan)
        d['p'] = 2 * norm.sf(np.abs(d['z']))
        d['q'] = np.nan
        d.loc[t, 'q'] = _bh(d.loc[t, 'p'].to_numpy())
        d['prefers'] = np.where(d['q'] <= alpha, np.where(d['diff'] > 0, B, A), '')
        d = d.assign(effect=d['diff'].abs()).sort_values(['tested', 'p', 'effect'], ascending=[False, True, False],
                                                         na_position='last', kind='stable')
        out = d.drop(columns='effect').reset_index()
        out.attrs.update(sets=sets, n_pairs=len(out), n_tested=int(t.sum()), min_expected=e_min, alpha=alpha,
                         all_regions=bool(regions), source=source)
        return out
    return an._get(f'view/cooc_diff/{level}' + ('' if source == 'seqlets' else f'/{source}'), load)


def pair_regression(an, source: str = 'scan') -> pd.DataFrame:
    """
    The pair-regression step's pairs from one source of motifs, when the run has them
    (<out_dir>/pair_regression/<source>/pairs.csv, diffgrammar.pair_regression): every pair of motif families against
    the measured fold change, B over A; 'scan' over every region of the step's table, 'seqlets' over the attributed
    ones. By p. attrs: the step's settings.json (regions, blocks, ...), with its settings (alpha, close, block, ...) at
    the top level too. Empty without that source.
    """
    def load():
        out = getattr(an, 'out', None)
        f = Path(out) / 'pair_regression' / source / 'pairs.csv' if out is not None else None
        if f is None or not f.exists():
            return pd.DataFrame()
        t = pd.read_csv(f)
        s = f.parent / 'settings.json'
        info = json.loads(s.read_text()) if s.exists() else {}
        t.attrs.update({**info.pop('settings', {}), **info})               # the counts win over a setting of one name
        return t
    return an._get(f'view/pair_regression/{source}', load)


def pair_contingency(an: Analysis, level: str, x: str, y: str, source: str = 'seqlets') -> pd.DataFrame:
    """
    Motifs x and y in each class where both are present, as the 2x2 table of its regions read from x (the regions of
    class_regions, as pair_differential): set_name, both, x_only, y_only, neither, n_regions, log2_or (0.5 added to
    every cell; the same read from either motif). source: as pair_differential. Empty for x == y or a pair present
    in no class.
    """
    if x == y:
        return pd.DataFrame()
    ps = _cooc(an, level, 4, source, test=False)['pairs']
    a, b = sorted((x, y))
    rows = ps[(ps['a'] == a) & (ps['b'] == b)]
    c = _cells(rows, class_regions(an))
    swap = x != a                                      # pair_stats reads the pair from a; the table reads it from x
    return pd.DataFrame({'set_name': rows['set_name'].to_numpy(), 'both': c[0].astype(int),
                         'x_only': (c[2] if swap else c[1]).astype(int), 'y_only': (c[1] if swap else c[2]).astype(int),
                         'neither': c[3].astype(int), 'n_regions': c.sum(axis=0).astype(int), 'log2_or': _log2_or(c)})


def pair_regions(an: Analysis, level: str, set_name: str, a: str, b: str) -> pd.DataFrame:
    """The regions of a class carrying both keys, strongest first: coord, best."""
    rk = region_keys(an, level)
    both = rk[(rk['set_name'] == set_name) & rk['keys'].map(lambda ks: a in ks and b in ks)]
    return both.sort_values('best', ascending=False)[['coord', 'best']].reset_index(drop=True)


def site_distances(an: Analysis, level: str, set_name: str, a: str, b: str) -> np.ndarray:
    """Centre of each b site minus centre of each a site, over the regions of the class carrying both (bp)."""
    lab = motif_labels(an, level).set_index('cluster')['key']
    m = seqlet_meta(an).assign(key=lambda d: d['cluster'].map(lab), centre=lambda d: (d['start'] + d['end'] - 1) / 2)
    coords = set(pair_regions(an, level, set_name, a, b)['coord'])
    m = m[m['coord'].isin(coords)]
    out = []
    for _, g in m.groupby('coord'):
        out += [float(y - x) for x in g.loc[g['key'] == a, 'centre'] for y in g.loc[g['key'] == b, 'centre']]
    return np.array(out)


def anchor_site(an: Analysis, coord: str, key: str, level: str = 'subfamily') -> Optional[dict]:
    """The strongest seqlet of motif `key` in a region (a row of seqlet_meta as a dict, with its centre), or None."""
    lab = motif_labels(an, level).set_index('cluster')['key']
    m = seqlet_meta(an)
    m = m[(m['coord'] == coord) & (m['cluster'].map(lab) == key)]
    if m.empty:
        return None
    r = m.loc[m['mot_max'].abs().fillna(0.0).idxmax()].to_dict()
    r['centre'] = (r['start'] + r['end'] - 1) / 2
    return r


def key_tfs(an: Analysis, key: str, level: str = 'subfamily') -> List[str]:
    """The TF names JASPAR gives the clusters of a motif key (best match and runners-up), for naming marginalized motifs."""
    lab = motif_labels(an, level)
    clusters = lab.loc[lab['key'] == key, 'cluster']
    if not has(an, 'families/cluster_families.csv'):
        return []
    fam = an.families.set_index('cluster')
    names = []
    for c in clusters:
        if c in fam.index:
            names += [x.strip() for x in str(fam.loc[c, 'top_tfs']).split(',')] if 'top_tfs' in fam else [str(fam.loc[c, 'tf'])]
    return list(dict.fromkeys(n for n in names if n and n != 'nan'))


def marginalized_pairs_for(an: Analysis, a: str, b: str, level: str = 'subfamily') -> List[tuple]:
    """The (anchor, partner) pairs of the marginalize design whose motif names belong to keys a and b, either way round."""
    if coop_dir(an) is None:
        return []
    s = pd.read_csv(coop_dir(an) / 'summary.csv')
    pairs = s[s['scan'] == 'line'][['anchor', 'partner']].drop_duplicates().itertuples(index=False)
    ta, tb = {x.upper() for x in key_tfs(an, a, level)}, {x.upper() for x in key_tfs(an, b, level)}

    def of(name, tfs):
        n = name.upper()
        return any(n == t or n == t.split('::')[0] or t.startswith(n) for t in tfs)
    return [(x, y) for x, y in pairs if (of(x, ta) and of(y, tb)) or (of(x, tb) and of(y, ta))]


def partners_of(an: Analysis, level: str, key: str) -> pd.DataFrame:
    """
    What co-occurs with motif `key`, per class: partner (a key, or 'alone' for regions carrying nothing else),
    label, set_name, shared (regions with both), expected and log2_ratio against independence (NaN for 'alone'),
    x_regions (regions of the class with `key`). Most shared first.
    """
    pc = pair_counts(an, level)
    labels = motif_labels(an, level).drop_duplicates('key').set_index('key')['label']
    a = pc[pc['a'] == key].rename(columns={'b': 'partner', 'a_regions': 'x_regions'})
    b = pc[pc['b'] == key].rename(columns={'a': 'partner', 'b_regions': 'x_regions'})
    out = pd.concat([a, b])[['set_name', 'partner', 'shared', 'expected', 'log2_ratio', 'x_regions']]
    rk = region_keys(an, level)
    mine = rk[rk['keys'].map(lambda ks: key in ks)]
    alone = mine[mine['keys'].map(lambda ks: set(ks) == {key})].groupby('set_name').size()
    rows = [{'set_name': s, 'partner': 'alone', 'shared': int(n), 'expected': np.nan, 'log2_ratio': np.nan,
             'x_regions': int((mine['set_name'] == s).sum())} for s, n in alone.items()]
    out = pd.concat([out, pd.DataFrame(rows, columns=out.columns)], ignore_index=True)
    out['label'] = out['partner'].map(lambda k: 'alone' if k == 'alone' else labels.get(k, k))
    return out.sort_values(['shared'], ascending=False, ignore_index=True)


def _sites(an: Analysis, level: str) -> pd.DataFrame:
    """Every seqlet with its key at `level`, centre and strength (|mot_max|)."""
    lab = motif_labels(an, level).set_index('cluster')['key']
    m = seqlet_meta(an)
    return m.assign(key=m['cluster'].map(lab), centre=(m['start'] + m['end'] - 1) / 2, strength=m['mot_max'].abs().fillna(0.0))


def pair_region_table(an: Analysis, level: str, set_name: Optional[str], x: str, partner: str,
                      min_dist: Optional[float] = None, max_dist: Optional[float] = None) -> pd.DataFrame:
    """
    The regions carrying motif `x` with `partner`, one row each, strongest x site first: coord, set_name, the
    strongest x site (x_start, x_end, x_centre, x_cluster, x_strength), nearest (signed distance from it to the
    nearest site of any other motif, NaN without one) and, for a partner key, the partner site nearest to the x
    site (p_start, p_end, p_centre, p_cluster, p_strength) with distance = p_centre − x_centre; partner == x takes
    a second x site. partner 'alone': regions where no other motif lies within max_dist of the x site (with
    max_dist None, regions carrying x and nothing else). For a partner, min_dist / max_dist keep |distance| in a
    range. set_name None takes every class.
    """
    def load():
        m = _sites(an, level)
        if set_name is not None:
            m = m[m['set_name'] == set_name]
        rk = region_keys(an, level)
        if partner == 'alone':
            keep = rk['keys'].map((lambda ks: x in ks) if max_dist is not None else (lambda ks: set(ks) == {x}))
        else:
            keep = rk['keys'].map(lambda ks: x in ks and partner in ks)
        m = m[m['coord'].isin(set(rk.loc[keep, 'coord']))]
        rows = []
        for coord, g in m.groupby('coord'):
            xs = g[g['key'] == x]
            if xs.empty:
                continue
            xi = xs['strength'].idxmax()
            xr = xs.loc[xi]
            others = g[g['key'] != x]['centre'] - xr['centre']
            nearest = float(others.iloc[int(np.argmin(others.abs().to_numpy()))]) if len(others) else np.nan
            row = {'coord': coord, 'set_name': xr['set_name'], 'x_start': int(xr['start']), 'x_end': int(xr['end']),
                   'x_centre': float(xr['centre']), 'x_cluster': int(xr['cluster']), 'x_strength': float(xr['strength']),
                   'nearest': nearest}
            if partner == 'alone':
                if max_dist is not None and not np.isnan(nearest) and abs(nearest) <= max_dist:
                    continue
            else:
                ps = g[(g['key'] == partner) & (g.index != xi)]
                if ps.empty:
                    continue
                pr = ps.loc[(ps['centre'] - xr['centre']).abs().idxmin()]
                row.update({'p_start': int(pr['start']), 'p_end': int(pr['end']), 'p_centre': float(pr['centre']),
                            'p_cluster': int(pr['cluster']), 'p_strength': float(pr['strength']),
                            'distance': float(pr['centre'] - xr['centre'])})
            rows.append(row)
        out = pd.DataFrame(rows)
        if out.empty:
            return out
        if partner != 'alone':
            if min_dist is not None:
                out = out[out['distance'].abs() >= min_dist]
            if max_dist is not None:
                out = out[out['distance'].abs() <= max_dist]
        return out.sort_values('x_strength', ascending=False, ignore_index=True)
    return an._get(f'view/pair_regions/{level}/{set_name}/{x}/{partner}/{min_dist}/{max_dist}', load)


def network_graph(an: Analysis, level: str = 'subfamily', min_regions: int = 10, min_shared: int = 3,
                  top_regions: int = 60, start_motifs: int = 6, colors: Optional[dict] = None,
                  labels: Optional[dict] = None) -> dict:
    """
    The explorer's graph for the network component: nodes (classes, motifs, regions), edges (usage: class to
    motif, width by share; co: motif to motif per class, width by shared regions, dashed when fewer than chance;
    has: motif or pair to region, added as they unfold), and `start`, the ids shown at first. Regions are the
    top_regions strongest per motif and class, and per pair. colors: set_name -> colour; labels: set_name -> text.
    """
    colors, labels = colors or {}, labels or {}
    rk = region_keys(an, level)
    use = motif_usage(an, level)
    sets = [s for s in an.sets if s in set(rk['set_name'])] + [s for s in rk['set_name'].unique() if s not in an.sets]
    n_cls = rk['set_name'].value_counts()
    keep = use.groupby('key')['regions'].max()
    keep = set(keep[keep >= min_regions].index)
    use = use[use['key'].isin(keep)]
    tot = use.groupby('key')['regions'].sum()
    share_b = (use[use['set_name'] == sets[-1]].set_index('key')['regions'].reindex(tot.index).fillna(0) / tot) if len(sets) == 2 else pd.Series(0.5, index=tot.index)
    label_of = use.drop_duplicates('key').set_index('key')['label']
    nodes, edges = [], []
    for s in sets:
        nodes.append({'id': f'c:{s}', 'kind': 'class', 'label': f"{labels.get(s, s)}\n{n_cls[s]:,}", 'size': 45,
                      'color': colors.get(s, '#888888'), 'set': s,
                      'title': f'{labels.get(s, s)}: {n_cls[s]:,} regions with a seqlet'})
    smax = max(tot.max(), 1)
    for k in tot.index:
        sb = float(share_b[k])
        col = colors.get(sets[-1], '#888888') if sb > 0.65 else colors.get(sets[0], '#888888') if sb < 0.35 else '#9a9a9a'
        per = '; '.join(f"{labels.get(r.set_name, r.set_name)} {r.regions} ({r.share:.0%})" for r in use[use['key'] == k].itertuples())
        regions = {}
        for s in sets:
            g = rk[(rk['set_name'] == s) & rk['keys'].map(lambda ks: k in ks)].nlargest(top_regions, 'best')
            regions[s] = g['coord'].tolist()
        nodes.append({'id': f'm:{k}', 'kind': 'motif', 'key': k, 'label': label_of[k], 'size': float(10 + 30 * np.sqrt(tot[k] / smax)),
                      'color': col, 'title': f'{label_of[k]} ({k}): {per}', 'regions': regions})
        for r in use[use['key'] == k].itertuples():
            if r.regions >= 5:
                edges.append({'id': f'u:{r.set_name}|{k}', 'from': f'c:{r.set_name}', 'to': f'm:{k}', 'kind': 'usage',
                              'width': float(1 + 10 * r.share), 'color': colors.get(r.set_name, '#888888'),
                              'title': f'{r.regions} of the {labels.get(r.set_name, r.set_name)} regions ({r.share:.0%}) carry {label_of[k]}'})
    pc = pair_counts(an, level)
    pc = pc[(pc['shared'] >= min_shared) & pc['a'].isin(keep) & pc['b'].isin(keep)]
    for r in pc.itertuples():
        regs = pair_regions(an, level, r.set_name, r.a, r.b)['coord'].head(top_regions).tolist()
        edges.append({'id': f'p:{r.set_name}|{r.a}|{r.b}', 'from': f'm:{r.a}', 'to': f'm:{r.b}', 'kind': 'co', 'set': r.set_name,
                      'width': float(1 + r.shared / 8), 'color': colors.get(r.set_name, '#888888'),
                      'dashes': bool(r.shared < r.expected), 'shared': int(r.shared), 'expected': float(r.expected),
                      'log2_ratio': float(r.log2_ratio), 'a': r.a, 'b': r.b, 'regions': regs,
                      'title': f'{labels.get(r.set_name, r.set_name)}: {r.shared} regions carry both {label_of[r.a]} and '
                               f'{label_of[r.b]}, {r.expected:.0f} expected (log2 {r.log2_ratio:+.1f})'})
    rinfo = rk.set_index('coord')
    for row in rinfo.itertuples():
        nodes.append({'id': f'r:{row.Index}', 'kind': 'region', 'label': '', 'size': 6, 'set': row.set_name,
                      'color': colors.get(row.set_name, '#888888'),
                      'title': f'{row.Index} ({labels.get(row.set_name, row.set_name)}): {", ".join(label_of.get(k, k) for k in row.keys)}; '
                               f'strongest seqlet {row.best:.3f}'})
    start = [f'c:{s}' for s in sets]
    for s in sets:
        top = use[use['set_name'] == s].nlargest(start_motifs, 'regions')['key']
        start += [f'm:{k}' for k in top]
    return {'nodes': nodes, 'edges': edges, 'start': list(dict.fromkeys(start)), 'sets': sets,
            'set_labels': {s: labels.get(s, s) for s in sets}}


# -- marginalized pairs (the tables of the marginalize step) ------------------------------------------------

TERMS = {'pair': 'Both motifs', 'additive': 'Additive expectation', 'anchor_alone': 'Anchor alone',
         'partner_alone': 'Partner alone', 'baseline': 'Baseline'}


def coop_dir(an: Analysis) -> Optional[Path]:
    """
    Where the cooperativity tables of the analysis contrast are: marginalize/<contrast name>/ when the run holds
    tables per contrast (several contrasts read one store), else marginalize/; None when there are none.
    """
    for d in (an.out / 'marginalize' / an.contrast.name, an.out / 'marginalize'):
        if (d / 'summary.csv').exists():
            return d
    return None


def coop_table(an: Analysis, scan: str = 'line') -> pd.DataFrame:
    """The cooperativity table of a scan for the analysis contrast (Analysis.cooperativity, per contrast)."""
    return an._get(f'view/coop/{scan}', lambda: pd.read_csv(coop_dir(an) / f'cooperativity_{scan}.csv'))


def coop_conditions(an: Analysis, scan: str = 'line') -> List[str]:
    """The condition columns of a cooperativity table in order: A, B, then B − A."""
    return list(dict.fromkeys(coop_table(an, scan)['condition']))


def coop_space(an: Analysis) -> str:
    """' (logit)' and the like when the tables are in the model's output space, as the step's figures say."""
    from ..marginalize.cooperativity import settings_of
    return '' if settings_of(an.cfg)['real_space'] or an.store.space == 'identity' else f' ({an.store.space})'


def pair_table(an: Analysis) -> pd.DataFrame:
    """
    One row per marginalized pair: its two motif sequences and, per condition, the peak cooperativity of the
    line scan (of the heatmap scan when there is no line scan) and the spacing or offsets where it is.
    """
    s = pd.read_csv(coop_dir(an) / 'summary.csv')
    scan = 'line' if (s['scan'] == 'line').any() else 'heatmap'
    s = s[s['scan'] == scan]
    at = s['at_spacing'].astype('Int64').astype(str) if scan == 'line' else \
        s['at_anchor_offset'].astype('Int64').astype(str) + ', ' + s['at_partner_offset'].astype('Int64').astype(str)
    s = s.assign(at=at)
    out = s[['anchor', 'partner']].drop_duplicates().reset_index(drop=True)
    d = an.design
    out['anchor_seq'], out['partner_seq'] = out['anchor'].map(d.anchors), out['partner'].map(d.partners)
    for c in dict.fromkeys(s['condition']):
        sc = s[s['condition'] == c].set_index(['anchor', 'partner'])
        idx = pd.MultiIndex.from_frame(out[['anchor', 'partner']])
        out[f'peak|{c}'] = sc['peak_cooperativity'].reindex(idx).to_numpy()
        out[f'at|{c}'] = sc['at'].reindex(idx).to_numpy()
    return out


def spacing_terms(an: Analysis, anchor: str, partner: str) -> pd.DataFrame:
    """The line scan of one pair in long form, every condition: spacing, condition, term, value, sem."""
    t = coop_table(an, 'line')
    t = t[(t['anchor'] == anchor) & (t['partner'] == partner)]
    parts = [t[['spacing', 'condition']].assign(term=label, value=t[k].to_numpy(), sem=t[f'{k}_sem'].to_numpy())
             for k, label in TERMS.items()]
    return pd.concat(parts, ignore_index=True)


#: the quantities of a cooperativity table, by column, as the step's figures name them: the cooperativity itself
#: and the absolute signals it is built from
QUANTITIES = {'cooperativity': 'Cooperativity', 'pair': 'Both motifs', 'additive': 'Additive expectation',
              'anchor_alone': 'Anchor alone', 'partner_alone': 'Partner alone', 'baseline': 'Baseline'}


def signed_quantity(value: str, condition: str, conditions: List[str]) -> bool:
    """Whether a quantity is read around zero: the cooperativity always, any quantity of the difference B - A."""
    return value == 'cooperativity' or condition in conditions[2:]


def offset_grids(an: Analysis, sigma: Optional[float] = None, value: str = 'cooperativity',
                 vmax_pct: float = 98.0):
    """
    The heatmap scan as the step's heatmaps draw it (cooperativity.figures): each pair's mean cooperativity over
    (anchor offset, partner offset), smoothed by a Gaussian of sigma offset steps ([marginalize] heatmap_sigma,
    default 1; 0 for none), and the colour limits of those figures: one symmetric limit shared by the two
    conditions at the vmax_pct percentile of |cooperativity| over every pair, and its own for the difference.
    value: which quantity of the table to draw (QUANTITIES), the cooperativity by default.
    Returns (long table: anchor, partner, condition, anchor_offset, partner_offset, value (smoothed),
    raw (the unsmoothed mean), sem; {condition: (low, high)}), the limits symmetric about zero for a quantity read
    around zero (signed_quantity) and the percentiles of the values otherwise.
    """
    sigma = float(an.cfg.get('marginalize', {}).get('heatmap_sigma', 1.0) if sigma is None else sigma)

    def load():
        from scipy.ndimage import gaussian_filter
        t = coop_table(an, 'heatmap')
        offs = np.unique(np.r_[t['anchor_offset'], t['partner_offset']])
        x, y = np.meshgrid(offs, offs, indexing='ij')
        frames = []
        for (a, p, c), g in t.groupby(['anchor', 'partner', 'condition'], sort=False):
            grid = lambda v: g.pivot(index='anchor_offset', columns='partner_offset', values=v) \
                .reindex(index=offs, columns=offs).to_numpy()     # noqa: E731
            raw = grid(value)
            frames.append(pd.DataFrame({
                'anchor': a, 'partner': p, 'condition': c, 'anchor_offset': x.ravel(), 'partner_offset': y.ravel(),
                'value': (gaussian_filter(raw, sigma) if sigma else raw).ravel(), 'raw': raw.ravel(),
                'sem': grid(f'{value}_sem').ravel()}))
        out = pd.concat(frames, ignore_index=True).dropna(subset=['value'])
        conds = coop_conditions(an, 'heatmap')

        def lim(cs):
            v = out.loc[out['condition'].isin(cs), 'value']
            if signed_quantity(value, cs[0], conds):
                return (lambda m: (-m, m))(float(np.nanpercentile(v.abs(), vmax_pct)) or 1.0)
            lo, hi = (float(x) for x in np.nanpercentile(v, [100 - vmax_pct, vmax_pct]))
            return (lo, hi) if hi > lo else (lo, lo + 1.0)
        diff = dict.fromkeys(conds[2:], lim(conds[2:])) if conds[2:] else {}     # none in a single-track run
        return out, {**dict.fromkeys(conds[:2], lim(conds[:2])), **diff}
    return an._get(('view/offsets', sigma, value, vmax_pct), load)



# -- from a gene back to its regions --------------------------------------------------------------
COORD = re.compile(r'[^:]+:\d+-\d+')
SAME, OPPOSITE, NOT_DIFF = 'changes with the gene', 'changes against the gene', 'not differential'
#: the selection's filters on the prediction (selection.from_candidates): a region stopped there is differential in the
#: measurement, only not reproduced by the model, so it counts when the question is the measured change
MODEL_FILTERS = ('Opposite direction', 'Insufficient magnitude')


def gene_run(an: Analysis) -> bool:
    """True when each region is one gene's window (an expression model such as Decima): the candidates name a gene."""
    from .. import selection as SEL

    def load():
        try:
            files = SEL.candidate_files(an.cfg)
            return bool(files) and 'gene' in pd.read_csv(files[0], nrows=0).columns
        except Exception:
            return False
    return an._get('view/gene_run', load)


def all_region_genes(an: Analysis) -> pd.DataFrame:
    """
    coord, gene for every candidate region of the run (the region table), not only those with seqlets: going from a gene
    back to its regions needs the ones the selection left out too. Regions named without coordinates are skipped.
    """
    from .. import expression as X

    def load():
        t = an.region_table
        coords = (t['coord'] if t is not None else an.seqlets.meta['coord']).astype(str)
        return X.assign_genes(an.cfg, [c for c in pd.unique(coords) if COORD.fullmatch(c)])
    return an._get('view/all_region_genes', load)


def gene_expression(an: Analysis, gene: str) -> Optional[pd.Series]:
    """The gene's row of the expression table (log2fc of B over A, padj), matched without case; None if absent."""
    de = an.expression_table
    if de is None:
        return None
    hit = de[de['gene'].astype(str).str.upper() == str(gene).upper()]
    return hit.iloc[0] if len(hit) else None


def gene_ocrs(an: Analysis, gene: str) -> pd.DataFrame:
    """
    Every candidate region linked to `gene` under the run's rule ([expression] assign), those the selection left out
    included. Per region: stage and set_name, measured and predicted B - A, change (measured when known, else
    predicted), whether it changes with the gene's expression (same sign as its log2FC), against it, or is not
    differential; attributed, whether it reached seqlet calling. With measured values a region is differential when it
    passed the selection's measured filters, whether or not the model then reproduced it (MODEL_FILTERS); without them,
    when it was included. kb: its centre minus the gene's nearest TSS (genomic, when [expression] genes gives TSS
    positions); motifs and n, the motifs and seqlets of the attributed ones.
    """
    from .. import expression as X

    def load():
        links = all_region_genes(an)
        coords = links.loc[links['gene'].astype(str).str.upper() == str(gene).upper(), 'coord'].unique()
        t = an.region_table
        if t is None:
            t = pd.DataFrame({'coord': coords, 'stage': 'Included', 'set_name': ''})
        if 'contrast' in t:
            t = t[t['contrast'] == an.contrast.name]
        t = t[t['coord'].isin(coords)].drop_duplicates('coord').copy()
        for c in ('meas_diff', 'pred_diff'):
            t[c] = t[c] if c in t else np.nan
        t['change'] = t['meas_diff'].where(t['meas_diff'].notna(), t['pred_diff'])
        lfc = gene_expression(an, gene)
        sign = np.sign(lfc['log2fc']) if lfc is not None and pd.notna(lfc['log2fc']) else 0
        t['attributed'] = t['stage'] == 'Included'
        diff = t['attributed'] | (t['stage'].isin(MODEL_FILTERS) & t['meas_diff'].notna())
        t['concordance'] = np.where(~diff, NOT_DIFF, np.where(np.sign(t['change']) == sign, SAME, OPPOSITE))
        mid = t['coord'].map(lambda c: (lambda a, b: (a + b) / 2)(*map(int, c.split(':')[1].split('-'))))
        tss = X.gene_tss(an.cfg)
        t['kb'] = np.nan
        if tss is not None:
            g = tss[tss['gene'].astype(str).str.upper() == str(gene).upper()]
            chrom = t['coord'].str.split(':').str[0]
            for i in t.index:
                pos = g.loc[g['chrom'].astype(str).str.removeprefix('chr') == chrom[i].removeprefix('chr'), 'tss']
                if len(pos):
                    d = mid[i] - pos.to_numpy(float)
                    t.loc[i, 'kb'] = d[np.argmin(np.abs(d))] / 1000
        rt = region_table(an, 'subfamily')
        rt = rt.drop_duplicates('coord').set_index('coord') if 'coord' in rt else rt
        t['motifs'] = rt['motifs'].reindex(t['coord']).to_numpy() if len(rt) else None
        t['n'] = rt['n'].reindex(t['coord']).fillna(0).astype(int).to_numpy() if len(rt) else 0
        keep = ['coord', 'set_name', 'stage', 'attributed', 'meas_diff', 'pred_diff', 'change', 'concordance', 'kb',
                'motifs', 'n']
        return t[keep].sort_values(['kb', 'coord'], na_position='last').reset_index(drop=True)
    return an._get(('view/gene_ocrs', str(gene).upper()), load)


def gene_motifs(ocrs: pd.DataFrame) -> pd.DataFrame:
    """motif, and per concordance class the number of the gene's regions carrying it: which motifs recur where."""
    rows = [(m.strip(), c) for ms, c in zip(ocrs['motifs'], ocrs['concordance']) if isinstance(ms, str)
            for m in ms.split(',') if m.strip()]
    if not rows:
        return pd.DataFrame(columns=['motif', SAME, OPPOSITE, NOT_DIFF])
    t = pd.DataFrame(rows, columns=['motif', 'concordance']).value_counts().unstack(fill_value=0)
    for c in (SAME, OPPOSITE, NOT_DIFF):
        t[c] = t[c] if c in t else 0
    return t[[SAME, OPPOSITE, NOT_DIFF]].sort_values([SAME, OPPOSITE], ascending=False).reset_index()


def gene_elements(an: Analysis, coord: str) -> Tuple[pd.DataFrame, dict]:
    """
    For a gene run (each region one gene's window): every seqlet as an element of that gene, its contribution to the
    gene's predicted B - A (the contrast contributions summed over its span; all contributions together add up to the
    predicted change, up to the integration error), a and b (the same sum under each condition), repressive (a + b
    below zero), effect (the contribution by size, seqlets.by_size: above zero where the element acts more in B, below
    where more in A, so one that represses in both, more in A, reads negative although it raises B over A) and kb, its
    centre relative to the TSS in the gene's direction, from the file's `tss_position` or [run] tss_position (Decima:
    163840), else from the window start. Also: gene, the contributions' total, the share the seqlets carry, and whether
    positions are relative to the TSS.
    """
    def load():
        ex = region(an, coord)
        contrib = np.asarray(ex.record['contributions'], np.float64)
        mid = np.asarray(ex.record['polarity'], np.float64)
        meta = {}
        try:
            meta = an.source.metadata(an.source.path_for(coord))
        except Exception:
            pass
        tss = meta.get('tss_position', an.cfg.get('run', {}).get('tss_position'))
        names = motif_names(pd.DataFrame(ex.seqlets)) if ex.seqlets else []
        rows = []
        for q, n in zip(ex.seqlets, names):
            d, m = float(contrib[q['start']:q['end']].sum()), float(mid[q['start']:q['end']].sum())
            rows.append({'motif': n, 'start': int(q['start']), 'end': int(q['end']), 'contribution': d,
                         'a': m - d / 2, 'b': m + d / 2, 'repressive': m < 0, 'effect': float(SQ.by_size(d, m)),
                         'kb': ((q['start'] + q['end']) / 2 - (tss if tss is not None else 0)) / 1000, 'cluster': q.get('cluster')})
        el = pd.DataFrame(rows, columns=['motif', 'start', 'end', 'contribution', 'a', 'b', 'repressive', 'effect', 'kb', 'cluster'])
        total = float(contrib.sum())
        info = {'gene': meta.get('gene', coord), 'total': total, 'relative_to_tss': tss is not None,
                'share': float(el['contribution'].sum() / total) if total else float('nan'), 'n': len(el)}
        return el.sort_values('kb').reset_index(drop=True), info
    return an._get(('view/gene_elements', coord), load)
