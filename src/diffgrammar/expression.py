"""
Differential expression next to the motifs, read from a [expression] section of the config.

    [expression]
    deseq2 = "data/DESeq2.tsv"          # delimited text with a gene column, log2FoldChange, padj and baseMean
    direction = "b_over_a"              # or "a_over_b", when the table's fold change runs the other way

    assign = "table"                    # how regions get their genes: "table" or "closest"
    assignments = "data/abc.csv"        # one row per link, by interval (chrom, start, end) or by region (coord)
    assignment_columns = { chrom = "chr", gene = "TargetGene" }      # only the names that differ from the defaults
    assignment_filter = { class = "promoter" }                       # rows to keep: column = value or [values]

    assign = "closest"                  # or: the gene whose TSS is nearest to the region's centre
    genes = "data/genes.gtf.gz"         # a GTF, or a table with chrom, tss, gene (gene_columns renames them)
    max_distance = 100000               # optional, in bp

    assign = "contacts"                 # or: genes in contact with the region, from Hi-C (or HiChIP, Micro-C) loops
    contacts = "data/loops.bedpe"       # one contact per row: chrom1, start1, end1, chrom2, start2, end2
    genes = "data/genes.gtf.gz"         # as for "closest": where each gene's TSS is
    anchor_padding = 0                  # optional, bp added to each side of every anchor
    contact_min = { counts = 5 }        # optional, rows to keep: column >= value (contact_max: column <= value)
    fallback = "closest"                # optional: regions with no gene by contact get the nearest one

A region gets a gene by contact when one anchor of a contact overlaps it and the gene's TSS lies in the other anchor, so
a contact list replaces the nearest-gene guess with the chromatin's own links. Every seqlet of a region shares the
region's genes; with anchors of a few kb, a seqlet and its region overlap the same anchors anyway. The list may have a
header (BEDPE-style or HiCCUPS names: chr1, x1, x2, chr2, y1, y2; contact_columns renames others) or none, when the first
six columns are read in BEDPE order and the rest are named col7, col8 (BEDPE's score). Chromosomes match with or without
'chr', so a loop list or an Ensembl GTF naming them 1, 2, X meets regions named chr1; the genome build must match. A
binned matrix (.hic, .cool) is not a list: call loops from it first (HiCCUPS, cooltools dots, Mustache) or dump its
significant pixels as pairs.

Two readouts follow. Each motif's candidate TFs (`tf_members`): the TFs of its JASPAR matrices and the best matches of its
largest cluster, with their fold change. And the genes of the regions carrying a motif (`motif_targets`): their fold change,
each gene counted once per motif and set. The regions of all contrasts count. Two tests, each BH over the table and needing at least
5 genes: against zero (two-sided Wilcoxon), whether those genes moved at all; and against the rest of the set (two-sided
Mann-Whitney), whether they moved differently from the set's other genes. A set's genes often move together (the row 'All regions'),
so the first mostly follows the set and the second is the one about the motif. A gene of both a motif's regions and other regions
counts with the motif. An assigned gene is a linkage, not evidence that the motif regulates it.

Gene names are compared without case, so a human JASPAR name finds its mouse symbol, and no other orthology is attempted.
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

ALL_REGIONS = 'All regions'
GENE_COLUMNS = ('gene_name', 'gene', 'symbol', 'gene_symbol', 'gene_id', 'TargetGene', 'target_gene')


def settings(cfg: dict) -> Optional[dict]:
    """The [expression] section, or None when the run has none."""
    s = cfg.get('expression')
    return s if s else None


def read_table(path, **kw) -> pd.DataFrame:
    """A table in any delimited text (tab, comma or spaces), parquet, or xlsx when openpyxl is installed."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith('.parquet'):
        return pd.read_parquet(path)
    if name.endswith(('.xlsx', '.xls')):
        try:
            return pd.read_excel(path, **kw)
        except ImportError as e:
            raise SystemExit(f'{path} is an Excel file and this environment has no openpyxl: save it as CSV, or install openpyxl') from e
    head = pd.read_csv(path, nrows=0, sep=None, engine='python', compression='infer') if name.endswith('.gz') else None
    if head is None:
        with open(path) as fh:
            first = fh.readline()
        sep = '\t' if '\t' in first else (',' if ',' in first else r'\s+')
    else:
        sep = '\t' if len(head.columns) > 1 and '\t' not in head.columns[0] and name.endswith(('.tsv.gz', '.txt.gz')) else ','
    return pd.read_csv(path, sep=sep, **kw)


def _column(table: pd.DataFrame, given: Optional[str], candidates: Sequence[str], what: str) -> str:
    if given:
        if given not in table:
            raise SystemExit(f'[expression] no column {given!r} for {what}; the table has {list(table.columns)[:12]}')
        return given
    found = next((c for c in candidates if c in table), None)
    if found is None:
        raise SystemExit(f'[expression] no column for {what} among {list(table.columns)[:12]}; name it in the config')
    return found


def de_table(cfg: dict) -> Optional[pd.DataFrame]:
    """gene, log2fc (of B over A), padj, base_mean: one row per gene, the first where a table repeats it. None without a table."""
    s = settings(cfg)
    if s is None:
        return None
    if s.get('assign') == 'stored':
        return pd.read_parquet(Path(cfg['run']['out_dir']) / 'expression.parquet')
    if not s.get('deseq2'):
        return None
    t = read_table(s['deseq2'])
    names = s.get('columns', {})
    first = t.columns[0]                   # a DESeq2 table written by R may keep its gene names as an unnamed first column
    gene = names.get('gene') or next((c for c in GENE_COLUMNS if c in t), first)
    lfc = _column(t, names.get('log2fc'), ('log2FoldChange', 'log2fc', 'logFC'), 'the log2 fold change')
    padj = _column(t, names.get('padj'), ('padj', 'FDR', 'qvalue', 'q'), 'the adjusted p-value')
    base = names.get('base') or next((c for c in ('baseMean', 'base_mean', 'AveExpr') if c in t), None)
    sign = {'b_over_a': 1.0, 'a_over_b': -1.0}.get(s.get('direction', 'b_over_a'))
    if sign is None:
        raise SystemExit("[expression] direction must be 'b_over_a' or 'a_over_b'")
    out = pd.DataFrame({'gene': t[gene].astype(str), 'log2fc': sign * pd.to_numeric(t[lfc], errors='coerce'),
                        'padj': pd.to_numeric(t[padj], errors='coerce'),
                        'base_mean': pd.to_numeric(t[base], errors='coerce') if base else np.nan})
    return out.dropna(subset=['log2fc']).drop_duplicates('gene').reset_index(drop=True)


def _parse_coord(coord: str):
    chrom, span = coord.split(':')
    a, b = span.split('-')
    return chrom, int(a), int(b)


def _filtered(t: pd.DataFrame, rules: dict) -> pd.DataFrame:
    for col, want in (rules or {}).items():
        if col not in t:
            raise SystemExit(f'[expression] assignment_filter: no column {col!r}; the table has {list(t.columns)[:12]}')
        t = t[t[col].astype(str).isin([str(v) for v in (want if isinstance(want, (list, tuple)) else [want])])]
    return t


def _by_table(s: dict, coords: Sequence[str]) -> pd.DataFrame:
    t = _filtered(read_table(s['assignments']), s.get('assignment_filter'))
    names = s.get('assignment_columns', {})
    gene = _column(t, names.get('gene'), GENE_COLUMNS, 'the gene of an assignment')
    if names.get('coord') or ('coord' in t and not names.get('chrom')):
        c = names.get('coord', 'coord')
        return t.loc[t[c].isin(set(coords)), [c, gene]].set_axis(['coord', 'gene'], axis=1)
    chrom = _column(t, names.get('chrom'), ('chrom', 'chr', 'seqnames'), 'the chromosome of an assignment')
    start = _column(t, names.get('start'), ('start',), 'the start of an assignment')
    end = _column(t, names.get('end'), ('end',), 'the end of an assignment')
    rows = []
    wanted = pd.DataFrame([(c, *_parse_coord(c)) for c in dict.fromkeys(coords)], columns=['coord', 'chrom', 'start', 'end'])
    for ch, reg in wanted.groupby('chrom'):
        g = t[t[chrom] == ch].sort_values(start)
        if g.empty:
            continue
        lo, hi, genes = g[start].to_numpy(float), g[end].to_numpy(float), g[gene].astype(str).to_numpy()
        longest = float((hi - lo).max())
        for coord, a, b in zip(reg['coord'], reg['start'], reg['end']):
            i, j = np.searchsorted(lo, a - longest), np.searchsorted(lo, b)      # starts before the region's end
            hit = i + np.flatnonzero(hi[i:j] > a)
            rows.extend((coord, x) for x in dict.fromkeys(genes[hit]))
    return pd.DataFrame(rows, columns=['coord', 'gene'])


def _tss_table(s: dict) -> pd.DataFrame:
    path = str(s['genes'])
    if re.search(r'\.gtf(\.gz)?$', path) or re.search(r'\.gff3?(\.gz)?$', path):
        g = pd.read_csv(path, sep='\t', comment='#', header=None, usecols=[0, 2, 3, 4, 6, 8], names=['chrom', 'kind', 'a', 'b', 'strand', 'attr'])
        for kind in ('gene', 'transcript'):
            if (g['kind'] == kind).any():
                g = g[g['kind'] == kind]
                break
        name = g['attr'].str.extract(r'gene_name[ =]"?([^";]+)')[0].fillna(g['attr'].str.extract(r'gene_id[ =]"?([^";]+)')[0])
        return pd.DataFrame({'chrom': g['chrom'], 'tss': np.where(g['strand'] == '-', g['b'], g['a']), 'gene': name}).dropna()
    t = read_table(path)
    names = s.get('gene_columns', {})
    out = pd.DataFrame({'chrom': t[_column(t, names.get('chrom'), ('chrom', 'chr'), 'the chromosome of a gene')],
                        'tss': t[_column(t, names.get('tss'), ('tss', 'TSS', 'TargetGeneTSS'), 'the TSS of a gene')],
                        'gene': t[_column(t, names.get('gene'), GENE_COLUMNS, 'the name of a gene')]})
    return out.dropna().drop_duplicates()


def _by_closest(s: dict, coords: Sequence[str]) -> pd.DataFrame:
    tss = _tss_table(s)
    limit = s.get('max_distance')
    rows = []
    wanted = pd.DataFrame([(c, *_parse_coord(c)) for c in dict.fromkeys(coords)], columns=['coord', 'chrom', 'start', 'end'])
    for ch, reg in wanted.groupby('chrom'):
        g = tss[tss['chrom'] == ch].sort_values('tss')
        if g.empty:
            continue
        pos, names = g['tss'].to_numpy(float), g['gene'].astype(str).to_numpy()
        mid = (reg['start'].to_numpy() + reg['end'].to_numpy()) / 2
        right = np.clip(np.searchsorted(pos, mid), 0, len(pos) - 1)
        left = np.clip(right - 1, 0, len(pos) - 1)
        nearest = np.where(np.abs(pos[left] - mid) <= np.abs(pos[right] - mid), left, right)
        for coord, k, m in zip(reg['coord'], nearest, mid):
            if limit is None or abs(pos[k] - m) <= limit:
                rows.append((coord, names[k]))
    return pd.DataFrame(rows, columns=['coord', 'gene'])


CONTACT_COLUMNS = {'chrom1': ('chrom1', 'chr1', '#chr1', 'chrom_1', 'chrA'), 'start1': ('start1', 'x1', 'start_1', 'startA'),
                   'end1': ('end1', 'x2', 'end_1', 'endA'), 'chrom2': ('chrom2', 'chr2', 'chrom_2', 'chrB'),
                   'start2': ('start2', 'y1', 'start_2', 'startB'), 'end2': ('end2', 'y2', 'end_2', 'endB')}


def read_contacts(s: dict) -> pd.DataFrame:
    """chrom1, start1, end1, chrom2, start2, end2 of every contact kept by contact_min and contact_max."""
    path = Path(s['contacts'])
    with (gzip.open if path.name.endswith('.gz') else open)(path, 'rt') as fh:
        first = next((line for line in fh if line.strip()), '')
    fields = re.split(r'[\t,]|\s+', first.strip())
    if len(fields) >= 6 and fields[1].lstrip('-').isdigit():            # no header: BEDPE order
        t = read_table(path, header=None)
        t.columns = list(CONTACT_COLUMNS) + [f'col{k + 1}' for k in range(6, t.shape[1])]
    else:
        t = read_table(path)
        names = s.get('contact_columns', {})
        t = t.rename(columns={_column(t, names.get(k), alts, f'{k} of a contact'): k for k, alts in CONTACT_COLUMNS.items()})
    for key, keep in (('contact_min', lambda v, x: v >= x), ('contact_max', lambda v, x: v <= x)):
        for col, x in (s.get(key) or {}).items():
            if col not in t:
                raise SystemExit(f'[expression] {key}: no column {col!r}; the contacts have {list(t.columns)[:12]}')
            t = t[keep(pd.to_numeric(t[col], errors='coerce'), float(x))]
    t = t.dropna(subset=list(CONTACT_COLUMNS))
    for k in ('start1', 'end1', 'start2', 'end2'):
        t[k] = t[k].astype(np.int64)
    return t[list(CONTACT_COLUMNS)].astype({'chrom1': str, 'chrom2': str}).reset_index(drop=True)


def _by_contacts(s: dict, coords: Sequence[str]) -> pd.DataFrame:
    c = read_contacts(s)
    pad = int(s.get('anchor_padding') or 0)
    key = np.vectorize(lambda ch: str(ch).removeprefix('chr'), otypes=[object])   # 'chr1' and '1' name one chromosome
    # every contact both ways: the anchor that may overlap a region, and the anchor whose genes the region then gets
    near = pd.DataFrame({'chrom': key(np.r_[c['chrom1'], c['chrom2']]), 'start': np.r_[c['start1'], c['start2']] - pad,
                         'end': np.r_[c['end1'], c['end2']] + pad, 'far_chrom': key(np.r_[c['chrom2'], c['chrom1']]),
                         'far_start': np.r_[c['start2'], c['start1']] - pad, 'far_end': np.r_[c['end2'], c['end1']] + pad})
    tss = {key(ch).item(): (g['tss'].to_numpy(float)[o], g['gene'].astype(str).to_numpy()[o])
           for ch, g in _tss_table(s).groupby('chrom') for o in [np.argsort(g['tss'].to_numpy(float))]}
    rows = []
    wanted = pd.DataFrame([(x, *_parse_coord(x)) for x in dict.fromkeys(coords)], columns=['coord', 'chrom', 'start', 'end'])
    for ch, reg in wanted.groupby('chrom'):
        g = near[near['chrom'] == key(ch).item()].sort_values('start')
        if g.empty:
            continue
        lo, hi = g['start'].to_numpy(float), g['end'].to_numpy(float)
        far = g[['far_chrom', 'far_start', 'far_end']].to_numpy(object)
        longest = float((hi - lo).max())
        for coord, a, b in zip(reg['coord'], reg['start'], reg['end']):
            i, j = np.searchsorted(lo, a - longest), np.searchsorted(lo, b)      # anchors starting before the region ends
            for k in i + np.flatnonzero(hi[i:j] > a):
                fc, fs, fe = far[k]
                if fc in tss:
                    pos, names = tss[fc]
                    rows.extend((coord, x) for x in names[np.searchsorted(pos, fs):np.searchsorted(pos, fe, side='right')])
    out = pd.DataFrame(rows, columns=['coord', 'gene']).drop_duplicates(ignore_index=True)
    if s.get('fallback') == 'closest':
        rest = [x for x in dict.fromkeys(coords) if x not in set(out['coord'])]
        out = pd.concat([out, _by_closest(s, rest)], ignore_index=True)
    elif s.get('fallback') not in (None, 'none'):
        raise SystemExit(f'[expression] fallback must be "closest" or "none", got {s.get("fallback")!r}')
    return out


def gene_tss(cfg: dict) -> Optional[pd.DataFrame]:
    """chrom, tss, gene from [expression] genes (a GTF or a table), or None when the run names no gene positions."""
    s = settings(cfg)
    if not s or not s.get('genes'):
        return None
    return _tss_table(s)


def assign_genes(cfg: dict, coords: Sequence[str]) -> pd.DataFrame:
    """coord, gene: the genes of these regions under the config's rule; a region has none, one or several."""
    s = settings(cfg)
    if s is None:
        return pd.DataFrame(columns=['coord', 'gene'])
    how = s.get('assign', 'closest')
    if how == 'stored':
        return pd.read_parquet(Path(cfg['run']['out_dir']) / 'region_genes.parquet')
    if how == 'table':
        if not s.get('assignments'):
            raise SystemExit('[expression] assign = "table" needs `assignments`, a table of region-to-gene links')
        return _by_table(s, coords)
    if how == 'closest':
        if not s.get('genes'):
            raise SystemExit('[expression] assign = "closest" needs `genes`, a GTF or a table of TSS positions')
        return _by_closest(s, coords)
    if how == 'contacts':
        if not s.get('contacts'):
            raise SystemExit('[expression] assign = "contacts" needs `contacts`, a list of contacts (BEDPE or loops)')
        if not s.get('genes'):
            raise SystemExit('[expression] assign = "contacts" needs `genes`, a GTF or a table of TSS positions')
        return _by_contacts(s, coords)
    raise SystemExit(f'[expression] assign must be "closest", "table" or "contacts", got {how!r}')


def describe(cfg: dict) -> str:
    """The assignment rule in words, for captions."""
    s = settings(cfg) or {}
    how = s.get('assign', 'closest')
    if how == 'table':
        rules = '; '.join(f'{k} = {v}' for k, v in (s.get('assignment_filter') or {}).items())
        return f"genes linked in {Path(str(s.get('assignments'))).name}" + (f' ({rules})' if rules else '')
    if how == 'closest':
        lim = s.get('max_distance')
        return 'the gene with the nearest TSS' + (f' within {int(lim):,} bp' if lim else '')
    if how == 'contacts':
        pad = int(s.get('anchor_padding') or 0)
        text = (f"genes whose TSS lies in the other anchor of a contact in {Path(str(s.get('contacts'))).name}"
                + (f' (anchors padded by {pad:,} bp)' if pad else ''))
        return text + ('; for regions without one, the gene with the nearest TSS' if s.get('fallback') == 'closest' else '')
    return s.get('described', 'the assignments stored with this run')


def _key_upper(de: pd.DataFrame) -> Dict[str, str]:
    return {g.upper(): g for g in reversed(de['gene'].tolist())}


def _names(motif_matrices: Sequence[str], hits: Sequence[str]) -> List[str]:
    """A dimer's partner counts when it also has its own matrix in the family; all partners of the best matches count."""
    mono = {n.upper() for n in motif_matrices if '::' not in n}
    out = [part for n in motif_matrices for part in n.split('::') if '::' not in n or part.upper() in mono]
    return out + [part for h in hits for part in h.split('::')]


def tf_members(de: pd.DataFrame, annotations: pd.DataFrame, families: pd.DataFrame, hits: Dict[int, list], level: str,
               motifs: Sequence[str], n_hits: int = 3) -> Dict[str, pd.DataFrame]:
    """motif -> its candidate TFs found in the table with an adjusted p-value: gene, log2fc, padj, base_mean."""
    upper = _key_upper(de)
    rows = de.set_index('gene')
    biggest = families.sort_values('n_seqlets', ascending=False).drop_duplicates(level).set_index(level)['cluster']
    out = {}
    for m in motifs:
        best = hits.get(int(biggest[m]), [])[:n_hits] if m in biggest.index else []
        names = _names(annotations.loc[annotations[level] == m, 'name'].astype(str).tolist(), [h['tf'] for h in best])
        genes = [g for g in dict.fromkeys(upper.get(n.upper()) for n in names) if g is not None]
        got = rows.loc[genes].reset_index() if genes else rows.iloc[:0].reset_index()
        out[m] = got[got['padj'].notna()].reset_index(drop=True)
    return out


def target_values(de: pd.DataFrame, links: pd.DataFrame, coords) -> np.ndarray:
    """The fold changes of the genes of these regions, each gene once."""
    genes = links.loc[links['coord'].isin(set(coords)), 'gene'].unique()
    return de.loc[de['gene'].isin(genes), 'log2fc'].to_numpy(float)


def wilcoxon_p(values: np.ndarray, min_n: int = 5) -> float:
    if len(values) < min_n or not np.any(values):
        return np.nan
    from scipy.stats import wilcoxon
    return float(wilcoxon(values).pvalue)


def rest_test(values: np.ndarray, rest: np.ndarray, min_n: int = 5) -> float:
    """Two-sided Mann-Whitney of a motif's genes against the set's other genes; NaN below min_n in either group."""
    if len(values) < min_n or len(rest) < min_n:
        return np.nan
    from scipy.stats import mannwhitneyu
    return float(mannwhitneyu(values, rest, alternative='two-sided').pvalue)


def motif_targets(an, level: str, motifs: Sequence[str], sets: Sequence[str]) -> tuple:
    """
    (table, values): per motif and set, and for 'All regions' of each set, the fold changes of the genes of the regions
    carrying it. table: motif, set_name, regions, genes, median, p and q against zero, rest_genes, rest_median, p_rest and
    q_rest against the set's other genes. values maps (motif, set) -> array.
    """
    from .attribute import _bh
    from . import summaries as S
    de, links = an.expression_table, an.region_genes
    lab = S.label_seqlets(an.seqlets.meta, an.families, min_cluster_size=an.cfg['report']['min_cluster_size'])
    rows, values = [], {}
    for s in sets:
        in_set = lab[lab['set_name'] == s]
        for m in [ALL_REGIONS, *motifs]:
            coords = in_set['coord'].unique() if m == ALL_REGIONS else in_set.loc[in_set[level] == m, 'coord'].unique()
            v = target_values(de, links, coords)
            values[(m, s)] = v
            row = {'motif': m, 'set_name': s, 'regions': len(coords), 'genes': len(v), 'median': float(np.median(v)) if len(v) else np.nan,
                   'p': wilcoxon_p(v), 'rest_genes': 0, 'rest_median': np.nan, 'p_rest': np.nan}
            if m != ALL_REGIONS:
                mine = set(links.loc[links['coord'].isin(set(coords)), 'gene'])
                others = set(links.loc[links['coord'].isin(set(in_set['coord'])), 'gene']) - mine
                rest = de.loc[de['gene'].isin(others), 'log2fc'].to_numpy(float)
                row.update(rest_genes=len(rest), rest_median=float(np.median(rest)) if len(rest) else np.nan, p_rest=rest_test(v, rest))
            rows.append(row)
    t = pd.DataFrame(rows)
    tested = t['motif'] != ALL_REGIONS
    t['q'], t['q_rest'] = np.nan, np.nan
    t.loc[tested, 'q'] = _bh(t.loc[tested, 'p'].to_numpy())
    t.loc[tested, 'q_rest'] = _bh(t.loc[tested, 'p_rest'].to_numpy())
    return t[['motif', 'set_name', 'regions', 'genes', 'median', 'p', 'q', 'rest_genes', 'rest_median', 'p_rest', 'q_rest']], values


def region_lfc(an) -> pd.DataFrame:
    """coord, gene_lfc (the mean fold change of its genes in the table), genes: what a region can be coloured by."""
    de, links = an.expression_table, an.region_genes
    if de is None or links is None or links.empty:
        return pd.DataFrame(columns=['coord', 'gene_lfc', 'genes'])
    m = links.merge(de[['gene', 'log2fc']], on='gene')
    return m.groupby('coord').agg(gene_lfc=('log2fc', 'mean'), genes=('gene', lambda g: ', '.join(dict.fromkeys(g)))).reset_index()
