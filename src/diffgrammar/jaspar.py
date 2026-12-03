"""
JASPAR matching and family resolution for motif clusters.

JASPAR families can be broad ("Factors with multiple dispersed zinc fingers" groups motifs with
unrelated binding preferences), so counting clusters per family can inflate a family without one
shared specificity. Each family's PWMs are therefore split into subfamilies by complete-linkage
clustering of their pairwise distances, with the same metric and cutoff as the seqlet clustering
(the correlation p-value of diffgrammar.align, p < 0.05). Subfamilies are numbered by size (.1 largest); a
family that does not split keeps its name. A motif cluster takes the family and subfamily of its
best-matching matrix, matched by matrix ID because TF names are not unique. Clusters are matched on
their hypothetical consensus, which like a centred PWM scores every base: a contribution consensus
(one base per position) drifts to near-duplicate matrices filed under other families, such as the
AP-1 site of BNC2 MA1928.2 or the ETS site of IKZF2 MA2326.1.

Annotations (family, class) come from the JASPAR REST API by matrix ID and are cached as JSON,
so a rerun only fetches what is missing. The PWM distance matrix is cached as an npz next to it.
Without a `meme` in the config, the JASPAR 2024 CORE vertebrates non-redundant matrices are used,
downloaded once into ~/.cache/diffgrammar/jaspar ($DIFFGRAMMAR_CACHE/jaspar when that is set) and shared by every
run.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .align import compare

API = 'https://jaspar.elixir.no/api/v1/matrix/{}/?format=json'
MEME_NAME = 'JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt'
MEME_URL = 'https://jaspar.elixir.no/download/data/2024/CORE/' + MEME_NAME


def default_meme() -> Path:
    """The default JASPAR file, in the user's diffgrammar cache: $DIFFGRAMMAR_CACHE, else ~/.cache/diffgrammar."""
    import os
    root = Path(os.environ.get('DIFFGRAMMAR_CACHE') or Path.home() / '.cache' / 'diffgrammar').expanduser()
    return root / 'jaspar' / MEME_NAME


def ensure_meme(path, log=print) -> Path:
    """The MEME file at path, downloading the default JASPAR release there when that is what is missing."""
    path = Path(path)
    if not path.exists():
        if path.name != MEME_NAME:
            raise FileNotFoundError(path)
        import requests
        log(f'downloading {MEME_URL}')
        r = requests.get(MEME_URL, timeout=60)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text)
    return path


def load_meme(path: str):
    """(ids, names, pwms) from a MEME file; pwms are (L, 4) float32 probabilities."""
    ids, names, pwms, cur_name, cur_id, rows = [], [], [], None, None, []
    skip = ('MEME', 'ALPHABET', 'strands', 'Background', 'URL', 'w =', 'nsites', '//')
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith('MOTIF'):
                if cur_name is not None and rows:
                    ids.append(cur_id); names.append(cur_name); pwms.append(np.array(rows, np.float32))
                parts = line.split()
                cur_name = parts[2] if len(parts) >= 3 else parts[1]
                cur_id = parts[1]
                rows = []
            elif line.startswith('letter-probability matrix'):
                continue
            elif cur_name is not None and line and not line.startswith(skip):
                try:
                    vals = [float(x) for x in line.split()]
                except ValueError:
                    continue
                if len(vals) == 4:
                    rows.append(vals)
    if cur_name is not None and rows:
        ids.append(cur_id); names.append(cur_name); pwms.append(np.array(rows, np.float32))
    return ids, names, pwms


def match(consensus: Sequence[np.ndarray], cluster_ids: Sequence[int], ids: Sequence[str],
          names: Sequence[str], pwms: Sequence[np.ndarray], device: str = 'cuda', top_n: int = 5,
          min_overlap: int = 4, batchsize: int = 512) -> Dict[int, List[dict]]:
    """cluster id -> [{'tf', 'id', 'pval'}, ...] best first, by the seqlet-clustering metric."""
    dist, _, _ = compare(
        list(consensus), list(pwms), metric='correlation_pvalue', min_overlap=min_overlap,
        device=device, batchsize=batchsize, return_alignment=True)
    out = {}
    for i, cid in enumerate(cluster_ids):
        top = np.argsort(dist[i])[:top_n]
        out[int(cid)] = [{'tf': names[j], 'id': ids[j], 'pval': float(dist[i, j])} for j in top]
    return out


def fetch_annotations(ids: Sequence[str], names: Sequence[str], cache: str | Path,
                      sleep: float = 0.05, log=print) -> pd.DataFrame:
    """matrix_id, name, family, class for every matrix; fetches only IDs missing from the cache."""
    import requests
    cache = Path(cache)
    store = json.loads(cache.read_text()) if cache.exists() else {}
    missing = [i for i in ids if i not in store]
    if missing:
        log(f'fetching {len(missing)} JASPAR annotations ({len(store)} cached)')
    for k, mid in enumerate(missing):
        d = requests.get(API.format(mid), timeout=20).json()
        store[mid] = {'name': d.get('name'), 'family': d.get('family', []), 'class': d.get('class', [])}
        time.sleep(sleep)
        if (k + 1) % 100 == 0:
            cache.write_text(json.dumps(store, indent=1))
    if missing:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(store, indent=1))
    return pd.DataFrame([{'matrix_id': mid, 'name': n,
                          'family': '; '.join(store[mid]['family']) or 'Unknown',
                          'class': '; '.join(store[mid]['class']) or 'Unknown'}
                         for mid, n in zip(ids, names)])


def pwm_distance(pwms: Sequence[np.ndarray], ids: Sequence[str], cache: Optional[str | Path] = None,
                 device: str = 'cuda', min_overlap: int = 4) -> np.ndarray:
    """(n, n) symmetric-diagonal-zero correlation p-value distance between the PWMs, cached."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        if list(z['ids']) == list(ids):
            return z['distance']
    d, _, _ = compare(
        list(pwms), list(pwms), metric='correlation_pvalue', min_overlap=min_overlap,
        device=device, batchsize=1024, return_alignment=True)
    d = np.asarray(d, np.float64)
    np.fill_diagonal(d, 0.0)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, distance=d, ids=np.array(ids))
    return d


def subfamilies(ann: pd.DataFrame, distance: np.ndarray, group_level: str = 'family',
                linkage: str = 'complete', p_cutoff: float = 0.05) -> pd.DataFrame:
    """Adds 'group' (first listed family or class) and 'subfamily' to the annotation table."""
    from scipy.cluster.hierarchy import fcluster, linkage as hlinkage
    from scipy.spatial.distance import squareform
    ann = ann.copy()
    ann['group'] = ann[group_level].str.split('; ').str[0]
    sub_of = {}
    for g, ix in ann.groupby('group').groups.items():
        ix = np.asarray(ix)
        if len(ix) == 1:
            sub_of[ix[0]] = g
            continue
        lab = fcluster(hlinkage(squareform(distance[np.ix_(ix, ix)], checks=False), method=linkage),
                       t=p_cutoff, criterion='distance')
        if len(set(lab)) == 1:
            sub_of.update({i: g for i in ix})
            continue
        order = pd.Series(lab).value_counts().index.tolist()
        for i, l in zip(ix, lab):
            sub_of[i] = f'{g}.{order.index(l) + 1}'
    ann['subfamily'] = ann.index.map(sub_of)
    return ann


def cluster_families(hits: Dict[int, List[dict]], ann: pd.DataFrame) -> pd.DataFrame:
    """Per cluster: best matrix, TF, match p-value, family group and subfamily."""
    by_id = ann.set_index('matrix_id')
    rows = [{'cluster': c, 'matrix_id': h[0]['id'], 'tf': h[0]['tf'], 'match_p': h[0]['pval'],
             'top_tfs': ', '.join(dict.fromkeys(x['tf'] for x in h))} for c, h in hits.items()]
    df = pd.DataFrame(rows)
    df['group'] = df['matrix_id'].map(by_id['group'])
    df['subfamily'] = df['matrix_id'].map(by_id['subfamily'])
    return df


def information_content(pwm: np.ndarray, background: float = 0.25) -> np.ndarray:
    """(L, 4) probabilities as letter heights in bits: each probability times the information of its position."""
    p = np.asarray(pwm, np.float64)
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
    bits = (p * np.log2(np.maximum(p, 1e-12) / background)).sum(1, keepdims=True)
    return p * np.clip(bits, 0, None)
