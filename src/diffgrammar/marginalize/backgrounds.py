"""
Background sequences for marginalization, (n, 4, L) one-hot.

Three kinds, each recorded in sequence_metadata.csv with its origin:

    dinuc_shuffled   given regions (e.g. peaks of the sets under study), dinucleotide-shuffled once
    genome_shuffled  random genome windows that overlap no interval of the exclusion BED files and
                     contain no N, dinucleotide-shuffled once
    random           independent uniform bases

Shuffling keeps dinucleotide composition and destroys motifs, so an insertion's effect is
measured against a background that carries the region's composition but none of its grammar.
The exclusion intervals are merged in Python, so no bedtools is needed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..sequence import one_hot


def dinuc_shuffle(seq: str, rng: np.random.Generator) -> np.ndarray:
    """Dinucleotide-preserving shuffle (tangermeme); N becomes a random base first. (4, L)."""
    import torch
    from tangermeme.ersatz import dinucleotide_shuffle
    clean = ''.join(rng.choice(list('ACGT')) if c not in 'ACGT' else c for c in seq.upper())
    x = torch.from_numpy(one_hot(clean).T.copy()).float().unsqueeze(0)
    out = dinucleotide_shuffle(x, n=1, random_state=int(rng.integers(0, 2 ** 31)))
    return out[0, 0].numpy()


def read_intervals(beds: Iterable[str | Path]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Merged intervals per chromosome from BED files: chrom -> (starts, ends), sorted, disjoint."""
    frames = [pd.read_csv(b, sep='\t', header=None, usecols=[0, 1, 2], names=['chrom', 'start', 'end'],
                          comment='#') for b in beds]
    if not frames:
        return {}
    iv = pd.concat(frames).sort_values(['chrom', 'start'])
    out = {}
    for chrom, g in iv.groupby('chrom'):
        s, e = g['start'].to_numpy(), g['end'].to_numpy()
        ms, me = [s[0]], [e[0]]
        for a, b in zip(s[1:], e[1:]):
            if a <= me[-1]:
                me[-1] = max(me[-1], b)
            else:
                ms.append(a); me.append(b)
        out[chrom] = (np.array(ms), np.array(me))
    return out


def _overlaps(excl, chrom, lo, hi) -> bool:
    if chrom not in excl:
        return False
    s, e = excl[chrom]
    i = np.searchsorted(s, hi, side='left') - 1
    return i >= 0 and e[i] > lo


def make_backgrounds(genome: str, seq_len: int, regions: Optional[pd.DataFrame] = None,
                     n_genome: int = 100, n_random: int = 0, chroms: Optional[Sequence[str]] = None,
                     exclude_beds: Sequence[str] = (), seed: int = 42, max_attempts: int = 20000):
    """
    regions: chrom, center (and optionally 'source') for the dinuc_shuffled rows.
    Returns (sequences (n, 4, L) float32, metadata DataFrame).
    """
    from pyfaidx import Fasta
    fa = Fasta(genome)
    half = seq_len // 2
    seqs: List[np.ndarray] = []
    meta: List[dict] = []
    rng = np.random.default_rng(seed)
    if regions is not None:
        for _, r in regions.iterrows():
            c = int(r['center'])
            s = str(fa[r['chrom']][c - half:c + half])
            if len(s) != seq_len:
                continue
            seqs.append(dinuc_shuffle(s, rng))
            meta.append({'chrom': r['chrom'], 'center': c, 'source': r.get('source', 'regions'),
                         'type': 'dinuc_shuffled'})
    for i in range(n_random):
        seqs.append(np.eye(4, dtype=np.float32)[rng.integers(0, 4, seq_len)].T)
        meta.append({'chrom': 'random', 'center': i, 'source': 'random', 'type': 'random'})

    rng_g = np.random.default_rng(seed + 99)
    excl = read_intervals(exclude_beds)
    chroms = list(chroms) if chroms else [c for c in fa.keys() if c.removeprefix('chr').isdigit()]
    sizes = np.array([len(fa[c]) for c in chroms], np.float64)
    n_done = attempts = 0
    while n_done < n_genome and attempts < max_attempts:
        attempts += 1
        chrom = chroms[rng_g.choice(len(chroms), p=sizes / sizes.sum())]
        c = int(rng_g.integers(half, len(fa[chrom]) - half))
        if _overlaps(excl, chrom, c - half, c + half):
            continue
        s = str(fa[chrom][c - half:c + half])
        if len(s) != seq_len or 'N' in s.upper():
            continue
        seqs.append(dinuc_shuffle(s, rng_g))
        meta.append({'chrom': chrom, 'center': c, 'source': 'genome_random', 'type': 'genome_shuffled'})
        n_done += 1
    return np.stack(seqs).astype(np.float32), pd.DataFrame(meta)
