"""
A toy model with a known grammar, and data to run the pipeline on it: the tutorial in tutorials/toy and a check
that every step returns what was planted. CPU, seconds.

The model reads four motifs, each the consensus of a JASPAR 2024 matrix, on both strands. A site's activation is
about 1 for an exact match, 0.2 with one mismatch and nearly 0 otherwise. Two output tracks, one per condition:

    A  =  GATA_W x GATA  +  EBOX_W x EBOX
    B  =  SINGLE_W x (FOXA + HNF4)  +  EBOX_W x EBOX  +  COOP_W x sum over FOXA, HNF4 site pairs of K(distance)

K(d) = 1 - d / COOP_RANGE for start-to-start distances d below COOP_RANGE, else 0. So the planted truth:
GATA acts in A only; FOXA and HNF4 act in B only; the E-box acts equally in both, so it drops out of the B - A
contrast; and FOXA with HNF4 cooperate in B, more the closer they are, while in A no pair cooperates.

`make_data` writes a genome of 300 bp windows, each a random sequence with motifs planted in its centre, and the
region table with a measured value per condition (the model's output with noise).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: name -> (consensus, JASPAR matrix it comes from)
MOTIFS = {'GATA': ('CTTATCT', 'MA0036.4 GATA2'), 'FOXA': ('GTAAACAT', 'MA0148.5 FOXA1'),
          'HNF4': ('CAAAGTCCA', 'MA0114.5 HNF4A'), 'EBOX': ('GTCACGTGAC', 'MA0526.5 USF2')}
GATA_W, SINGLE_W, EBOX_W, COOP_W, COOP_RANGE = 3.0, 2.0, 1.0, 3.0, 40
TRACKS = ['A', 'B']
SEQ_LEN, WINDOW, CORE = 200, 300, 150
#: region kinds and how often each is drawn
KINDS = {'gata': 0.3, 'foxa_hnf4': 0.3, 'foxa_or_hnf4': 0.15, 'ebox': 0.15, 'none': 0.1}


def _model():
    import torch

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            from .sequence import one_hot
            self.names = list(MOTIFS)
            self.filters = torch.nn.ParameterList(
                [torch.nn.Parameter(torch.tensor(one_hot(s).T.copy()), requires_grad=False) for s, _ in MOTIFS.values()])
            k = 1 - np.abs(np.arange(-COOP_RANGE + 1, COOP_RANGE)) / COOP_RANGE
            self.register_buffer('kernel', torch.tensor(k, dtype=torch.float32).view(1, 1, -1))

        def activation(self, x, w):
            """(N, L) per start position, both strands, an exact match about 1."""
            import torch.nn.functional as F
            n = w.shape[1]
            out = 0
            for f in (w, w.flip(0, 1)):                          # the motif and its reverse complement
                s = F.conv1d(x, f.unsqueeze(0))[:, 0]
                out = out + F.softplus(3 * (s - (n - 1))) / 3
            return F.pad(out, (0, n - 1))

        def forward(self, x):
            import torch
            import torch.nn.functional as F
            act = {n: self.activation(x, w) for n, w in zip(self.names, self.filters)}
            near = F.conv1d(act['HNF4'].unsqueeze(1), self.kernel, padding=COOP_RANGE - 1)[:, 0]
            coop = (act['FOXA'] * near).sum(-1)
            a = GATA_W * act['GATA'].sum(-1) + EBOX_W * act['EBOX'].sum(-1)
            b = SINGLE_W * (act['FOXA'].sum(-1) + act['HNF4'].sum(-1)) + EBOX_W * act['EBOX'].sum(-1) + COOP_W * coop
            return torch.stack([a, b], 1)

    return Toy().eval()


def make_predictor(device: str = 'cpu', batch_size: int = 512):
    """The toy model as a predictor, the form every step takes a model in."""
    from .marginalize import TorchEnsemble
    return TorchEnsemble([_model()], member_names=['toy'], all_tracks=TRACKS, batch_size=batch_size, device=device)


def _plant(seq: list, rng, kind: str) -> None:
    from .sequence import decode, one_hot
    rc = lambda s: decode(one_hot(s)[::-1, ::-1])
    lo = (WINDOW - CORE) // 2
    sites = {'gata': ['GATA'] * int(rng.integers(1, 3)), 'foxa_hnf4': ['FOXA', 'HNF4'],
             'foxa_or_hnf4': [str(rng.choice(['FOXA', 'HNF4']))], 'ebox': ['EBOX'], 'none': []}[kind]
    if kind != 'ebox' and rng.random() < 0.3:
        sites = sites + ['EBOX']                                  # the shared motif, here and there
    if kind == 'foxa_hnf4':                                       # the pair at a random gap, either order
        a, b = (MOTIFS[m][0] for m in rng.permutation(['FOXA', 'HNF4']))
        gap = int(rng.integers(0, 60))
        start = lo + int(rng.integers(0, CORE - len(a) - gap - len(b)))
        for s, pos in ((a, start), (b, start + len(a) + gap)):
            seq[pos:pos + len(s)] = list(s if rng.random() < 0.5 else rc(s))
        sites = sites[2:]
    for m in sites:
        s = MOTIFS[m][0]
        pos = lo + int(rng.integers(0, CORE - len(s)))
        seq[pos:pos + len(s)] = list(s if rng.random() < 0.5 else rc(s))


def make_data(out_dir, n_regions: int = 1600, n_chroms: int = 4, noise: float = 0.3, seed: int = 0) -> pd.DataFrame:
    """
    Writes genome.fa and regions.csv (chrom, start, end, kind, and the measured A and B) into out_dir and returns
    the region table. Each region is the central SEQ_LEN bp of its own window.
    """
    import torch
    from .sequence import one_hot
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    per = n_regions // n_chroms
    rows, fasta, genomes = [], [], {}
    for c in range(1, n_chroms + 1):
        chrom = f'chr{c}'
        parts = []
        for k in range(per):
            seq = list(rng.choice(list('ACGT'), WINDOW))
            kind = str(rng.choice(list(KINDS), p=list(KINDS.values())))
            _plant(seq, rng, kind)
            parts.append(''.join(seq))
            centre = k * WINDOW + WINDOW // 2
            rows.append({'chrom': chrom, 'start': centre - SEQ_LEN // 2, 'end': centre + SEQ_LEN // 2, 'kind': kind})
        genome = genomes[chrom] = ''.join(parts)
        fasta.append(f'>{chrom}\n' + '\n'.join(genome[i:i + 80] for i in range(0, len(genome), 80)))
    (out / 'genome.fa').write_text('\n'.join(fasta) + '\n')
    regions = pd.DataFrame(rows)
    x = np.stack([one_hot(genomes[r.chrom][r.start:r.end]).T for r in regions.itertuples()]).astype(np.float32)
    with torch.no_grad():
        y = _model()(torch.tensor(x)).numpy()
    regions[TRACKS] = np.clip(y * np.exp(rng.normal(0, noise, y.shape)), 0, None).round(4)
    regions.to_csv(out / 'regions.csv', index=False)
    return regions
