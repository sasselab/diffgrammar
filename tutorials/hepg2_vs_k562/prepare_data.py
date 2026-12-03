"""
Inputs for the HepG2 vs K562 run: the gReLU zoo model `binary_atac_cell_lines`, its measured training labels as the
region table, and the chromosomes the model did not train on.

    python prepare_data.py           # in the diffgrammar environment (it has gReLU), from this folder

The genome is the one config.toml names ([attribute] genome, data/hg38.fa by default). The model's predictions on
all 454,774 regions take a few minutes on a GPU.

The model (an Enformer-trunk classifier, 200 bp input) predicts cell-type-specific accessibility in seven cell lines.
Its dataset artifact holds 454,774 regions (357,155 merged ATAC peaks, 97,619 background) with a measured binary label
per cell line: ENCODE ATAC-seq peaks binarized by a specificity measure (SPM, threshold 5), Jurkat from SRR10311798.

Writes, into data/ (git-ignored):

    regions.csv     chrom, start, end, peak_id, peak_type, and one measured label column per cell line
    holdout.json    per-chromosome AUROC of the model against those labels, and the chromosomes it held out

Neither the artifact nor its training run records which chromosomes were held out. gReLU's own default split
(grelu.data.preprocess: val_chroms ['chr10'], test_chroms ['chr11']) is taken, and checked against the model's
behaviour: the per-chromosome AUROC against the measured labels puts chr10 lowest (robust z -5.7) and chr11 third
(-3.6). The second lowest, chr19 (-3.9), is the most GC- and gene-dense chromosome, where accessibility models
score lower anyway, and is not in the default split, so it is treated as trained on. holdout.json keeps the
evidence next to the call.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from diffgrammar import config

HERE = Path(__file__).resolve().parent
CFG = config.load(HERE / 'config.toml')
PROJECT = CFG['attribute']['predictor_kwargs']['project']
GENOME = CFG['attribute']['genome']
SEQ_LEN = CFG['attribute']['seq_len']
GRELU_DEFAULT_HOLDOUT = ['chr10', 'chr11']        # grelu.data.preprocess defaults: val_chroms, test_chroms


def read_artifact(path: Path) -> pd.DataFrame:
    import h5py
    with h5py.File(path, 'r') as f:
        cells = [c.decode() if isinstance(c, bytes) else str(c) for c in f['obs/_index'][:]]
        chroms = [c.decode() for c in f['var/chrom/categories'][:]]
        types = [c.decode() for c in f['var/peakType/categories'][:]]
        df = pd.DataFrame({
            'chrom': np.array(chroms)[f['var/chrom/codes'][:]],
            'start': f['var/start'][:], 'end': f['var/end'][:],
            'peak_id': [p.decode() for p in f['var/_index'][:]],
            'peak_type': np.array(types)[f['var/peakType/codes'][:]],
        })
        X = f['X'][:]
    for k, c in enumerate(cells):
        df[c] = X[k].astype(np.int8)
    return df


def one_hot_windows(df: pd.DataFrame) -> np.ndarray:
    from pyfaidx import Fasta
    from diffgrammar.sequence import one_hot
    fa = Fasta(GENOME)
    centre = (df.start.to_numpy() + df.end.to_numpy()) // 2
    out = np.zeros((len(df), 4, SEQ_LEN), np.float32)
    for k, (c, m) in enumerate(zip(df.chrom, centre)):
        out[k] = one_hot(str(fa[c][m - SEQ_LEN // 2:m + SEQ_LEN // 2])).T
    return out


def main():
    import grelu.resources as r
    from diffgrammar.marginalize.predictor import grelu_zoo
    from sklearn.metrics import roc_auc_score

    data = HERE / 'data'
    data.mkdir(exist_ok=True)
    if not Path(GENOME).exists():
        raise SystemExit(f'no genome at {GENOME}: link your hg38 FASTA there (ln -s /path/to/hg38.fa {GENOME}), '
                         'or set [attribute] genome in config.toml')
    raw = data / 'zoo_dataset'
    if not (raw / 'anndata_binary.h5ad').exists():
        r.get_artifact('dataset', project=PROJECT).download(root=str(raw))
    df = read_artifact(raw / 'anndata_binary.h5ad')
    df.to_csv(data / 'regions.csv', index=False)
    cells = [c for c in df.columns if c not in ('chrom', 'start', 'end', 'peak_id', 'peak_type')]
    print(f'{len(df)} regions, cell lines {cells}', flush=True)

    pred = grelu_zoo(PROJECT, batch_size=1024)
    logits = np.zeros((len(df), len(pred.tracks)), np.float32)
    for k0 in range(0, len(df), 20000):
        x = one_hot_windows(df.iloc[k0:k0 + 20000])
        logits[k0:k0 + len(x)] = pred.predict(x)[0, :, :, 0]
        print(f'  predicted {min(k0 + 20000, len(df))}/{len(df)}', flush=True)
    rows = []
    for chrom, d in df.groupby('chrom', sort=False):
        ix = d.index.to_numpy()
        auc = [roc_auc_score(d[c], logits[ix, pred.tracks.index(c)]) for c in cells if d[c].nunique() == 2]
        rows.append({'chrom': chrom, 'n': len(d), 'mean_auroc': float(np.mean(auc)), 'min_auroc': float(np.min(auc))})
    per = pd.DataFrame(rows).sort_values('mean_auroc')
    med, mad = per.mean_auroc.median(), (per.mean_auroc - per.mean_auroc.median()).abs().median()
    per['z'] = (per.mean_auroc - med) / (1.4826 * mad)
    print(per.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    low = per.loc[per.z < -3, 'chrom'].tolist()
    held = [c for c in GRELU_DEFAULT_HOLDOUT if c in low]
    print(f'below 3 robust SD: {low}; gReLU default split {GRELU_DEFAULT_HOLDOUT}; held out: {held}')
    (data / 'holdout.json').write_text(json.dumps({
        'model': PROJECT, 'holdout_chroms': held,
        'rule': ("gReLU's default split (val chr10, test chr11), kept where the model's mean AUROC over cell lines "
                 'is more than 3 robust SD (1.4826 MAD) below the median, as a check that it did not train on them'),
        'low_auroc_chroms': low, 'per_chromosome': per.to_dict('records')}, indent=2) + '\n')


if __name__ == '__main__':
    main()
