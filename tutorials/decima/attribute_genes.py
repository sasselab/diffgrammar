"""
Decima (Genentech: Borzoi fine-tuned on 8,856 single-cell pseudobulks) as a two-condition model for diffgrammar.

Decima reads a 524,288 bp window around a gene plus a fifth input channel marking the gene, and predicts the gene's
expression, log(CPM + 1), in every pseudobulk. A condition is a group of pseudobulks chosen by a query on their
metadata (cell type, tissue, disease, study). The decima package supplies the model, the gene windows, the gene masks
and the stored predictions; diffgrammar supplies everything else, with the pipeline's defaults:

    select      genes Decima did not train on (its val and test splits) and predicts well (correlation with the
                measurement across pseudobulks >= min_pearson), whose predicted expression differs between the two
                conditions (attribute.select_regions without measured values, on CPM: |log2 fold change| >= lfc); the
                n_genes strongest in each direction. Decima's distributed metadata has no measured expression, so the
                selection rests on its predictions
    attribute   integrated gradients of each condition's mean predicted CPM over the four sequence channels, from a
                uniform 0.25 reference, the gene mask held fixed (attribute.integrated_gradients), hypothetical
                attributions, written in the peak_npz layout; first checks the forward pass against Decima's stored
                predictions and n_steps against 2 n_steps on a few genes
    qc          keeps the genes whose contrast contributions sum to the predicted difference within `tolerance`
                (qc.csv, and links in attributions_qc/genes for `diffgrammar pipeline`)

    python attribute_genes.py select    OUT --a QUERY --b QUERY --label-a A --label-b B [--n-genes 50]
    python attribute_genes.py attribute OUT [--model v1_rep0] [--n-steps 128] [--chunk 2] [--check-genes 2]
    python attribute_genes.py qc        OUT [--tolerance 0.25]

`select` and `attribute` run in the decima environment, with diffgrammar added to it without its dependencies
(pip install --no-deps -e ../.. from this folder; README.md). `qc` runs in either environment.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def select(out: Path, a: str, b: str, label_a: str, label_b: str, n_genes: int, lfc: float, min_signal: float,
           min_pearson: float, splits=('test',)):
    from decima import DecimaResult
    from diffgrammar.attribute import select_regions
    from diffgrammar.contrast import Contrast

    res = DecimaResult.load()
    cells = res.cell_metadata
    ia, ib = list(cells.query(a).index), list(cells.query(b).index)
    log(f'{label_a}: {len(ia)} pseudobulks ({a}); {label_b}: {len(ib)} ({b})')
    var = res.gene_metadata
    held = var['dataset'].isin(splits)
    genes = var[held & (var['pearson'] >= min_pearson)]
    log(f'{len(genes)} genes of the {"/".join(splits)} split with correlation >= {min_pearson} (of {int(held.sum())})')
    # the metadata Decima distributes holds its predictions but no measured expression (X is empty), so the
    # genes are chosen on the predicted difference, as attribute.select_regions does without measured values
    pred = np.exp(np.asarray(res.anndata[ia + ib, list(genes.index)].layers['preds'], np.float64))
    regions = genes[['chrom', 'start', 'end', 'strand', 'pearson']].reset_index(names='gene')
    predicted = np.stack([pred[:len(ia)].mean(0), pred[len(ia):].mean(0)], 1)
    cond = Contrast('decima', ia, ib, label_a, label_b)
    cand = select_regions(regions, predicted, cond, {'lfc': lfc, 'min_signal': min_signal})
    kept = cand[cand['selected']].assign(size=lambda d: d['log2fc'].abs())
    top = kept.sort_values('size', ascending=False).groupby('class').head(n_genes)
    cand['attributed'] = cand['gene'].isin(top['gene'])
    out.mkdir(parents=True, exist_ok=True)
    cand.to_csv(out / 'candidates.csv', index=False, float_format='%.6g')
    info = {'a': {'label': label_a, 'query': a, 'pseudobulks': ia}, 'b': {'label': label_b, 'query': b, 'pseudobulks': ib},
            'genes': f'Decima {"/".join(splits)} genes (not trained on) with correlation >= {min_pearson}',
            'selection': {'on': 'predicted (Decima ensemble preds layer; no measured expression distributed)',
                          'lfc': lfc, 'min_signal': min_signal, 'n_genes_per_class': n_genes},
            'n_candidates': len(cand), 'kept': kept['class'].value_counts().to_dict(),
            'attributed': top['class'].value_counts().to_dict()}
    (out / 'selection.json').write_text(json.dumps(info, indent=1) + '\n')
    log(f'{len(cand)} genes, kept {info["kept"]}, attributing {info["attributed"]}')


def attribute(out: Path, model_name: str, n_steps: int, chunk: int, check_genes: int, device: str,
              max_genes=None):
    import torch
    from decima import DecimaResult
    from diffgrammar.attribute import Target, convergence, integrated_gradients

    info = json.loads((out / 'selection.json').read_text())
    cand = pd.read_csv(out / 'candidates.csv')
    todo = cand[cand['attributed']].head(max_genes) if max_genes else cand[cand['attributed']]
    res = DecimaResult.load()
    res.load_model(model_name, device=device)
    model = res.model.to(device).eval()          # the LightningModel: its forward applies Decima's exp activation
    model.reset_transform()
    for p in model.parameters():
        p.requires_grad_(False)
    order = {c: i for i, c in enumerate(res.cells)}
    target = Target([order[c] for c in info['a']['pseudobulks']], [order[c] for c in info['b']['pseudobulks']], 'exp')
    la, lb = info['a']['label'], info['b']['label']
    gdir = out / 'attributions' / 'genes'
    gdir.mkdir(parents=True, exist_ok=True)

    def inputs(gene):
        oh, mask = res.prepare_one_hot(gene)
        oh, mask = np.asarray(oh, np.float32), torch.as_tensor(np.asarray(mask, np.float32), device=device)
        return oh, (lambda x: model(torch.cat([x, mask.expand(len(x), 1, mask.shape[-1])], 1)))

    g0 = todo['gene'].iloc[0]                    # the model as wired here against Decima's stored predictions
    oh, fwd = inputs(g0)
    with torch.no_grad():
        y = fwd(torch.as_tensor(oh[None], device=device)).double().cpu().numpy().reshape(-1)
    stored = np.asarray(res.anndata[:, g0].layers[model_name], np.float64).reshape(-1)
    log(f'{g0}: forward vs stored {model_name} predictions over {len(stored)} pseudobulks: r {np.corrcoef(y, stored)[0, 1]:.5f}, '
        f'max |diff| {np.abs(y - stored).max():.4f}')
    record = dict(info, model=model_name, n_steps=n_steps, baseline='uniform 0.25 over the 4 sequence channels, gene mask fixed',
                  ig_target='mean over a condition\'s pseudobulks of exp(prediction): CPM + 1, Decima predicting log(CPM + 1)',
                  hypothetical=True)
    if check_genes:
        conv = []
        for g in todo['gene'].iloc[:check_genes]:
            oh, fwd = inputs(g)
            t0 = time.time()
            conv.append(convergence(fwd, oh[None], target, n_steps, chunk, batch=1, device=device))
            log(f'{g}: {n_steps} vs {2 * n_steps} steps, relative L1 {conv[-1]["relative_l1_median"]:.3f}, '
                f'r {conv[-1]["r_median"]:.4f} ({time.time() - t0:.0f} s)')
        record['convergence'] = conv
    elif (out / 'attributions' / 'config.json').exists():      # a resumed run keeps the check it made when it started
        earlier = json.loads((out / 'attributions' / 'config.json').read_text())
        if 'convergence' in earlier:
            record['convergence'] = earlier['convergence']
    (out / 'attributions' / 'config.json').write_text(json.dumps(record, indent=1, default=str) + '\n')
    for k, (_, row) in enumerate(todo.iterrows(), 1):
        centre = (int(row['start']) + int(row['end'])) // 2
        path = gdir / f"{row['chrom']}_{centre}.npz"
        if path.exists():
            continue
        t0 = time.time()
        oh, fwd = inputs(row['gene'])
        tss_position = int(np.argmax(np.asarray(res.prepare_one_hot(row['gene'])[1]).ravel() > 0))   # the gene mask's start
        hyp, fx, fr = integrated_gradients(fwd, oh[None], target, n_steps, chunk, device)
        contrib = hyp[0] * oh.T[None]
        sums, delta = contrib.sum(axis=(1, 2)), fx[0] - fr
        ratio = [float(s / d) if abs(d) > 1e-9 else float('nan') for s, d in zip(sums, delta)]
        meta = {'peak_id': row['gene'], 'gene': row['gene'], 'chrom': row['chrom'], 'start': int(row['start']),
                'end': int(row['end']), 'strand': row['strand'], 'tss_position': tss_position,
                'class': row['class'], 'log2fc': float(row['log2fc']),
                'q': None if pd.isna(row.get('q')) else float(row['q']), 'pred_diff': float(row['pred_diff']),
                'meas_diff': None if pd.isna(row.get('meas_diff')) else float(row['meas_diff']),
                'selection': row['selection'], 'completeness': ratio, 'celltypes': [la, lb], 'fold': 'held_out'}
        np.savez_compressed(path, hypothetical=hyp[0].astype(np.float32), sequence=oh.astype(np.uint8),
                            predicted=fx[0].astype(np.float32), reference=fr.astype(np.float32),
                            celltypes=np.array([la, lb]), metadata=np.array(json.dumps(meta)))
        log(f"{k}/{len(todo)} {row['gene']} ({row['class']}): completeness {ratio[0]:.3f} / {ratio[1]:.3f} "
            f'({time.time() - t0:.0f} s)')
    r = np.asarray([json.loads(str(np.load(f, allow_pickle=True)['metadata']))['completeness'] for f in gdir.glob('*.npz')], float)
    r = r[np.isfinite(r)]
    if len(r):
        record['completeness'] = {'median': float(np.median(r)), 'within_10pct': float(np.mean(np.abs(r - 1) <= 0.1))}
        (out / 'attributions' / 'config.json').write_text(json.dumps(record, indent=1, default=str) + '\n')
    log('done')


def qc(out: Path, tolerance: float):
    """Per gene, how far each condition's and the contrast's contributions are from the predicted difference."""
    rows = []
    for f in sorted((out / 'attributions' / 'genes').glob('*.npz')):
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d['metadata']))
        sums = (d['hypothetical'] * d['sequence'].astype(np.float32).T[None]).sum(axis=(1, 2))
        delta = d['predicted'] - d['reference']
        rows.append({'gene': meta['gene'], 'class': meta['class'], 'file': f.name, 'completeness_a': sums[0] / delta[0],
                     'completeness_b': sums[1] / delta[1], 'completeness_contrast': (sums[1] - sums[0]) / (delta[1] - delta[0])})
    t = pd.DataFrame(rows)
    t['kept'] = (t['completeness_contrast'] - 1).abs() <= tolerance
    t.to_csv(out / 'qc.csv', index=False, float_format='%.4g')
    keep = out / 'attributions_qc' / 'genes'
    keep.mkdir(parents=True, exist_ok=True)
    for link in keep.glob('*.npz'):
        if link.is_symlink():
            link.unlink()
    for name in t.loc[t['kept'], 'file']:
        (keep / name).symlink_to(Path('..') / '..' / 'attributions' / 'genes' / name)
    log(f'kept {int(t["kept"].sum())} of {len(t)} genes within {tolerance:.0%}: {t[t["kept"]]["class"].value_counts().to_dict()}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select')
    s.add_argument('out', type=Path)
    s.add_argument('--a', required=True)
    s.add_argument('--b', required=True)
    s.add_argument('--label-a', required=True)
    s.add_argument('--label-b', required=True)
    s.add_argument('--n-genes', type=int, default=50)
    s.add_argument('--lfc', type=float, default=0.5)
    s.add_argument('--min-signal', type=float, default=1.0)
    s.add_argument('--min-pearson', type=float, default=0.5)
    s.add_argument('--splits', default='test,val', help="Decima gene splits to draw from: 'test', 'val' (never 'train')")
    t = sub.add_parser('attribute')
    t.add_argument('out', type=Path)
    t.add_argument('--model', default='v1_rep0')
    t.add_argument('--n-steps', type=int, default=128)
    t.add_argument('--chunk', type=int, default=2)
    t.add_argument('--check-genes', type=int, default=2)
    t.add_argument('--device', default='cuda')
    t.add_argument('--max-genes', type=int, default=None, help='the first N selected genes only (a timing run)')
    q = sub.add_parser('qc')
    q.add_argument('out', type=Path)
    q.add_argument('--tolerance', type=float, default=0.25)
    a = ap.parse_args()
    if a.cmd == 'select':
        select(a.out, a.a, a.b, a.label_a, a.label_b, a.n_genes, a.lfc, a.min_signal, a.min_pearson, a.splits.split(','))
    elif a.cmd == 'attribute':
        attribute(a.out, a.model, a.n_steps, a.chunk, a.check_genes, a.device, a.max_genes)
    else:
        qc(a.out, a.tolerance)


if __name__ == '__main__':
    main()
