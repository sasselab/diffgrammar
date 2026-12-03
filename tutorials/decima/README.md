# Tutorial: Decima, gene expression in two conditions

The other tutorials explain chromatin accessibility in 200 bp regions. This one runs diffgrammar on a gene-expression
model: [Decima](https://github.com/Genentech/decima) (Genentech), Borzoi fine-tuned on 8,856 single-cell pseudobulks
across cell types, tissues and diseases. Which sequence features make a gene more expressed in lung macrophages than
in heart macrophages, or the reverse?

| Path | Contents | In git |
|---|---|---|
| `attribute_genes.py` | gene selection, attributions and the completeness filter, in the decima environment | yes |
| `config.toml` | diffgrammar settings for the attributions it writes | yes |
| `tutorial.ipynb` | the run step by step, executed | yes |
| `runs/macrophage_lung_vs_heart/` | candidates, attributions (1.5 GB), `qc.csv` | no |
| `results/` | seqlets, clusters, families, report | no |

## What is different about Decima

- **Genes, not peaks.** Each input is a 524,288 bp window around one gene, and the output is that gene's expression,
  log(CPM + 1), in every pseudobulk. A condition is a group of pseudobulks, chosen by a query on their metadata.
- **A fifth input channel** marks the gene. The attributions integrate over the four sequence channels only, with
  the mask held fixed. Decima's model is called through its own `LightningModel`, whose forward applies the output
  activation (`exp`); the script checks it against Decima's stored predictions (r 1.0000).
- **No measured expression is distributed.** Decima's metadata holds its predictions but not the measured values, so
  genes are chosen on the predicted difference, among genes Decima never trained on (its validation and test genes)
  and predicts well (correlation with the measurement across pseudobulks at least 0.5).
- **Gene structure is part of the input.** Decima reads the whole gene, so splice sites and core promoter elements
  carry part of the attribution alongside transcription factor sites (see Caveats).

## The comparison

ENCODE macrophages, lung (6 pseudobulks, lung samples and lobes) against heart (4, one per chamber): one study and
one protocol.
A first choice, lung against blood macrophages, compared different studies, and its differences were mostly
single-nucleus against whole-cell RNA (91% of genes higher in lung, mainly long genes such as UTRN, AUTS2, PRKN). Within
one study the predicted differences are centred on zero.

## Running it

```bash
# once: a decima environment, with diffgrammar added without its dependencies (decima pins its own gReLU and numpy 2)
conda create -n decima python=3.11 pip
conda activate decima
pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.*"
pip install decima
pip install --no-deps -e ../..          # from this folder: diffgrammar's attribution code, decima's packages

# decima env, from this folder
python attribute_genes.py select runs/macrophage_lung_vs_heart \
  --a "study == 'ENCODE' and cell_type == 'macrophage' and organ == 'heart'" \
  --b "study == 'ENCODE' and cell_type == 'macrophage' and organ == 'lung'" \
  --label-a heart --label-b lung --n-genes 50
python attribute_genes.py attribute runs/macrophage_lung_vs_heart --n-steps 128
python attribute_genes.py qc runs/macrophage_lung_vs_heart

# diffgrammar env, from this folder
conda activate diffgrammar
diffgrammar pipeline config.toml       # or tutorial.ipynb with the diffgrammar kernel
diffgrammar view
```

`attribute_genes.py` uses only diffgrammar's region selection and integrated gradients, which run with decima's
packages; every other step runs in the diffgrammar environment.

The first run downloads Decima's metadata (3.3 GB) and one model replicate (2.3 GB). Attribution costs one forward
and backward pass of a Borzoi-size model per integration step: about 100 s per gene at 128 steps on a shared GPU.

## Integration steps

128 steps converge on this model (2.5% from 256, relative L1). The run in the notebook used **32 steps** to save time:
32 differs from 64 by 13 to 15%, and the contrast contributions of 29 of 100 genes missed the predicted difference by
more than 25%, a few with the wrong sign. `qc` keeps the other 71 genes (38 lung-high, 33 heart-high). Rerun at 128
steps before reading anything at the level of single sites.

## Caveats

- **Splice and promoter signals.** Some of the largest clusters are 5' splice donor sites (GTAAG, AGGT), which JASPAR
  has no matrix for and labels ZNF784 and SNAI3, and the TATA box of core promoters (TBP). They are real inputs of the
  model, not transcription factor motifs.
- **Ambient RNA.** Single-nucleus heart data carries cardiomyocyte transcripts into other cell types. Several
  heart-high genes are cardiomyocyte genes (ABRA, MYBPC3, DES, PLN), and some lung-high genes are epithelial (GRHL2,
  CDCP1). Decima learned the pseudobulks as they are, so motifs of heart-high genes may partly be the cardiomyocyte
  program.
- **Predicted, not measured.** The genes are chosen on Decima's predictions; one replicate (`v1_rep0`) is attributed.
- **71 genes.** The seqlet cut is calibrated on 71 genes, too few to bound it from below, which the seqlets step
  reports; motif counts per side are a few genes each.
