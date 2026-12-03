# Tutorial: HepG2 vs K562 with a public model

The whole pipeline on a public model: regions chosen and attributed by diffgrammar for two conditions named in the
config, then seqlets, clusters, JASPAR subfamilies, the report, and the marginalization of five motif pairs.

| Path | Contents | In git |
|---|---|---|
| `tutorial.ipynb` | the comparison step by step, executed | yes |
| `config.toml` | the two conditions, region selection, integration steps, report settings, the pairs to marginalize | yes |
| `single_tracks.ipynb` | HepG2 and K562 each on its own, set next to the comparison, executed | yes |
| `config_single.toml` | the same model and pairs as single-track runs | yes |
| `prepare_data.py` | the region table with measured labels, and the held-out chromosomes with their evidence | yes |
| `data/hg38.fa` | the hg38 genome, linked or copied by you, with its `.fai` | no |
| `data/regions.csv`, `data/holdout.json` | written by `prepare_data.py` | no |
| `data/attributions/` | written by the attribute step | no |
| `results/` | the other steps' outputs | no |
| `data/attributions_single/`, `results_single/` | the single-track runs, one folder per cell line | no |

## Running it

Everything runs in the diffgrammar environment (`environment.yml` at the repository root installs gReLU with it), on a
GPU. From this folder:

```bash
ln -s /path/to/hg38.fa data/hg38.fa && ln -s /path/to/hg38.fa.fai data/hg38.fa.fai
python prepare_data.py                 # downloads the model's dataset, writes data/regions.csv and data/holdout.json
diffgrammar pipeline config.toml       # attribution about 25 min, the rest about 5 min
diffgrammar view
```

Or open `tutorial.ipynb` with the `diffgrammar` kernel and run it from the top; it attributes only when no finished
attributions are on disk. The model and the Enformer weights it is built on are downloaded from the gReLU model zoo
the first time and cached in `~/.cache/diffgrammar`.

## The model and the data

The gReLU model-zoo classifier `binary_atac_cell_lines`: an Enformer trunk with a 200 bp input, predicting
cell-type-specific accessibility in seven cell lines (ENCODE ATAC-seq for GM12878, HepG2, IMR90, K562, SK-N-SH and
WTC11; Jurkat from SRR10311798). Its dataset artifact gives 357,155 merged peaks and 97,619 background regions with a
measured label per cell line, peaks binarized by a specificity measure (SPM at threshold 5). Those labels are the
measured values the region selection uses.

**Held-out chromosomes.** Neither the artifact nor its training run records the split. gReLU's default
(`grelu.data.preprocess`: validation chr10, test chr11) is taken and checked against the model's behaviour: across
chromosomes its AUROC against the measured labels is lowest on chr10 (robust z −5.7) and third lowest on chr11
(−3.6). chr19 is second (−3.9) but is the most GC- and gene-dense chromosome and not in the default split, so it is
treated as trained on. Only chr10 and chr11 regions are attributed.

## What the attribute step does here

Conditions A = K562 and B = HepG2 are model tracks. Each condition's target is its predicted probability
(`transform = "sigmoid"` undoes the logit). Regions are on the held-out chromosomes, specific to one cell line and not
the other in the measured labels, and reproduced by the model (predicted probability difference at least 0.4, same
sign): of 45,006 candidates, 1,406 HepG2-high and 1,003 K562-high are kept.

**Integration steps had to be raised to 2,000.** At 200 steps, enough for a Borzoi-based model, the contrast
attributions differ from a 4,000-step reference by 19% (median relative L1); at 1,000 by 3.8% and at 2,000 by 1.5%.
The run's own check, 2,000 against 4,000 steps on 32 regions, gives 1.9%.

## Results

The seqlet cut calibrates to 3.1% of each region's budget. 4,151 seqlets on the three tracks merge into 2,354 sites,
2,284 of them differential, in 50 clusters. With no prior, each lineage's known program comes back:

| HepG2-high | % of regions | K562-high | % of regions |
|---|---|---|---|
| HNF4 (NR2) | 26.8 | GATA, best match GATA1::TAL1 | 55.7 |
| FOXA (FOX) | 14.6 | AP-1 (Fos-related) | 19.0 |
| HNF1A (POU domain factors in JASPAR) | 4.6 | KLF / SP | 16.7 |
| a TAAC site, best match MYBL1 | 4.3 | ATF4 | 3.7 |
| SOX | 4.0 | ETS | 3.2 |
| ONECUT (HD-CUT) | 3.3 | NFY (CCAAT) | 2.8 |

Of the five marginalized pairs, HNF4A with FOXA2 and CEBPB with FOXA2 are more than additive in HepG2 when the sites
are close, and GATA with AP-1 in K562 within about 30 bp; the notebook shows each pair in both cell lines.

## Each cell line on its own

`single_tracks.ipynb` runs HepG2 and K562 as single-track runs: the regions labelled and predicted accessible in each
cell line, 2,000 drawn at random from about 4,000, attributed for that cell line alone (about 12 minutes each).
Nothing is compared, so motifs that act alike in both stay in:

| Motif | HepG2 alone | K562 alone | HepG2-high | K562-high |
|---|---|---|---|---|
| CTCF | 25.5 | 34.6 | 0 | 0 |
| HNF4 (NR2) | 18.3 | 0.8 | 26.8 | 1.0 |
| GATA | 0.8 | 14.5 | 0.6 | 55.7 |
| KLF / SP | 0 | 10.0 | 0.2 | 16.7 |
| ETS | 4.2 | 5.1 | 0.6 | 3.2 |
| E2F | 2.1 | 1.8 | 0 | 0 |

Percent of each set's regions; the last two columns are the comparison's classes. CTCF is the most common motif in
both cell lines and never separates them. The cooperativity of the five pairs in each cell line equals what the
comparison reports for that cell line.

## Caveats

- **Labels are specificity calls**, not raw accessibility: a region is positive in a cell line when its signal is
  specific to it. The model therefore predicts specificity, and HepG2 vs K562 is read through that.
- **200 bp windows.** Every pair of sites is within 200 bp and most regions carry one or two sites, so this system
  has few site pairs per region; the marginalization sets the pairs in synthetic backgrounds instead.
- **The held-out call is inferred** from the default split and the model's accuracy, not read from a record.
