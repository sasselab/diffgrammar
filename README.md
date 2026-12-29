<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sasselab/diffgrammar/main/docs/images/logo-dark.png">
    <img alt="diffgrammar" src="https://raw.githubusercontent.com/sasselab/diffgrammar/main/docs/images/logo.png" width="360">
  </picture>
</h1>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25749355"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25749355.svg"></a>
  <a href="https://pypi.org/project/diffgrammar/"><img alt="PyPI" src="https://img.shields.io/pypi/v/diffgrammar"></a>
</p>

Differential motif grammar from sequence-to-function models. Give diffgrammar a trained model and two conditions (two
cell types, two genotypes, two groups of output tracks). It picks the regions the model separates between them,
attributes each condition, finds the motif instances that drive the difference, groups them into motifs and JASPAR
families, and, for motif pairs you name, measures how they combine in each condition by in silico marginalization.
A browser viewer shows the result. The same pipeline also analyses output tracks one at a time, without a
comparison (single-track runs).

![The diffgrammar pipeline: inputs, the attribute and marginalize steps that run the model, and the seqlets, cluster, families and report steps that need only diffgrammar](https://raw.githubusercontent.com/sasselab/diffgrammar/main/docs/images/pipeline.png)

## Install

From PyPI, into an environment with Python 3.10 to 3.12:

```bash
pip install "diffgrammar[view]"            # the pipeline and the viewer
pip install "diffgrammar[view,grelu]"      # also gReLU model-zoo models
```

For the tutorials and the tests, clone the repository and create its environment:

```bash
git clone https://github.com/sasselab/diffgrammar.git
cd diffgrammar
conda env create -f environment.yml
conda activate diffgrammar
python -m ipykernel install --user --name diffgrammar --display-name diffgrammar   # for the tutorial notebooks
```

This one environment runs the whole pipeline, the viewer, the tests and the tutorials, gReLU models included. It
installs the CUDA 12.8 build of torch; on a machine without a GPU, change `cu128` to `cpu` in `environment.yml`.

To install the clone into an environment you already have: `pip install -e ".[view]"`, adding `grelu` for gReLU
model-zoo models and `notebooks` for the tutorials. diffgrammar pins `numpy<2`, `pandas<3` and `pyarrow<20`.

**A model with its own environment.** Only two steps run the model, `attribute` and `marginalize`; the rest need only
diffgrammar. When a model needs packages that conflict with diffgrammar's pins, add diffgrammar to the model's
environment without its dependencies (`pip install --no-deps -e /path/to/diffgrammar`), run the model steps there,
and the rest in the diffgrammar environment. The Decima tutorial works this way.

## Quick start

A run is one TOML config. A minimal one:

```toml
[run]
out_dir = "results"

[attribute]
predictor = "my_model.py:make_predictor"   # a function returning the model, see "Your model" below
regions = "regions.csv"            # chrom, start, end, and a measured value per model track if you have them
genome = "hg38.fa"
seq_len = 200                      # the model's input length
a = ["K562"]                       # condition A: model output tracks
b = ["HepG2"]                      # condition B
label_a = "K562"
label_b = "HepG2"
transform = "sigmoid"              # the model output back to signal: sigmoid, pow2m1, exp or identity
holdout_chroms = ["chr10", "chr11"]

[marginalize]                      # optional: motif pairs to test
pairs = [["HNF4A", "FOXA2"], ["GATA", "AP1"]]
motifs = { HNF4A = "RGTCCAAAGGTCA", FOXA2 = "GTAAACA", GATA = "TTATCW", AP1 = "RTGACTCA" }
```

```bash
diffgrammar pipeline config.toml                     # every step, in order
diffgrammar pipeline config.toml --max-regions 200   # a quick check on the first regions
diffgrammar view                                     # the result in the browser
```

Each step also runs alone, `diffgrammar <step> config.toml`:

| Step | What it does | Writes, under `out_dir` |
|---|---|---|
| `attribute` | chooses the regions the model separates and attributes both conditions (runs the model) | `attributions/` |
| `seqlets` | calls seqlets on each condition and on their difference, at a cut calibrated on the run | `seqlets/`, `thresholds.csv`, `seqlet_settings.json` |
| `cluster` | merges each site's seqlets across tracks and clusters them into motifs | `cluster_summary.csv`, `cluster_consensus/`, `merged_seqlets/` |
| `families` | names each motif by its best JASPAR matrix, family and subfamily | `jaspar_matches.json`, `families/` |
| `report` | motif tables and figures | `report/` |
| `marginalize` | inserts motif pairs into backgrounds and reads their cooperativity (runs the model) | `marginalize/` |
| `pair-regression` | fits every motif pair against a measured fold change | `pair_regression/` |

`marginalize run` computes only the pairs a store does not hold yet, so pairs can be added later. Every step appends
its settings, the diffgrammar version and git commit to `run.json`.

## Your model

A model is a torch module that takes one-hot sequence `(N, 4, L)`, bases in the order A, C, G, T, and returns
`(N, tracks)` or `(N, tracks, bins)`. Wrap it with a name for each output track, in a function the config can name:

```python
# my_model.py
from diffgrammar.marginalize import TorchEnsemble

def make_predictor():
    model = ...                                   # load your trained model
    return TorchEnsemble([model], member_names=['model'], all_tracks=['GM12878', 'HepG2', 'K562'])
```

Several models (cross-validation folds) go in as several members. Any gReLU model-zoo model loads with
`predictor = "diffgrammar.marginalize.predictor:grelu_zoo"` and `predictor_kwargs = { project = "..." }`. From Python,
pass the object instead: `Analysis('config.toml', predictor=pred)` (`docs/python.md`).

Attributions made elsewhere can be read too: name them in `[attributions]` and the conditions in `[contrasts]`
instead of `[attribute]` (`docs/config.md`).

**One track at a time.** To ask what the model uses for each output on its own, without comparing two conditions,
list the tracks in place of `a` and `b`. Each becomes its own run in `results/<track>`, and every command takes
`--track` to pick one:

```toml
[attribute]
tracks = ["HepG2", "K562"]
min_signal = 0.5                   # the track's measured signal, where the region table has it
min_pred = 0.5                     # and its predicted signal
```

A seqlet then raises or lowers its track. See "Single-track runs" in `docs/config.md`.

## Tutorials

| Tutorial | What it shows | Needs |
|---|---|---|
| [`tutorials/toy`](https://github.com/sasselab/diffgrammar/blob/main/tutorials/toy/tutorial.ipynb) | every step on a toy model with a planted grammar, each output checked against the answer | a CPU, about a minute |
| [`tutorials/toy/single_tracks`](https://github.com/sasselab/diffgrammar/blob/main/tutorials/toy/single_tracks.ipynb) | the same toy as two single-track runs: what the model uses for each output on its own | a CPU, about a minute |
| [`tutorials/hepg2_vs_k562`](https://github.com/sasselab/diffgrammar/blob/main/tutorials/hepg2_vs_k562/README.md) | the same steps on a public gReLU model-zoo classifier, HepG2 against K562 accessibility | a GPU and the hg38 genome |
| [`tutorials/hepg2_vs_k562/single_tracks`](https://github.com/sasselab/diffgrammar/blob/main/tutorials/hepg2_vs_k562/single_tracks.ipynb) | HepG2 and K562 each on its own with the same model, next to the comparison: what each cell line uses, shared motifs such as CTCF included | a GPU and the hg38 genome |
| [`tutorials/decima`](https://github.com/sasselab/diffgrammar/blob/main/tutorials/decima/README.md) | a gene-expression model with 524 kb inputs (Decima), lung against heart macrophages, attributions made in the model's own environment | a GPU and a decima environment |

Start with the toy: it is the step-by-step guide, and its answers are known.

## Viewer

![The viewer's Families page: motif families with their regions per class, and the cluster figure of the selected family](https://raw.githubusercontent.com/sasselab/diffgrammar/main/docs/images/viewer_families.png)

`diffgrammar view`, in the folder of a run's config, opens the run in the browser: the motif families with their
logos and regions down to single bases, which motifs occur together and whether that differs between the
conditions, one motif's effect against another's per region, and the cooperativity of the marginalized pairs. It
needs no GPU and no model. `diffgrammar export` packs a run into a small folder that someone else opens the same
way. See `docs/viewer.md`.

## Documentation

| | |
|---|---|
| [`docs/config.md`](https://github.com/sasselab/diffgrammar/blob/main/docs/config.md) | every config section and setting, with its default |
| [`docs/methods.md`](https://github.com/sasselab/diffgrammar/blob/main/docs/methods.md) | what each step computes, and the statistics of the viewer |
| [`docs/viewer.md`](https://github.com/sasselab/diffgrammar/blob/main/docs/viewer.md) | the viewer's pages and sharing a run |
| [`docs/python.md`](https://github.com/sasselab/diffgrammar/blob/main/docs/python.md) | `Analysis`, the model wrapper and the modules |

## Tests

```bash
pytest
```

The tests run on synthetic data, without project files or a GPU: the attribution convention against captum, region
selection, seqlet calling and calibration, clustering, marginalization (a linear model is exactly additive, a planted
interaction is recovered in the right condition), the whole pipeline on a toy model, and every viewer page rendered
headless.

## Cite

diffgrammar is archived on Zenodo. The concept DOI [10.5281/zenodo.25749355](https://doi.org/10.5281/zenodo.25749355)
always resolves to the latest version; each release also has its own DOI (0.1.1:
[10.5281/zenodo.25749356](https://doi.org/10.5281/zenodo.25749356)). GitHub's "Cite this repository" button gives
the citation in APA and BibTeX from `CITATION.cff`.

```bibtex
@software{diffgrammar,
  author  = {Mourouzidou, Eleni and Sasse, Alexander},
  title   = {diffgrammar},
  year    = {2026},
  doi     = {10.5281/zenodo.25749355},
  url     = {https://github.com/sasselab/diffgrammar}
}
```

## License

MIT, see `LICENSE`. The motif alignment (`diffgrammar.align`) reimplements functions of
[drg_tools](https://github.com/sasselab/DRG) by Alexander Sasse (BSD 3-clause), whose notice is included in `LICENSE`.
