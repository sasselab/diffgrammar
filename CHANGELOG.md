# Changelog

Versions follow [semantic versioning](https://semver.org): a minor release (0.x.0) adds features or changes results, a
patch release (0.x.y) fixes or speeds up without changing results. Each entry says which outputs change and whether
finished runs should be rerun.

## 0.1.1

No outputs change; finished runs need no rerun.

- Citation metadata (`CITATION.cff`, `.zenodo.json`) so that GitHub releases are archived on Zenodo with a DOI.
- README: the logo and the PyPI install instructions.

## 0.1.0

First public release.

- The pipeline: `attribute`, `seqlets`, `cluster`, `families`, `report`, `marginalize` and `pair-regression`, one TOML
  config per run, every step also runnable alone.
- Seqlets called on each condition and on their difference, at a cut calibrated on the run (`pct = "auto"`).
- Single-track runs: each listed output track analysed on its own, without a comparison (`[attribute] tracks`).
- The viewer (`diffgrammar view`) and `diffgrammar export` for sharing a run.
- Motif alignment and clustering distances in `diffgrammar.align`, a reimplementation of the drg_tools functions
  (identical clusters and consensus on the tutorial runs).
- Tutorials: a toy model with a planted grammar, a public gReLU classifier (HepG2 against K562, and each cell line on
  its own), and Decima.
