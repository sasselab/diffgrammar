# Using diffgrammar from Python

Everything the command line does is available from Python through `Analysis`, which also reads a finished run back
as tables and figures. The tutorials use it throughout.

```python
from diffgrammar import Analysis
from diffgrammar.marginalize import TorchEnsemble

pred = TorchEnsemble([model], member_names=['model'], all_tracks=track_names)   # a model already in memory
an = Analysis('config.toml', predictor=pred)       # or Analysis('config.toml') when the config names a predictor
an.run_pipeline()                                  # or one step at a time: an.run_attribute(), an.run_seqlets(), ...
an.top_motifs()
an.cooperativity_summary()
```

`Analysis` reads a finished run lazily, so a new session can tabulate and plot it without recomputing anything.

A single-track config (`[attribute] tracks`) holds one run per track: `Analysis.per_track(config)` returns them as a
dict, track to `Analysis`, each with its own folder. `an.single` is true for such a run, and `an.directions` names the
two signs: `('stronger in A', 'stronger in B')` in a comparison, `('lowers X', 'raises X')` for one track.

```python
runs = Analysis.per_track('config.toml', predictor=pred)
for track, an in runs.items():
    an.run_pipeline()
```

| | Methods |
|---|---|
| Run a step | `run_pipeline`, `run_attribute`, `run_seqlets`, `run_cluster`, `run_families`, `run_report`, `run_marginalize` |
| Tables | `region_table`, `expression_table`, `region_genes`, `pair_effects`, `motif_targets`, `candidates`, `attribution_info`, `seqlet_counts`, `clusters`, `families`, `annotations`, `top_motifs`, `cooperativity(scan)`, `cooperativity_summary`, `provenance` |
| One region | `example`, `plot_example_logos`, `plot_example_tracks`, `plot_example_seqlets`, `plot_example_cwms`, `threshold_sweep`, `plot_threshold_sweep` |
| Figures | `plot_selection_funnel`, `plot_predicted_signal`, `plot_measured_predicted`, `plot_seqlet_threshold`, `plot_effect_scatter`, `plot_motif_targets`, `plot_region_selection`, `plot_seqlet_overview`, `plot_cluster_sizes`, `plot_cluster_members`, `plot_jaspar_matches`, `plot_cluster_logos`, `plot_cluster_report`, `plot_marginalization`, `show(path)` |
| Objects | `seqlets`, `sites`, `thresholds`, `consensus`, `logos`, `store`, `design`, `pct` |

Every `plot_*` method takes `save='name'` to write `name.pdf` and `name.png` into `<out_dir>/figures`
(`plot_marginalization(save=True)` writes each of its figures under its own name).

## The model

A model enters as a `TorchEnsemble` of one or more torch modules. Each takes one-hot sequence `(N, 4, L)`, bases in
the order A, C, G, T, and returns `(N, tracks)` or `(N, tracks, bins)`.

```python
pred = TorchEnsemble([model], member_names=['model'], all_tracks=track_names, device='cuda')
```

- Several models (cross-validation folds, replicates) go in as several members: marginalization averages them,
  attribution uses one (`[attribute] member`).
- `transform`, a function on the raw output, picks heads or reshapes an output that is not `(N, tracks, ...)`.
- To use it from the command line, put a function that returns it in a file and name it in the config:
  `predictor = "my_model.py:make_predictor"`, with `predictor_kwargs` for its arguments.

**gReLU models.** `diffgrammar.marginalize.predictor.grelu_zoo(project)` loads a trained model of the gReLU model zoo,
its tracks named by its tasks (needs the `grelu` extra). Zoo checkpoints written by older gReLU versions fail in
`grelu.resources.load_model` from gReLU 1.0 (`KeyError: 'data_params'`); `grelu_zoo` rebuilds them from their stored
settings and loads their trained weights, the same model unchanged. A model built from gReLU's pretrained classes
(`BorzoiPretrainedModel`, `EnformerPretrainedModel`) or one already loaded is wrapped directly:
`TorchEnsemble([lm.model], ['model'], all_tracks=track_names)`.

## Modules

Each module's docstring describes its step in full.

| Module | What it does | Functions you would call |
|---|---|---|
| `diffgrammar.analysis` | `Analysis`: the steps as methods, their outputs as tables and figures | see above |
| `diffgrammar.cli` | the command line, one subcommand per step | `pipeline`, `step_*` |
| `diffgrammar.config` | run configs, defaults, paths relative to the config file | `load` |
| `diffgrammar.attribute` | region selection and integrated gradients of the two conditions | `run`, `select_regions`, `integrated_gradients`, `convergence`, `Target` |
| `diffgrammar.adapters` | stored attributions as `RegionAttributions` | `make_source`, `PeakNpzSource` |
| `diffgrammar.contrast` | B − A records and their budgets | `Contrast`, `contrast_record`, `iter_records` |
| `diffgrammar.calibrate` | the `"auto"` seqlet cut and condition-track floor | `survey`, `resolve`, `quantile_interval` |
| `diffgrammar.seqlets` | seqlet calling | `call_seqlets`, `record_seqlets`, `collect_seqlets`, `SeqletCollection` |
| `diffgrammar.align` | motif alignment, correlation p-value distance, cluster consensus | `compare`, `consensus_of_clusters` |
| `diffgrammar.cluster` | clustering, consensus CWMs, merging sites across tracks | `cluster_run`, `compute_distance_matrix`, `orient_like` |
| `diffgrammar.jaspar` | JASPAR matching and subfamilies | `load_meme`, `match`, `subfamilies`, `cluster_families`, `default_meme` |
| `diffgrammar.summaries` | the report's motif tables | `motif_table`, `prevalence_ratio` |
| `diffgrammar.plotting` | logos, motif report and walkthrough figures | `plot_cluster_logos`, `plot_motif_bubbles`, `plot_cluster_report`, `plot_cooc_counts`, `plot_tracks_logos`, `plot_region_selection` |
| `diffgrammar.marginalize` | the model wrapper, designs and the prediction store | `TorchEnsemble`, `load_predictor`, `Design.from_pairs`, `Geometry.for_input`, `Store` |
| `diffgrammar.marginalize.cooperativity` | the marginalize step | `run`, `tables`, `summary`, `figures` |
| `diffgrammar.marginalize.plots` | marginalization figures | `plot_row_lines`, `plot_terms_heatmap`, `plot_row_matrices`, `plot_terms_matrix` |
| `diffgrammar.selection` | which regions a run kept and why not, whatever selected them | `region_table`, `stage_counts`, `seqlet_outcomes`, `region_values` |
| `diffgrammar.effects` | one motif's effect against another's per region | `Motif`, `pair_effects`, `add_region_values` |
| `diffgrammar.expression` | differential expression, and the genes of each region | `de_table`, `assign_genes`, `tf_members`, `motif_targets` |
| `diffgrammar.scan` | motifs found by scanning sequence with JASPAR matrices (FIMO, memesuite-lite) | `scan`, `key_matrices`, `region_hits` |
| `diffgrammar.pair_regression` | every pair of motif families against the measured fold change of every region | `run`, `fit_pairs`, `regions_table`, `sequences` |
| `diffgrammar.export` | a run as one small folder for the viewer | `run`, `select_regions` |
| `diffgrammar.view` | the viewer: its tables and figures, and the Streamlit app that lays them out | `data.motif_table`, `data.region`, `figures.region_tracks` |
| `diffgrammar.toy` | a toy model with a known grammar, and data for it | `make_predictor`, `make_data` |

## A run on attributions made elsewhere

Write them in the `peak_npz` layout (`config.md`, `[attributions]`), one npz per region with `hypothetical`
(tracks, L, 4), `sequence` (4, L), `celltypes` and a JSON `metadata` string holding at least the region's
coordinates and its set. `tutorials/decima/attribute_genes.py` is a complete example for a model with its own
environment: it imports `diffgrammar.attribute` for the region selection and integrated gradients, and writes this
layout.
