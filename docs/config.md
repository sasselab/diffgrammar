# Configuration

One TOML file describes one run. Relative paths in it are resolved against the file's own folder, so a run folder
can be moved as a whole. Every section except the inputs has defaults: write only what differs. The tutorial
configs (`tutorials/*/config.toml`) are commented examples.

A run starts in one of two ways:

- **diffgrammar computes the attributions.** An `[attribute]` section names the model, the regions and the two
  conditions. The `[attributions]` and `[contrasts]` sections then follow from it and are left out.
- **The attributions were made elsewhere.** `[attributions]` says where they are and `[contrasts]` names the two
  conditions. There is no `[attribute]` section (the Decima tutorial works this way).

A run compares two conditions by default. To analyse output tracks each on its own, without a comparison, see
[Single-track runs](#single-track-runs).

Sections, in the order the steps use them:

| Section | Step | Needed |
|---|---|---|
| [`[run]`](#run) | all | `out_dir` |
| [`[attribute]`](#attribute) | `attribute` | to compute attributions |
| [`[attributions]`, `[contrasts]`](#attributions-and-contrasts) | `seqlets` onward | with attributions made elsewhere |
| [`[seqlets]`](#seqlets) | `seqlets` | no |
| [`[cluster]`](#cluster) | `cluster` | no |
| [`[jaspar]`](#jaspar) | `families` | no |
| [`[report]`](#report) | `report`, viewer | no |
| [`[marginalize]`](#marginalize) | `marginalize` | to test motif pairs |
| [`[expression]`](#expression) | `report`, viewer | to add gene expression |
| [`[cooccurrence]`](#cooccurrence) | viewer | no |
| [`[pair_regression]`](#pair_regression) | `pair-regression` | to fit pairs against a measured differential |

`diffgrammar pipeline` runs `attribute` when there is an `[attribute]` section and its attributions are not finished,
`pair-regression` when there is a `[pair_regression]` section, and `marginalize` when there is a `[marginalize]`
section. The other steps always run.

## `[run]`

| Key | Default | Meaning |
|---|---|---|
| `out_dir` | `"results"` | The run folder. Every step writes there and appends what it did to `run.json`. |
| `name` | none | A name for the run, shown by the viewer and used for the export folder. |
| `device` | `"cuda"` | Where the model and the clustering run: `"cuda"`, `"cuda:1"` or `"cpu"`. |
| `tss_position` | none | Input position of a gene's TSS, for gene-centred models such as Decima. The viewer then places elements relative to the TSS. |

## `[attribute]`

The model, the candidate regions, the two conditions, how regions are chosen and how they are attributed.

**Model and inputs**

| Key | Default | Meaning |
|---|---|---|
| `predictor` | required | A function that returns the model wrapped as a `TorchEnsemble`: `"file.py:function"` or `"package.module:function"`. Any gReLU model-zoo model loads with `"diffgrammar.marginalize.predictor:grelu_zoo"`. |
| `predictor_kwargs` | `{}` | Arguments of that function, for example `{ project = "binary_atac_cell_lines" }`. |
| `member` | `0` | Which member of an ensemble is attributed (marginalization averages all members). |
| `regions` | required | Candidate regions: a CSV with `chrom`, `start`, `end`, optionally `summit`, and optionally a measured value per model track in a column named like the track. |
| `genome` | required | FASTA of the genome, with its `.fai` index. |
| `seq_len` | required | The model's input length. Each region is centred in it (on `summit` when given). |

**The two conditions**

| Key | Default | Meaning |
|---|---|---|
| `a`, `b` | required | The model output tracks of condition A and of condition B. Several tracks are averaged. |
| `a_prefixes`, `b_prefixes` | | Instead of `a` and `b`: every track whose name starts with one of these. |
| `label_a`, `label_b` | `"A"`, `"B"` | Names of the conditions in tables and figures. Kept regions are named `<label>_high`. |
| `transform` | `"pow2m1"` | Maps the model output back to signal before it is attributed: `"sigmoid"` for logits, `"pow2m1"` for log2(x + 1) coverage, `"exp"` for natural-log outputs, `"identity"` for none. |
| `bins` | all | `[lo, hi]`: the output bins summed into each condition's signal, for models with binned output. |

**Which regions are attributed**

| Key | Default | Meaning |
|---|---|---|
| `holdout_chroms` | none | Chromosomes the model did not train on. Only regions there are candidates; without it every chromosome is, and the step warns. |
| `lfc` | `1.0` | Least measured log2 fold change, log2((B + pseudocount) / (A + pseudocount)), in size. |
| `pseudocount` | `1.0` | Added to both measured values in that fold change. |
| `fdr` | `0.05` | With two or more tracks per condition: the measured difference must be consistent across them (Welch's t-test, BH q at most this). |
| `min_signal` | `0.0` | The favoured condition's measured signal must reach this. |
| `min_pred_frac` | `0.4` | The model must predict the difference in the measured direction and at least this share of its size. |
| `n_max` | none | At most this many regions per class, drawn at random (`seed`). |

Without measured columns, regions are chosen on the predicted difference alone.

**Integrated gradients**

| Key | Default | Meaning |
|---|---|---|
| `n_steps` | `200` | Integration steps. The number that converges depends on the model; every run checks it (below). |
| `check_regions` | `32` | Regions on which `n_steps` is compared with twice as many steps. |
| `check_tolerance` | `0.03` | Warn when that comparison differs by more than this (median relative L1). |
| `batch_regions` | `8` | Regions per batch. Lower it when the GPU runs out of memory. |
| `chunk` | `50` | Integration steps per forward pass. |
| `seed` | `0` | For the convergence regions and `n_max`. |
| `out_dir` | `<out_dir>/attributions` | Where the attributions are written. Keeping them outside `results/` lets a rerun of the rest keep them. |
| `group` | `"heldout"` | Name of the folder level the region files are written under. |

## Single-track runs

Each listed track analysed on its own: what the model uses for that output, with no second condition. In
`[attribute]`, `tracks` replaces `a`, `b` and their labels:

```toml
[attribute]
tracks = ["HepG2", "K562"]     # each its own run
min_signal = 0.5               # the track's measured signal at least this, where the region table has it
min_pred = 0.5                 # and its predicted signal at least this
n_max = 2000                   # optional: at most this many regions per track, drawn at random
```

| Key | Default | Meaning |
|---|---|---|
| `tracks` | | The model tracks to analyse, each in its own run. |
| `min_signal` | `0.0` | A region is kept when the track's measured signal, its column in the region table, is at least this. |
| `min_pred` | `0.0` | The model's predicted signal of the track must also reach this. Without measured values it decides alone. |
| `n_max` | none | At most this many kept regions per track, drawn at random. |

`lfc`, `fdr`, `pseudocount` and `min_pred_frac` belong to comparisons and are not used. Everything else in the config
applies to every track: the integrated gradients settings, `[seqlets]`, `[cluster]`, `[report]` and `[marginalize]`.

Each track becomes a complete run in `<out_dir>/<track>`, with its kept regions as the set `<track>_active` and its own
`config.toml` written there. Its attributions go to `<attribute out_dir>/<track>`. The tracks share one marginalization
store, `<out_dir>/marginalize/store`, since it holds every model track's predictions, so a second track computes
nothing new. Every command runs once per track, or on one with `--track`:

```bash
diffgrammar pipeline config.toml                 # every track
diffgrammar pipeline config.toml --track HepG2   # one
diffgrammar view config.toml --track HepG2       # same as: diffgrammar view results/HepG2/config.toml
```

Two examples: `tutorials/toy/single_tracks.ipynb` on the toy, and `tutorials/hepg2_vs_k562/single_tracks.ipynb` on a
public gReLU model, next to the comparison of the same cell lines.

In a single-track run, seqlets are called on the track's own attribution, the cut is calibrated on it, and a
seqlet's sign says whether the motif raises (+1) or lowers (−1) the track. With attributions made elsewhere, a contrast
with `b` and no `a` is such a run:

```toml
[contrasts.HepG2]
b = ["HepG2"]
label_b = "HepG2"
```

## `[attributions]` and `[contrasts]`

For attributions made outside diffgrammar. They are read through an adapter. The one adapter, `peak_npz`, reads one
`.npz` per region in the layout `diffgrammar attribute` writes: `hypothetical` (tracks, L, 4), `sequence` (4, L),
`celltypes` (the track names) and a JSON `metadata` string with the region and its set. Convert other attributions
to it, or write an adapter (`diffgrammar.adapters`).

| `[attributions]` key | Default | Meaning |
|---|---|---|
| `adapter` | `"peak_npz"` | The reader. |
| `root` | required | Folder of the files. |
| `pattern` | `"*/peaks/*.npz"` | Glob of the files under `root`. |
| `set_field` | `"class"` | The metadata field that names a region's set (`lung_high`, `heart_high`). |
| `sets` | all | Only these sets. |
| `tracks` | from the files | The track names, when the files do not carry them. |

`[contrasts.<name>]`, one per comparison (several are allowed, one per assay for example):

| Key | Meaning |
|---|---|
| `a`, `b` (or `a_prefixes`, `b_prefixes`) | The attribution tracks of condition A and B. |
| `label_a`, `label_b` | Their names. |

Attributions that arrive without diffgrammar's region selection may include regions with no signal. Leave those out
with `[seqlets] min_budget` (next section).

## `[seqlets]`

A seqlet is a short run of bases that carries a large share of a region's prediction. Seqlets are called on three
tracks per region and contrast: each condition's attribution (`a`, `b`) and their difference (`diff`). A position
belongs to a seqlet when its contribution is above `pct` times the region's budget, the total its contributions add
up to. `docs/methods.md` explains the calibration.

| Key | Default | Meaning |
|---|---|---|
| `pct` | `"auto"` | The cut as a share of each region's budget. `"auto"` calibrates it on the run: the largest share at which `coverage` of the regions still have a position above the cut on the difference. A number fixes it. |
| `coverage` | `0.95` | The share of regions that `"auto"` keeps above the cut. |
| `min_track_budget` | `"auto"` | A region's weaker condition track is called on only when its budget reaches this. `"auto"`: the `floor_percentile`-th percentile of the regions' stronger condition budget. The stronger track and `diff` are always called on. |
| `floor_percentile` | `5` | The percentile behind `min_track_budget = "auto"`. |
| `min_track_budget_frac` | `0.0` | The same gate as a share of the region's stronger condition budget (0 = off). |
| `min_budget` | `0.0` | Leave out regions whose stronger condition budget is below this (0 = off). For attributions made elsewhere, which were not selected for signal. |
| `tracks` | `["a", "b", "diff"]` | The tracks called on. |
| `budget` | `"auto"` | What the budget is: `"completeness"`, the sum of the track's own contributions; `"stored"`, a budget stored in each file's metadata; `"auto"`, stored where present, else completeness. |
| `max_gap` | `1` | Positions below the cut a seqlet may bridge. |
| `min_size` | `4` | Shortest seqlet, in bp. |
| `max_len` | `30` | Longer runs are split at their deepest internal valley. |
| `split_frac` | `0.3` | A valley is a position below this share of the run's peak. |
| `max_per_record` | `20` | At most this many seqlets per region and track, strongest first. |
| `polarity` | `true` | Flip the sign of a seqlet that represses in both conditions, so `sign = +1` always means "stronger in B". |

The numbers behind `"auto"`, with 95% intervals, are written to `<out_dir>/seqlet_settings.json` and printed by the
step. A `--max-regions` quick check calibrates on its own regions only.

## `[cluster]`

| Key | Default | Meaning |
|---|---|---|
| `merge` | `true` | Merge the seqlets that one site gave on several tracks (overlap at least 30% of the shorter) before clustering, so each site gets one label. |
| `merge_mode` | `"signed"` | How merged CWMs combine: `"signed"` mean, or `"absolute"` for sites that activate on one track and repress on another. |
| `cwm` | `"contribution"` | Cluster on contributions (attribution times sequence) or on `"hypothetical"` attributions. |
| `distance_threshold` | `0.05` | Complete-linkage cut on the correlation p-value distance. |
| `min_cluster_size` | `3` | Smaller clusters get no consensus. |
| `n_subsample` | `20000` | Larger runs cluster this many seqlets and assign the rest to the nearest consensus. |
| `seed` | `42` | For the subsample. |

## `[jaspar]`

| Key | Default | Meaning |
|---|---|---|
| `meme` | JASPAR 2024 CORE vertebrates, non-redundant | The motif database, in MEME format. The default is downloaded once into `~/.cache/diffgrammar/jaspar` (`$DIFFGRAMMAR_CACHE` moves it). |
| `cache_dir` | the folder of `meme` | Where the matrix annotations (fetched from the JASPAR API once) and distances are cached. |
| `top_n` | `5` | Best matches kept per cluster. |
| `group_level` | `"family"` | The JASPAR annotation that groups matrices: `"family"` or `"class"`. |
| `linkage`, `p_cutoff` | `"complete"`, `0.05` | How each family is split into subfamilies: clustering of its matrices at this cut. |

## `[report]`

| Key | Default | Meaning |
|---|---|---|
| `sets` | all, sorted | The region sets shown, in order: class A first, then class B. |
| `set_labels` | the set names | Display names, `{ K562_high = "K562-high" }`. |
| `color_a`, `color_b` | green, orange | The colours of the two conditions. |
| `level` | `"subfamily"` | The motif level of the bubble figure: `"subfamily"`, `"group"` (JASPAR family) or `"cluster"`. |
| `denominator` | `"attributed"` | Prevalence is a share of every attributed region (`"attributed"`) or of the regions with a seqlet (`"with_seqlet"`). |
| `min_cluster_size` | `30` | Clusters with fewer seqlets are left out of the figures. |
| `top_n` | `20` | Motifs per set in the bubble figure. |
| `n_logos`, `n_clusters` | `24`, `26` | Logos in `cluster_logos`, clusters in `cluster_report`. |
| `color_by` | `"none"` | Colour the bubbles by the median signed effect (`"effect"`) or not. |
| `value_units` | `{}` | Units for colour bar labels, column to unit. |

`[[report.effect_pairs]]` adds a figure of one motif's effect against another's, one point per region, written as
`report/effects_<name>.{csv,png,pdf}`. Repeat the table for more pairs.

| Key | Meaning |
|---|---|
| `name` | File name of the figure. |
| `x`, `y` | The two motifs: `{ label = "FOXA", tfs = ["FOXA1", "FOXA2"] }`, or by `clusters`, `subfamilies`, `families`, or IUPAC `patterns = { strong = "GTAAACA" }`. Patterns find every match in the input, also sites too weak to be seqlets. |
| `contrast`, `sets` | Default: the first contrast and the report's sets. |
| `color_by` | One row of panels per entry: `x_variant`, `y_variant`, `set_name`, `dist`, `sum`, `budget`, or a region-table column as `"column|contrast"`. |
| `value` | `"diff"` (default), or one condition, `"a"` or `"b"`. |
| `max_dist` | Take the strongest pair within this many bp instead of each motif's strongest site. |

## `[marginalize]`

Each pair is inserted into fixed backgrounds, and each motif alone at the position it holds in the pair:
cooperativity = both − anchor alone − partner alone + background, per condition. `docs/methods.md` has the details.

| Key | Default | Meaning |
|---|---|---|
| `pairs` | required | `[["HNF4A", "FOXA2"], ...]`, as `[anchor, partner]`, names from `motifs`. |
| `motifs` | required | Name to IUPAC sequence. Degenerate positions are filled identically in a pair and its singles. |
| `scans` | `["line"]` | `"line"`: the partner at every spacing after the anchor, the pair centred. `"heatmap"`: anchor left and partner right of the centre, moved independently. |
| `prediction_space` | `"identity"` | The model's output space: `"logit"`, `"log2p1"`, `"log1p"` or `"identity"`. |
| `real_space` | `false` | Read cooperativity in signal space (undo the output transform) instead of the output space. |
| `bins` | all | `[lo, hi]`: the output bins summed. |
| `heatmap_sigma` | `1` | Smoothing of the heatmaps, in offset steps (0 for none). |
| `backgrounds` | `{ n_genome = 100 }` | `n_genome` dinucleotide-shuffled genome windows; `n_random` random sequences; `regions` (CSV of chrom, center) to shuffle instead; `chroms`, `exclude_beds`, `seed`. |
| `geometry` | from `seq_len` | `window`, `spacings`, `offsets` of the scans. By default the window is the input up to 512 bp, spacings 0 to half of it, offsets 0 to a quarter. |
| `predictor`, `predictor_kwargs`, `genome`, `seq_len`, `a`, `b`, `label_a`, `label_b` | from `[attribute]` | Set them here for a run without `[attribute]`. |
| `store` | `<out_dir>/marginalize/store` | The predictions. A store is only appended to: new pairs compute only their own experiments. |
| `design` | none | A design file instead of `pairs` and `motifs`. |
| `seed` | `42` | For degenerate positions. |

## `[expression]`

Adds differential expression of the genes near each motif's regions: a column of the motif's candidate TFs' fold
change (those with padj < 0.05 named), `report/motif_targets`, and gene colouring in the viewer.

| Key | Default | Meaning |
|---|---|---|
| `deseq2` | required | A delimited table with a gene column, `log2FoldChange`, `padj`, `baseMean`. |
| `columns` | | Renames those columns, `{ gene = "GeneID" }`. |
| `direction` | `"b_over_a"` | Set `"a_over_b"` when the table's fold change runs the other way. |
| `assign` | | How a region gets its genes: `"table"`, `"closest"` or `"contacts"`. |
| `assignments`, `assignment_columns`, `assignment_filter` | | `assign = "table"`: one row per link, by interval (`chrom`, `start`, `end`) overlapping the region or by region `coord`; renamed columns; rows to keep, `{ class = "promoter" }`. |
| `genes`, `gene_columns`, `max_distance` | | `assign = "closest"` and `"contacts"`: TSS positions, a GTF or a table of `chrom`, `tss`, `gene`; the nearest TSS within `max_distance` bp. |
| `contacts`, `contact_columns`, `contact_min`, `contact_max`, `anchor_padding`, `fallback` | | `assign = "contacts"`: a loop list (BEDPE, or HiCCUPS columns). A region takes the genes whose TSS lies in the other anchor of a contact overlapping it. `fallback = "closest"` for regions no contact reaches. |

## `[cooccurrence]`

Read by the viewer's Co-occurrence page. `docs/methods.md` describes the tests.

| Key | Default | Meaning |
|---|---|---|
| `min_expected` | `1.0` | A pair is tested in a class when it is expected in at least this many regions. |
| `alpha` | `0.05` | FDR level of the two-stage correction. |
| `max_permutations` | `1000000` | Upper limit of permutations per pair. |
| `seed` | `0` | For the permutations. |
| `diff_min_expected` | `5.0` | Comparison of two classes: every cell of both 2×2 tables must be expected to hold this many regions. |
| `counts_min_regions` | `50` | The count tables show motifs in at least this many regions of one class. |
| `scan_threshold` | `0.0001` | Motifs by scanning: FIMO p-value cut. |
| `scan_window` | the whole input | Motifs by scanning: the central window scanned, in bp. |

## `[pair_regression]`

Every pair of motif families against a measured fold change over all regions of a table, differential or not.

| Key | Default | Meaning |
|---|---|---|
| `regions` | required | Table of regions with a measured log2 fold change. |
| `columns` | `{ coord = "coord", log2fc = "log2fc" }` | Column names; add `lfcse` for standard errors. |
| `standard_errors`, `on` | | A separate table of standard errors, joined on column `on`. |
| `exclude` | | Rows to drop, `{ stage = ["Insufficient signal"] }`. |
| `genome` | from `[attribute]` | For the sequences. |
| `sources` | `["scan", "seqlets"]` | Where a region's motifs come from: scanning its sequence, or the run's seqlets. |
| `threshold`, `window` | `1e-4`, median interval | Scanning p-value and window. |
| `min_present`, `min_both` | `50`, `30` | Regions a family, and a pair, must be present in. |
| `close` | `16` | A pair is "close" when its nearest sites are at most this many bp apart. |
| `block` | `1000000` | Genome block size for clustered standard errors. |
| `gc` | `"linear"` | GC covariate: `"linear"` or `"deciles"`. |
| `alpha`, `direction` | `0.05`, `"b_over_a"` | FDR level; direction of the fold change. |
