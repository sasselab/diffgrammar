# The viewer

`diffgrammar view` opens a finished run in the browser. It reads the files the steps wrote, so it needs no GPU and no
model, and it runs on a laptop as well as on the server that made the run.

## Opening a run

In the folder that holds the run's `config.toml`:

```bash
diffgrammar view                      # or: diffgrammar view path/to/config.toml --port 8600
```

It prints the address to open and takes the first free port from 8501, so several runs can be open at once. It
listens on localhost only, as it has no login. On a server, VS Code forwards the port by itself; otherwise forward it
with `ssh -L 8501:localhost:8501 <server>`. Ctrl+C stops it. After re-running a step, restart it.

The viewer needs the `view` extra (`pip install -e ".[view]"`; `environment.yml` includes it) and the outputs of
`seqlets`, `cluster` and `families`. The `report` step is not needed.

A single-track run opens the same way, one track at a time: `diffgrammar view config.toml --track HepG2`, or the
config written in its run folder. Its pages show the track alone: seqlets that lower or raise it in place of the two
conditions, and no comparison between classes.

A bar across the top names the run and its contrast and switches between the pages. The page is part of the address
(`?page=Families`), so a page can be bookmarked or sent.

## Pages

### Summary

![Summary page: regions and seqlets per set, and the report's two motif figures side by side](images/viewer_summary.png)

The regions and seqlets of each set, then the report's two motif figures side by side: each cluster's seqlets stronger
in each condition with each condition's contribution at them, and each motif's share of each set's regions with the
log2 ratio of the two classes. Folded away below: how the regions were selected and the seqlet cut of each set.

### Families

![Families page: motif families with their regions per class, and the cluster figure of the selected family](images/viewer_families.png)

The clusters grouped by subfamily, family or best JASPAR match, most regions first, with their regions per class and
the ratio of the two classes. A row opens the cluster figure of its clusters; hover for the numbers. Clicking a
cluster shows its consensus aligned to its JASPAR matches and a map of the regions that carry it. Clicking a region
opens its tracks below, zoomable like a genome browser: each base's contribution in both conditions and their
difference, as bars and then as letters, the seqlets marked. "Show data", top right of the list, gives it as a table
to download.

### Co-occurrence

![Co-occurrence page: per class, a heatmap of the regions carrying both motifs, marked where a pair is more or less often together than chance](images/viewer_cooccurrence.png)

Which motifs the model uses together. Choose the motif level (subfamily or cluster), where the motifs come from
(seqlets, or a scan of the sequence with JASPAR matrices) and how many regions a motif needs. Per class, a heatmap of
the regions carrying both motifs, each motif's regions as bars above, families as colour strips, with dots and rings
where a pair is more or less often together than chance. Below, the two classes compared on the same tables: the
difference in log2 odds ratio, outlined where it is significant. The tests are described in `methods.md`. The first
view of a large run spends seconds to minutes on permutations; later views read them back.

### Pair effects

![Pair effects page: a pair's cooperativity against spacing in each condition and their difference, and the predictions it is built from](images/viewer_pair_effects.png)

Shown when the run has `marginalize` or `pair-regression` outputs. With `marginalize`: choose a pair by its two
motifs to see its cooperativity, and the predictions it is built from (both motifs, each alone, the additive
expectation, the background), against spacing and over both offsets, per condition. With `pair-regression`: the pairs
that change the measured differential, and their volcano plot.

### Effects

![Effects page: one motif's effect against another's, one point per region](images/viewer_effects.png)

One motif's effect against another's, one point per region, coloured by motif variant, region set, or a measured or
predicted value. Clicking a point opens the region.

## Sharing a run

A run is large, the attributions above all, and its config points at files on your machine. `diffgrammar export`
writes a folder that opens anywhere:

```bash
diffgrammar export config.toml        # writes export_<run name>/ beside the config
```

It holds the tables of every step, the JASPAR matrices, the marginalization tables, a config with relative paths, and
the attributions of a sample of regions: for each region set, the 5 motifs found in most of its regions
(`--n-motifs`) and for each the 20 regions carrying it with the largest predicted difference (`--n-regions`). Other
regions open without tracks. Whoever receives it installs diffgrammar with the `view` extra (a CPU build of torch is
enough), unzips the folder and runs `diffgrammar view` inside it.

## What the viewer writes

It only reads the run, with three exceptions, all inside the run folder: co-occurrence permutations are cached in
`view_cache/`, a cluster-level scan saves each cluster's base frequencies in `cluster_consensus/`, and a run clustered
on hypothetical CWMs gets its contribution logos saved on first use.

## Screenshots on this page

`screenshots.py` takes them from a running viewer, with Playwright. On a machine with a browser (a laptop with the
port forwarded is enough):

```bash
pip install playwright && playwright install chromium
python docs/screenshots.py http://localhost:8501     # writes docs/images/viewer_*.png
```
