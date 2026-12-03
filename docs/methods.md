# Methods

What each step computes and why. The settings named here are described in `config.md`.

![diffgrammar next to TF-MoDISco, stage by stage: input, threshold, seqlet extent, sign and orientation, similarity and clustering, scale, naming](methods_vs_tfmodisco.svg)

The figure sets the seqlet and cluster steps next to TF-MoDISco at every stage. It is drawn by `make_methods_figure.py`.

## One direction

Every comparison of the two conditions runs the contrast's way, B against A: contributions and effects as B − A,
fold changes and prevalence ratios as B over A, pair-regression terms as B over A. Positive values take B's colour.
Of two region classes, B is the one named after `label_b` (`HepG2_high`), else the one not named after `label_a`,
else the second of `[report] sets`.

## Regions

The `attribute` step chooses regions the model separates between the two conditions, from a table of candidates:

- only on chromosomes the model did not train on (`holdout_chroms`);
- with a measured log2 fold change of at least `lfc`, consistent across a condition's tracks when it has two or more
  (Welch's t-test, BH);
- with the favoured condition's measured signal at least `min_signal`;
- with a predicted difference of the measured sign and at least `min_pred_frac` of its size, so the attributions
  explain a difference the model gets right.

Without measured values the predicted difference alone decides. A kept region is `<label>_high` for the condition it
favours.

## Attributions

Each condition's target is the model's signal summed over the readout bins and averaged over the condition's tracks,
after `transform` undoes the output transform. Integrated gradients run from a uniform 0.25 reference with captum's
trapezoid weights and raw gradients (`multiply_by_inputs=False`), giving the same numbers as captum's
`IntegratedGradients`. The mean over the four bases is subtracted at each position: these are hypothetical
attributions, every base scored. One pass serves both conditions.

How many integration steps converge depends on the model. 100 were enough for a Borzoi coverage model; the 200 bp
Enformer-trunk classifier of the HepG2 tutorial needs 2,000. Every run therefore compares `n_steps` with twice as many
on a few regions, records the difference in `attributions/config.json` and warns above 3%.

## Contrast and budget

The contrast is B − A. Integrated gradients is linear in its target, so the contrast attribution is the difference
of the two condition attributions, and its contributions (attribution times the one-hot sequence) add up to the
predicted difference between the input and the reference. That sum is the region's budget. Each condition track has
its own budget, its predicted signal.

## Seqlets

A position belongs to a seqlet when its contribution exceeds `pct` times its track's budget. Runs of such positions
become seqlets after bridging gaps of up to `max_gap`, splitting where the sign flips, and splitting runs longer than
`max_len` at their deepest valley.

**Three tracks.** Seqlets are called on each condition's own attribution (`a`, `b`) and on their difference (`diff`).
A motif active in both conditions and equal between them is found on the condition tracks only. A motif that acts
differently is found on `diff`.

**A calibrated cut.** With `pct = "auto"` the share is derived from the run: the largest at which `coverage` (95%) of
the regions still have a position above the cut on the difference. A flat differential, such as a 524 kb gene window,
gets a smaller share than a peaked one, so the setting carries over between models and input lengths. The share is
one for every set of a run, so the sets are compared at one cut. A position above the cut is the precondition for a
seqlet, not a seqlet, so somewhat fewer regions end up with one.

**A floor for weak tracks.** A condition track with almost no signal has a near-zero cut and yields noise. With
`min_track_budget = "auto"` the weaker condition of a region is called on only where its budget reaches the 5th
percentile of the regions' stronger condition budget, that is, where it alone would have qualified the region as one
with signal. The stronger condition and `diff` are always called on.

Both numbers are written to `seqlet_settings.json` with distribution-free 95% intervals. A small run's quantile rests
on few regions (200 regions at 95% coverage put the cut on the 10 flattest), and the step says so. Attributions that
arrive from elsewhere were not selected for signal: leave out the dead regions with `min_budget` first, or they pull
the floor down.

**Polarity.** A seqlet whose contribution averaged over both conditions is negative represses in both. Its sign is
flipped, so `sign = +1` always means "the motif's effect is stronger in B". Otherwise a repressor stronger in A
(A −4, B −1, so B − A = +3) would read as acting in B. The same rule orients every other difference of contributions
in the figures and the viewer. The plain B − A stays in the stored contributions, which add up to the predicted
change.

## Clusters

The seqlets that one site gave on several tracks (overlap of at least 30% of the shorter) are merged into one site,
whose CWM is their signed mean. Sites are clustered on their contributions: complete linkage on the correlation
p-value at the best alignment, reverse complement allowed, cut at `distance_threshold`. Large runs cluster a
subsample and assign the rest to the nearest consensus. Every per-track seqlet takes its site's label.

Downstream only the differential sites count: the report, the viewer, the effects and the pair regression read the
sites with a `diff` seqlet. A site the condition tracks alone found is equal in both conditions (`n_equal` in
`cluster_summary.csv`). It shapes the motifs and is left out of every comparison.

**The distance.** Two matrices are compared at every offset where they overlap by at least 4 positions, on both
strands. At each offset both are laid in one window, zero where a matrix does not reach, and the Pearson correlation
r of the two windows is taken. The best offset and strand are kept, and the distance is the two-sided p-value of r
(`diffgrammar.align`). This is the distance of drg_tools (A. Sasse), reimplemented.

## Families

Clusters are matched to JASPAR on their hypothetical consensus, which like a centred PWM scores every base. JASPAR
families can be broad, so each family's matrices are split into subfamilies by complete-linkage clustering of their
pairwise distances at the seqlet-clustering cut. A cluster takes the family and subfamily of its best matching matrix,
matched by matrix ID.

## Report

Prevalence is the share of a set's regions carrying the motif, over every attributed region (`denominator =
"attributed"`). Bubbles are grey by default: when regions were selected on the predicted contrast, the signed effect
of a class's seqlets follows the class by construction. A ratio column, log2 prevalence of class B over class A,
compares the classes instead. `cluster_report` gives one row per cluster: its logo, then per region class its seqlets
stronger in each condition and each condition's own contribution at them.

## Marginalization

Each pair is inserted into fixed backgrounds (by default 100 dinucleotide-shuffled genome windows), together with
each motif alone at the position it holds in the pair, and

    cooperativity = both motifs − anchor alone − partner alone + background

per condition, averaged over its tracks. 0 is additive. B − A is taken within each background, so its standard error
is paired. The `line` scan puts the pair at every spacing, centred; the `heatmap` scan moves the anchor left and the
partner right of the centre independently. Degenerate positions are filled identically in a pair and its singles. A
store is only appended to: a new pair computes only its own experiments, and a motif whose sequence changed is
recomputed.

## Co-occurrence

The viewer's Co-occurrence page asks which motifs the model uses together.

**Within a class.** How often two motifs share a region, against a shuffle of the motif labels among the seqlets of
regions with the same number of seqlets, so each motif keeps how often it sits alone. The expected count is exact
under that shuffle. A pair is tested when it is expected in at least `min_expected` regions; rarer pairs are shown as
not tested and cost the others no correction (independent filtering). p is a two-sided permutation p-value from the
same shuffle, stopped early once enough draws are as extreme (Besag and Clifford 1991). The correction is two-stage:
first, for each motif, whether its partners together depart from chance (Simes, BH over the motifs); then, within
the motifs that pass, each partner (BH at the level the first stage leaves; Benjamini and Bogomolov 2014).

**Between the two classes.** Does a pair co-occur more in one class than in the other? Each class's regions make a
2×2 table per pair (both motifs, one only, the other only, neither), and the two odds ratios (0.5 added to every cell)
are compared by Woolf's test, BH over the pairs compared. Only pairs whose every cell is expected, from the margins,
to hold at least `diff_min_expected` regions in both classes are compared. One caveat matters: regions with more
seqlets hold more pairs, so two classes that differ in region complexity differ in their odds ratios without any
pairing. On simulated runs without pairing, 42 to 56% of the pairs compared had p < 0.05 where the classes differed
in complexity, and 4 to 5% where they matched.

**Motifs by scanning.** The motifs of a region can also come from scanning its sequence with the JASPAR matrices that
best match each family (FIMO via memesuite-lite, both strands, p < `scan_threshold`). Seqlets say which sites the
model uses; a scan says which sites the sequence has, and also covers regions without attributions.

## Single-track runs

Without a comparison, a run explains one model track on its own. Regions are kept where the track's measured signal
reaches `min_signal` and its predicted signal `min_pred`. Each kept region is attributed for that track alone: its
contributions add up to the predicted signal over the reference, which is the budget. Seqlets are called on that one
attribution at a cut calibrated as in a comparison, the share of the budget at which 95% of the regions keep a
position above it. There is no weaker condition to filter and no polarity to correct: a seqlet's sign is that of its
own contribution, +1 where the motif raises the track and −1 where it lowers it. Clustering, JASPAR families, the
report and the marginalization are those of a comparison, read for one track. A motif that a comparison cancels
because it acts alike in both conditions, such as the E-box of the toy, is part of each track's own grammar here.

## Pairs against a measured differential

Co-occurrence between two classes cannot say which pairs act together: the classes are chosen by the differential the
motifs cause, so two motifs that each nearly decide a class cannot show more of it together. The `pair-regression`
step asks it of every region with a measured fold change instead, differential or not. The log2 fold change is fitted
on every motif family's presence, the motif count and GC, plus one pair's co-presence at a time, and again with the
pair split into close and far. Fits are weighted by the fold changes' standard errors plus the variance between
regions, with errors clustered by 1 Mb of genome and BH over the pairs. A second pass refits each pair with the pairs
that passed the first, since a pair that shares a motif with a strong one picks up a little of its effect.
