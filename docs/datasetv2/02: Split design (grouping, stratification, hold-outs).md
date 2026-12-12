# 02: Split design (grouping, stratification, hold-outs)

Status: thread started 2026-11-20, carrying the DEFF/capping method and the observer findings over from 01.

## Principle
Each split makes a claim. Decide the claims first, then the mechanics.

| split | claim |
|---|---|
| random per observation | same distribution (inflated by leakage; don't use) |
| ecoregion hold-out (`test_geo`) | new places and climates |
| species/genus hold-out (`test_taxon`) | new taxa, so phenology isn't memorized per species |
| time hold-out (optional) | future observations |

## Layout (2 x 2)
| | seen region | unseen region |
|---|---|---|
| seen species | train / val / test | `test_geo` |
| unseen species | `test_taxon` | corner (skip or hardest exam) |

Train only uses seen species x seen regions. Challenge sets are never used for tuning.


## Rho calcul
$k$ = number of observers

$m_i$ number of observation by observer $i$

$\bar{p_i}$ = observers $i$ positive rate

$\bar{p}$ = overall positive rate

$N$ = total observations




## Carve order
1. Apply eligibility rules (see 01).
2. Choose held-out ecoregions and species; carve them first.
3. Observers who span held-out and other regions go on the held-out side (my decision). Measure how many training observations that removes.
4. Within the seen x seen remainder, assign whole observer groups to train/val/test: stratified-group split, label-combination key.
5. Subsample (caps per observer / species) after assignment, never before, so sampling can't leak across splits.
6. Write the manifest (parquet) with a `split` column and freeze it.

## Stratification
- Stratify on few axes: the 8 label combinations as one key (merge the tiny 011 cell). Groups are indivisible, so ratios are only approximately balanced.
- Monitor, don't force: one day-of-year histogram per split (overall, not per species), region mix, species-frequency bucket.
- sklearn mapping: `StratifiedGroupKFold` with the label-combo key as `y` and observer as `groups`. Multi-label has no native group-aware version, hence the combo key.
- Held-out challenge sets keep their natural prevalence. Enforce a minimum number of positives per class, not matching balance. `pr_norm_excess` is already prevalence-normalized.

## Ecoregions
- Prefer ecoregions over state lines (climatic, so the phenology shift is real). Needs a polygon lookup from lat/lon.
- Buffer: drop observations within some distance of a held-out boundary; spatial autocorrelation doesn't stop at the line.
- Use 2-3 held-out ecoregions at different climate distances from train, so I can see a distance-decay curve. One ecoregion is an anecdote.

## Held-out species
- Don't hand-pick. Stratify species by family/genus and label profile, sample randomly within strata, require enough positives.
- Decision to make: hold out species within known genera (easier) or whole genera/families (stricter, since congeners look alike).
- Caveat: "unseen" only applies to my heads. The backbones have likely seen these species (BioCLIP especially).

## Observer leakage: test it
- It's plausible, not certain. Leaks come from nuisance correlations (same plant revisited, same background/camera, one observer's annotation habits).
- Experiment: train once with a random split and once with an observer-disjoint split on the same data. The score gap is the leak.

## Manifest and tests (reproducibility)
- Record the GBIF download key; filters and split assignment as code; manifest versioned.
- Tests: no observer or observation in two splits; rerunning gives an identical manifest; every eval cell meets its minimum positives.

## Interaction with compute (see 06)
- The train subset is chosen to be small for cost. Use grouping and stratification to make it a better small set: cap per observer, cap images per observation (3-4), and keep label combinations, ecoregions and seasons spread out. Mild rebalancing (keep all budding, subsample flowering-only) is fine because thresholds come from natural-prevalence val.
- Test it: random vs structured subset at equal size, on cached features.
- Only val needs a cache. Test and challenge sets are evaluated once at the end with a full forward pass and identical preprocessing.
- The cache index should be keyed by manifest version, so any reassignment invalidates it.

## Open questions
- Which ecoregion system and level; how many; buffer distance.
- Genus-level vs species-level taxon hold-out.
- Time-based hold-out: yes or no?
- Cost of moving cross-region observers (count).
- Per-observer cap for eval sets: DEFF/capping method is the unequal-cluster-size version (see 01). The provisional cap=44 needs revisiting with real post-split numbers.
- Policy for prolific observers who land on the eval side: force them into train, or sub-cap their observations? Unresolved.
- 011 combination: merge into a neighbor for stratification? (handed over from 01)
- leakage-quantification run as a post-hoc diagnostic to do once training is underway,- it's reporting-only, not gating,
## To-do / tests
- [ ] Pick ecoregion dataset and do the spatial join.
- [ ] Count observers spanning regions; quantify cost.
- [ ] Choose species hold-out strategy.
- [ ] Implement grouped, stratified assignment; write manifest; add tests.
- [ ] Run the random vs observer-disjoint leakage experiment.
- [ ] Produce the pre-split feasibility crosstab (counts per split x label x region x species bucket) and the post-split acceptance version.
- [ ] Compare a random train subset against a structured one (observer cap, image cap, balance) at equal size.
- [ ] Decide the per-observer cap and images-per-observation cap for train (with 01 and 06).
- [ ] Measure rho on the real splits, recompute the DEFF, and set the per-observer cap for eval sets (provisional 44).
- [ ] Decide the force-to-train vs sub-cap policy for prolific observers on the eval side.

## Starter prompt for a new chat
Work through 02-split-design.md with me, grill-me style.

Start with which claims I want each split to make, then the ecoregion choice.

Context carried from 01: observer counts are heavily right-skewed. A pool-wide
simulation found that a per-observer cap of ~44 brings DEFF from ~103 down to
~1.98 (using rho=0.05, still an unmeasured placeholder). This number is
provisional, not final — it was computed on the whole pool, not on whoever
actually ends up on the eval side after grouping, and the pool itself is
about to change (species>300 rule removed, moved to 03 — see below).

Open question to add: splits already group whole observers to one
side (geographic/ecoregion hold-out, observer-in-held-out-region goes to the
held-out side). When a prolific observer lands on the eval side under those
grouping rules, should they be forced onto train instead, or sub-capped
within eval? Once that policy is set, the next step is simulating the
resulting eval-side observer distribution and recomputing DEFF against the
real numbers, not the pool-wide estimate.

Also carried from 01: the observations-per-species>300 rule has been removed
as a pool-wide eligibility filter (it was overkill — solving a narrow
within-species-support need for the 03 species-isolation diagnostic by
restricting the entire pool). This changes candidate pool composition, so
any observer-distribution numbers from 01 need re-running once the new pool
is in place.
