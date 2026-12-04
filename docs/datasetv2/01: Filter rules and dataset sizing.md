# 01: Filter rules and dataset sizing

## Where things stand
Eligibility rules so far (all records are iNat):

| rule | status | open point |
|---|---|---|
| hasCoordinates | in | none |
| coordinate uncertainty | raised from 30 m to 5 km (still rejected ~640k) | what scale do I need coordinates at? Blocking at 10-100 km makes a 5 km tolerance fine |
| taxonRank = species | in | none |
| photos per observation | cap raised to 32 (rejected 194) | exclude vs sample down to `max_images`? Excluding biases toward casual observers |
| required keys (observer, date, license) | present | confirm observer key choice |

Removed from this table: `observations per species > 300`. Moved to 03: it was solving within-species support for the species-isolation diagnostic, not a general eligibility need.

Decided: images are fetched at the 500 px "medium" size.

Not yet decided: license filter (matters for open-sourcing), duplicate rule (same observer, same day, same place), restricting to one dataset key / basisOfRecord.

## Eval-set sizing (statistics, not taste)
- Metric noise: SE is about sqrt(p(1-p) / n_pos).
- Target SE 0.02 at p about 0.8 gives n_pos about 400.
- Clustering by observer inflates variance by a design effect (I assumed 2x, which is a guess): 800 positives per class per eval set.
- Rarest class prevalence about 0.157 gives about 5,082 observations per eval set (my number). Each eval set (val, test, challenge sets) needs this.

## Observer distribution (done, 2026-11-20)
Observations per observer, pre-cap, whole pool:
- mean 10.43, median 2, max 26,370, population variance 21,238.42.
- The top 1% of observers contribute 54% of observations.
- Very heavy tail: a few prolific observers dominate, so a mean-based design effect badly understates the clustering.

## Measuring the design effect (method set; rho still to measure)
- DEFF = 1 + (m~ - 1) * rho, using the unequal-cluster-size version, not the simple equal-size one. Here m~ = E[m^2] / E[m] = (variance + mean^2) / mean of observations per observer, and rho is the within-observer correlation of the outcome.
- Pre-cap, the numbers above give m~ of about 2,047 (derived here from them; check against the session notebook). That is why capping matters.
- To apply a cap, truncate cluster sizes first (m = min(size, cap)), then recompute m~.
- A first cap of 44 observations per observer was computed. Provisional and superseded pending 02 (real post-split numbers).
- rho is not measured yet; it waits on the real splits from 02.
- Empirical route: take predictions with observer IDs, compute the metric SE with a naive bootstrap and with an observer-level cluster bootstrap. The variance ratio is the DEFF.
- Lever 1: cap observations per observer in eval sets. Shrinks m~ and the DEFF. The cap decision moved to 02 (needs post-split numbers); cap=44 is provisional.
- Lever 2: paired comparison. Models scored on the same items have a much smaller SE of the difference than each score has alone. So decide the minimum backbone gap I want to resolve (0.02? 0.03?) and size from the paired SE on a pilot.

## Train size
- Learning curve: train on nested subsets of train (each contains the smaller one), sampled by observer group, stratified, fixed val. Several seeds.
- Define sizes in absolute observations (e.g. 5k, 20k, 80k) rather than percent, since the pool is 1.14M.
- Top size is set by compute and IO (see 06). With cached embeddings, a converged run took ~30-40 min at ~15k observations; scaling linearly, 50k observations is about 100-130 min, so roughly 20 runs per month. A full month of units is available.
- Train cost scales with images, not observations: consider capping images per observation at 3-4 in train.
- Learning curves are cheap on cached features, so run them there first.

## Open questions
- Photos per observation: exclude vs sample down to `max_images`?
- Duplicate rule (same observer, same day, same place).
- License filter (matters for open-sourcing).
- Smallest model gap I care about (paired-comparison sizing, Lever 2).
- Train cap in observations and images per observation (decide with the 06 IO measurements).
- rho measurement: waits on the real splits from 02.
- 011 combination merge: now effectively a 02 stratification question (1,240 obs, about 5 expected in a 5k set).

Resolved or moved: observer distribution (done, above); per-observer cap decision (moved to 02); per-species observation threshold and per-species support (moved to 03).

## To-do / tests
- [x] Observer distribution (done; see above).
- [ ] Per-observer cap decision: moved to 02, pending post-split numbers (cap=44 provisional).
- [ ] Pilot: cluster-bootstrap SE and DEFF (rho needs the real splits from 02).
- [ ] Decide eval size per set.
- [ ] Decide learning-curve sizes and compute budget.
- [ ] Finalize eligibility rules and write them as code (reproducible, tied to the GBIF download key).

## Starter prompt for a new chat
"Work through 01-sizing-and-filters.md with me, grill-me style. Start with the paired-comparison sizing (the smallest model gap I care about) and the still-open eligibility items."
