# 01: Filter rules and dataset sizing

## Where things stand
Eligibility rules so far (all records are iNat):

| rule | status | open point |
|---|---|---|
| hasCoordinates | in | none |
| coordinate uncertainty | raised from 30 m to 5 km (still rejected ~640k) | what scale do I need coordinates at? Blocking at 10-100 km makes a 5 km tolerance fine |
| taxonRank = species | in | none |
| photos per observation | cap raised to 32 (rejected 194) | exclude vs sample down to `max_images`? Excluding biases toward casual observers |
| observations per species > 300 | in (2.9k to ~600 species), I suspect overkill | 300 of what: raw or labeled? Measure observations retained, not just species. Long tail may hold few records but matters for deployment realism |
| required keys (observer, date, license) | present | confirm observer key choice |

Decided: images are fetched at the 500 px "medium" size.

Not yet decided: license filter (matters for open-sourcing), duplicate rule (same observer, same day, same place), restricting to one dataset key / basisOfRecord.

## Eval-set sizing (statistics, not taste)
- Metric noise: SE is about $\sqrt{p(1-p) / n_pos}$.
- Target SE 0.02 at p about 0.8 gives n_pos about 400.
- Clustering by observer inflates variance by a design effect (I assumed 2x, which is a guess): 800 positives per class per eval set.
- Rarest class prevalence about 0.157 gives about 5,082 observations per eval set (my number). Each eval set (val, test, challenge sets) needs this.

## Measuring the design effect (to do)
- DEFF is roughly $1 + (m - 1) * \rho$.
    - m is the average observations per observer in the set
    - $\rho$ is within-observer correlation of the outcome.
- Empirical route: take predictions with observer IDs, compute the metric SE with a naive bootstrap and with an observer-level cluster bootstrap. The variance ratio is the DEFF.
- Lever 1: cap observations per observer in eval sets. Shrinks m and the DEFF.
- Lever 2: paired comparison. Models scored on the same items have a much smaller SE of the difference than each score has alone. So decide the minimum backbone gap I want to resolve (0.02? 0.03?) and size from the paired SE on a pilot.

## Train size
- Learning curve: train on nested subsets of train (each contains the smaller one), sampled by observer group, stratified, fixed val. Several seeds.
- Define sizes in absolute observations (e.g. 5k, 20k, 80k) rather than percent, since the pool is 1.14M.
- Top size is set by compute and IO (see 06). With cached embeddings, a converged run took ~30-40 min at ~15k observations; scaling linearly, 50k observations is about 100-130 min, so roughly 20 runs per month. A full month of units is available.
- Train cost scales with images, not observations: consider capping images per observation at 3-4 in train.
- Learning curves are cheap on cached features, so run them there first.

## Open questions
- Observations-per-observer distribution (count, top-1% share).
- Observations retained by the species > 300 threshold, and per-species both-label support.
- Smallest model gap I care about.
- Train cap in observations and images per observation (decide with the 06 IO measurements).
- Do I merge the tiny 011 combination (1,240 obs, about 5 expected in a 5k set) into a neighbor for stratification?

## To-do / tests
- [ ] Plot observations retained vs species threshold.
- [ ] Observer distribution; decide per-observer cap.
- [ ] Pilot: cluster-bootstrap SE and DEFF.
- [ ] Decide eval size per set.
- [ ] Decide learning-curve sizes and compute budget.
- [ ] Finalize eligibility rules and write them as code (reproducible, tied to the GBIF download key).

## Starter prompt for a new chat
"Work through 01-sizing-and-filters.md with me, grill-me style. Start with the observer distribution and the design-effect measurement."
