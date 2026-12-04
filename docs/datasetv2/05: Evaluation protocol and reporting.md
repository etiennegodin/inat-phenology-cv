# 05: Evaluation protocol and reporting

## Roles of the sets
- train: fits weights.
- val: early stopping, per-class thresholds, HPO objective. Tuning on it makes it optimistic.
- test: touched once per final comparison; never tuned on.
- challenge sets (`test_geo`, `test_taxon`): never tuned on.
- "Golden" describes label quality (audited), not a role. Audit val and test; keep test untouched.

## Why tuning inflates scores (intuition)
Pick the best of 200 noisy measurements and you pick partly for lucky noise. The winner's score on fresh data is expected to be lower. So report on a set that no tuning touched.

## Metrics and uncertainty
- Primary: `pr_norm_excess` macro (prevalence-normalized), plus per-class values.
- Thresholds fit on val, reported on test.
- Every reported number carries an observer-level cluster-bootstrap interval (resample observers with replacement, recompute, take percentiles).
- Model comparisons use a paired cluster bootstrap on the same items.
- Seed variance: 3 seeds minimum.

## Report layout
Rows: models and baselines (the 03 ladder). Columns: val, test, `test_geo`, `test_taxon`. Plus a within-species score and the learning curve from 01. A "split card" lists counts per split x label x region x species bucket.

## README honesty
- Annotated-only label selection (see 04).
- Backbone pretraining overlap with iNat-like data.
- "Unseen species" is unseen for my heads only.
- Suggestive vs conclusive wording for DINOv3 vs BioCLIP.

## Cached vs end-to-end validity (see 06)
- Val is cached and read every epoch. Test and challenge sets are evaluated once at the end with a full forward pass, so preprocessing must be identical to the cache's.
- Cached training uses fixed augmented views, which differ from end-to-end random crops. Validate the shortcut: a same-seed comparison of cached vs end-to-end on one config; differences should be within seed noise.
- The report should state the cache setup (tier, layer, preprocessing, dtype) alongside every number.

## Open questions
- Which metrics beyond PR-based ones?
- Do I report per-ecoregion numbers?
- Is a time hold-out in the reporting grid?

## To-do / tests
- [ ] Implement cluster bootstrap and paired comparison utilities.
- [ ] Generate the split card automatically from the manifest.
- [ ] Define the final results table and a rule for what gets claimed.
- [ ] Re-run backbone x aggregator comparison on the frozen splits (see overview).
- [ ] Cached vs end-to-end same-seed check on one config.
- [ ] Record the cache key (backbone, weights hash, preprocessing, layer, dtype, manifest version) in every run's metadata.

## Starter prompt for a new chat
"Work through 05-eval-and-reporting.md with me, grill-me style. Start by asking me what the winner's curse implies for how I use val vs test."
