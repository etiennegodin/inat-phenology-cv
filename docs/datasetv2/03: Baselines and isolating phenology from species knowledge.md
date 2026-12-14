# 03: Baselines and isolating phenology from species knowledge

## The question
How much of the model's skill is phenology read from pixels, and how much is a shortcut (it knows the species, and maybe the season or place)? Phenology is tied to species, so the goal is not to remove species but to measure the increment over a no-pixel baseline.

## Established
- My current `pr_norm_excess` is normalized against overall class prevalence, not a species-conditional rate. So it measures gain over a prevalence-weighted coin, which is a weak baseline.
- A species-only baseline is a lookup table of per-species positive rates, fit out-of-fold on train only. Never fit on eval labels.
- Results on the old data (not comparable to new): BioCLIP2 > BioCLIP; DINOv3 beats frozen BioCLIP and is about equal to last-layer-unfrozen BioCLIP.
- iNat 2021 mini was checked and dismissed as a data source: its annotations are species labels only (no phenology, no observation ID).

## Baseline ladder (no pixels)
1. global class rate
2. species
3. species + ecoregion
4. species + ecoregion + week of year

- Sparse cells: use hierarchical backoff, or a metadata-only gradient-boosted model (taxon, cyclic day-of-year, lat/lon) with group-aware folds. Beware target-encoding leakage.
- Unseen species (`test_taxon`): back off to genus, family, then global rate. That backoff is itself informative.
- Why include date and region: pixels may encode season indirectly (leaf-out, snow). Rung 4 shows how much skill could be explained by species + season + place.
- Open: what would it mean if rung 4 already scored close to the best model?

## Within-species evaluation
- Restrict to species with both positives and negatives in the eval set (set a minimum support).
- Compute AUC/PR per species and average. This rewards ranking images within a species, which the species prior can't help with.
- This diagnostic needs its own per-species-sufficiency filter. It was formerly the global `observations per species > 300` rule in 01, and is now scoped only to the subset this test draws from, not the main pool. The exact threshold and count are not re-derived in this new scope; still open.

## Backbone contrast
- DINOv3 not being trained with explicit species labels makes it an interesting contrast to BioCLIP, but it's suggestive, not a clean ablation: data, objective and scale all differ.
- Keep the aggregator fixed (CLAM-MB) for the backbone contrast so backbone and aggregator don't change together. DINOv3 + CLAM-MB runs in Tier A (cheap, see 06). DINOv3 + cross-attention over patch tokens is too costly in IO at larger scale, so treat it as a separate aggregator experiment (suggestion, not confirmed).
- BioCLIP/BioCLIP2 pretraining likely included iNat-like data with species labels, so any species-recognition test favors them. Check whether my observations overlap with their pretraining data if I can.
- Possible extra: a species-recognition linear probe on frozen features per backbone. Weak evidence with only 3-4 backbones.

## Open questions
- Which rungs of the ladder do I report?
- Species-level or genus-level hold-out (see 02) for the taxon exam?
- Minimum support per species for the within-species score? (This is the re-derived version of the old >300 rule, scoped to this test's subset only.)

## To-do / tests
- [ ] Build rungs 1-4 (and metadata GBM) with train-only fitting and group-aware OOF. ***
- [ ] Score the ladder on val, test, `test_geo`, `test_taxon`. ***
- [ ] Re-derive the per-species sufficiency threshold for this test's subset; plot observations retained vs threshold (moved from 01).
- [ ] Within-species AUC for each model and for the baselines. ***
- [ ] Compare backbones against the ladder, not just each other. ***
- [ ] Run DINOv3 + CLAM-MB in Tier A so the backbone contrast has a constant aggregator. **
- [ ] Decide whether the species probe is worth the compute.

## Starter prompt for a new chat
"Work through 03-baselines-species-shortcut.md with me, grill-me style. Start by asking me what I'd conclude if the species + ecoregion + week baseline scored close to my best model."
