# 00: Dataset overhaul: overview and map

Paste this file first in any new chat, then the sub-thread file you're working on.

## How I want to work
- Grill-me style: ask questions, and if I'm close to an answer, push back and let me reason it out.
- Build intuition first (3Blue1Brown style) but give me firm bases to stand on (formulas, a concrete example).
- Map new concepts onto sklearn Pipeline / Optuna / MLflow where possible.
- Reason through design before code. If you see something glaring, tell me first.
- Don't re-ask about the old dataset's observation count. That dataset is retired.

## Why we're redoing everything
- Old dataset: arbitrary provenance, non-reproducible pipeline, random per-observation split, no grouping.
- Old splits depended on the run seed, so val/test changed across runs and Cleanlab corrections landed in different sets per run.
- Old audit only reviewed labels a model had flagged (selection bias toward that model), and the k-fold folds were random (leakage).
- Consequence: all earlier numbers (backbone comparison, unfreezing results, HPO) were measured on the old data and are not comparable to anything on the new data. They must be re-run once the new splits are frozen.

## The new pool (established facts)
- Source: GBIF Darwin Core archive, multi-state, all iNaturalist. Initial pool ~8.6M observations.
- Labels: `reproductiveCondition`. Negative class = "no flowers or fruits". Observations without the field are rejected.
- The label crosstab I ran sums to 1,143,857 observations (confirm which filters were applied at that point).
- Positive rates: Flowering 0.568 (649,829), Fruiting 0.242 (277,043), Flower Budding 0.157 (180,040).
- Label combinations (Flowering / Fruiting / Budding):

| F | Fr | B | count |
|---|----|---|-------|
| 0 | 0 | 0 | 184,407 |
| 0 | 0 | 1 | 69,208 |
| 0 | 1 | 0 | 239,173 |
| 0 | 1 | 1 | 1,240 |
| 1 | 0 | 0 | 514,672 |
| 1 | 0 | 1 | 98,527 |
| 1 | 1 | 0 | 25,565 |
| 1 | 1 | 1 | 11,065 |

## Compute constraints and caching results
- Solo, paid Colab, 100 units/month on an L4 (open to other GPUs); a full month of units is available for this project.
- Images are fetched at the 500 px "medium" size.
- Caching everything up to block n-1 (last block + head trainable) on the old ~15k-observation set: BioCLIP ~160 s to ~74 s per epoch (~30 min to converge), BioCLIP2 ~355 s to ~92 s (~40 min). DINOv3 cached runs not done (IO/data issues; patch-token caching was too costly).
- Planned matrix: BioCLIP + CLAM-MB, BioCLIP2 + CLAM-MB, DINOv3 + cross-attention (unresolved).
- Suggested, not confirmed: sidebar DINOv3 cross-attention; run DINOv3 + CLAM-MB (Tier A) as the main backbone contrast; fix the per-batch cache file layout. Details in 06.

## Decisions made so far
- Splits are deterministic and seed-independent; grouping comes first, then stratification within the group constraint.
- Splits are frozen in a manifest file and never reassigned.
- Geographic hold-out by ecoregion preferred over states.
- If an observer posts in a held-out region, that observer goes on the held-out side.
- Report final numbers on an unseen test set; thresholds are fit on val.
- Audit is redone from scratch.

## The sub-threads
| file | topic | depends on |
|---|---|---|
| 01-sizing-and-filters.md | filter rules, how many observations, learning curve | none |
| 02-split-design.md | grouping, stratification, hold-out sets, manifest | 01 |
| 03-baselines-species-shortcut.md | separating species knowledge from phenology | 02 |
| 04-label-audit.md | Cleanlab, human review, audit budget | 01, 02 |
| 05-eval-and-reporting.md | roles of sets, metrics, uncertainty, README claims | 02 to 04 |
| 06-compute-and-caching.md | unit budget, caching tiers, IO/storage layout, DINOv3 cross-attention | none (feeds 01) |

Suggested order: 01 and 06 together (train size is compute-driven), then 02, then 04 and 03 in parallel, then 05.

## Parked until splits are frozen
- Build the caches (06) for each backbone only after the manifest is frozen; the cache key includes the manifest version.
- Re-run the backbone x aggregator comparison (BioCLIP, BioCLIP2, DINOv3) on the new data.
- Re-run HPO and the unfreezing experiments.
- Per-observation prediction agreement across seeds.
