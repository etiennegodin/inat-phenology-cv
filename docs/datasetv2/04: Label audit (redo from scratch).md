# 04: Label audit (redo from scratch)

## What went wrong before
- I reviewed only labels that one model flagged. Corrections align the data with that model's opinion, so it favors models like it (my Cleanlab proxy was frozen BioCLIP embeddings, which could bias BioCLIP vs DINOv3).
- The human judgment itself wasn't the problem. Which images I looked at was.
- Cleanlab k-fold used random folds, so same-observer near-duplicates leak across folds and hide errors.
- The "obvious and wrong" labels I fixed were real fixes; keep that practice.

## Principles for the redo
- Freeze splits (02) first; audit sets with the frozen manifest.
- Cleanlab folds must use the same group key as the splits (e.g. `StratifiedGroupKFold` with observer groups).
- Use an ensemble of backbones as the proxy, not one model. Tier A embeddings (final CLS vectors, see 06) from BioCLIP, BioCLIP2 and DINOv3 make this cheap, but it needs those embeddings for every image in the audit pool.
- Eval sets (val, test, challenge): review a random sample plus the flagged items, blind to model predictions. The random sample gives the true residual noise rate, which becomes an error bar.
- Train set: Cleanlab OOF flags, reviewed in priority order within the review budget.
- Corrections go in a versioned overlay (`label_corrections.csv` keyed by observation ID), never in-place edits.
- Ambiguous cases (especially Flower Budding): decide on purpose whether to exclude, keep, or give a third "ambiguous" state, since each changes the metric.

## Label-source caveats
- Only annotated observations are in the pool, and annotators aren't random (57% flowering partly reflects what people choose to annotate). Say so in the README.
- "No flowers or fruits" is an explicit annotation, not a missing one. Missing is rejected.
- Rare combinations (e.g. fruiting + bud, 1,240 observations) may deserve targeted review.

## Open questions
- How many observations can I realistically review? (Eval sets are about 5k each before any challenge sets.) Random-sample review sizes follow the same SE logic as in 01.
- Ambiguity policy for Budding.
- A second review pass on a subset to estimate my own consistency? (suggestion, not decided)
- Order of operations: audit the trimmed train subset only, or a larger candidate pool before trimming? Auditing the pool costs download and embedding time; auditing only what I keep wastes nothing but means the trimming happens before the flags are known.

## To-do / tests
- [ ] Decide review budget and sample sizes per eval set.
- [ ] Build the review tool/workflow that hides model predictions.
- [ ] Run group-aware Cleanlab OOF with a backbone ensemble (Tier A embeddings, see 06).
- [ ] Review random sample, then flagged items; record noise rate.
- [ ] Version the correction overlay; document the audit protocol.
- [ ] Check whether corrections shift the ranking of backbones (sensitivity check).

## Starter prompt for a new chat
"Work through 04-label-audit.md with me, grill-me style. Start with how many observations I can review and how to size the random sample."
