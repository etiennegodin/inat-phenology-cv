# Lessons learned

A running list of things that went wrong or surprised me, and what I changed. I keep it because the mistakes taught me more than the parts that worked on the first try.

## Judge training by the right metric

BCE loss looked like it was diverging for Fruiting. The model's ranking of examples was still improving. The loss was reacting to calibration, which early stopping shouldn't care about. Switching to a discrimination metric (PR-AUC) fixed the stopping behavior. **Lesson:** make sure the metric measures the thing you want to stop on.

## Compare classes fairly

Raw PR-AUC isn't comparable across classes with different positive rates. A class at 20% positives starts from a very different baseline than one at 45%. Normalizing PR-AUC by what a no-skill classifier would score made macro averages meaningful.

## Isolate variables

My first unfreezing experiment changed the cosine schedule length and `max_images` at the same time, starting from epoch 0. When the result looked different from baseline, I couldn't say why. Experiments now change one thing at a time, and I run three seeds before believing a difference.


## Cleanlab needs out-of-sample predictions

Predictions on training data are useless for finding label errors, because the model has already memorized the mistakes. Validation-set predictions from a saved checkpoint are genuinely out-of-sample, so that's the free first audit. Training-set audits need k-fold.

## A cheap proxy isn't always cheap or faithful

The 20% subsample for hyperparameter screening ran at about half the cost of a full run instead of a fifth, and it needed more epochs to converge. So learning rate is sensitive to the fidelity of the proxy. I use it to eliminate bad configs and not to pick final values.

## Serialize for robustness, not convenience

`mlflow.pytorch.log_model` pickles class references, and it broke after normal refactors. A pyfunc wrapper with a lean checkpoint survives code changes much better.

## Backbones differ in stability, not only accuracy

In early comparisons, BioCLIP 2 improved on BioCLIP for some classes. Another visible difference was much lower variance across seeds for Flower Budding. A mean score alone would have hidden that.

## Profile the GPU loop before blaming I/O

Early Colab L4 runs sat at ~9% GPU utilization on frozen heads and hit >80% VRAM on small cross-attention heads. The culprit wasn't disk I/O — it was Python overhead and hidden memory retention in the training loop. Looping over individual variable-length observations inside `AttentionBranch` launched ~1.2M tiny CUDA kernels per epoch (vectorizing it with `scatter_reduce_` and `index_add_` gave an 89.5× head speedup), storing un-detached `class_weights` pinned live autograd graphs in VRAM until epoch end, and per-step `.item()` / `torch.cuda.synchronize()` calls stalled the CPU–GPU pipeline. **Lesson:** profile compute, data, and VRAM separately; vectorize variable-length bags, detach anything logged, and pair `pin_memory=True` with `non_blocking=True` on a single packed tensor.

## Intermediate token caches trade GPU compute for RAM and disk bandwidth

Caching frozen `[CLS]` embeddings (`cache_to_layer=0`, ~200 MB) fits easily in RAM and is an unambiguous speedup. Caching full intermediate ViT-L token grids (`cache_to_layer=1`, 56 GB) was 3.5× larger than the raw JPEGs (16 GB) and exceeded the Colab instance's 53 GB host RAM. With random shuffling, Linux's page cache thrashed every epoch, producing an ON/OFF square wave in `nvtop` where the GPU waited ~4s between batches. Pushing `num_workers` from 4 to 8 made it *worse* by adding disk contention and shrinking the OS file cache with larger prefetch buffers. Streaming the 16 GB raw images instead fit cleanly in RAM and cost only ~30s more per epoch despite running all 24 ViT-L blocks — while unlocking live data augmentation for free. **Lesson:** measure the cache-vs-stream break-even directly; when an intermediate cache overflows host RAM, the remaining speed advantage over streaming compressed images can be surprisingly small (unless reads are made sequential by shard).

## Seed your batch sampler per epoch, not once

`MaxImagesBatchSampler` originally initialized `random.Random(self.seed)` inside `__iter__` without advancing an epoch counter, so every epoch replayed the exact same batch order. Adding a deterministic `self._epoch` offset (`self.seed + self._epoch`) restored true per-epoch reshuffling while keeping runs reproducible. **Lesson:** write a unit test asserting that epoch 0 and epoch 1 yield different batch orders deterministically.

## Measure what pixels add: no-pixel baselines and within-species PR-AUC

Strong pooled scores on seen species can hide taxonomic or seasonal shortcuts, and raw PR-AUC shifts with class prevalence across OOD splits. Comparing vision models against a 3-rung no-pixel ladder (`Global` → taxonomic-backoff `Species Prior` → `Metadata GBM`) and adding **within-species `pr_norm_excess`** (where any species-level prior scores 0.0) separated visual phenology skill from metadata shortcuts. On `test_species`, BioCLIP 2 and DINOv3 tie when pooled (0.705 vs. 0.699), yet within individual unseen species BioCLIP 2 retains a +0.029 margin (0.667 vs. 0.638)—suggesting its pooled tie comes from cross-species score-offset shifts rather than reliance on seen-species priors. **Lesson:** pair pooled OOD metrics with a strong no-pixel baseline and a within-group ranking diagnostic.

## Bootstrap at the cluster level—and pair your draws

Three training seeds measure training randomness, not test-set sampling uncertainty, and resampling individual rows ignores correlation within prolific iNaturalist observers (`recordedBy`). Resampling `recordedBy` clusters with replacement ($B = 1{,}000$) matches the split's independent unit, while evaluating both finalists on identical cluster draws cancels shared observer difficulty. On `test_geo_2`–`test_geo_4`, unpaired 95% CIs touch, yet paired $\Delta$ CIs sit cleanly above zero (+0.028 to +0.035); on `test_species`, the paired CI (-0.005 [-0.021, +0.013]) confirms a statistical tie rather than over-interpreting a small point difference. **Lesson:** match your bootstrap unit to your split's grouping variable, and pair cluster draws whenever models share an evaluation set.

## Still open

- How much of Flower Budding's remaining error is human label ambiguity vs. model weakness (tracked in Issue `#7`)?
- How well do BioCLIP 2 vs. DINOv3 generalize outside North America on completely unfamiliar plant families (Issue `#10`)?
