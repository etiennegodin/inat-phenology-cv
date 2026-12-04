# 06: Compute budget, caching tiers, IO and storage

## Constraints (established)
- Solo, paid Colab, 100 compute units per month, L4 for now (open to other GPUs if necessary).
- A full month of units is available for this project; I'm usually behind on tests.
- Burn rates (they drift, so check the Colab sidebar usage rate): L4 about 1.71 units/h in a March 2026 measurement (about 58 h per 100 units), about 3.0 units/h in an Oct 2024 measurement. A100 was about 5.4 units/h in the March check.
- An L4 runtime in the 2024 measurement had roughly 53 GB RAM, 22 GB VRAM and 236 GB local disk (may differ now).
- Images are fetched at the 500 px "medium" size.
- Billing runs while the runtime is connected, including idle time and staging data.

## Measured so far (old dataset: ~15k observations x ~3 images, about 45k images)
| backbone | end-to-end epoch | cached epoch (to block n-1) | time to converge, cached |
|---|---|---|---|
| BioCLIP | ~160 s | ~74 s | ~30 min |
| BioCLIP2 | ~355 s | ~92 s | ~40 min (was hours) |
| DINOv3 | not run cached (IO/data problems) | | |

- Setup: cache everything up to block n-1; last block + classifier head stay trainable.
- Embedding pass including staging for 15k observations took under 10 min.
- Planned matrix: BioCLIP + CLAM-MB (L4), BioCLIP2 + CLAM-MB (L4), DINOv3 + cross-attention (unresolved).

## Caching tiers
| tier | what is cached | size per image (ViT-B/16 @224, fp16) | what it supports |
|---|---|---|---|
| A | final CLS embedding (after the last block) | ~1.5 KB (768 x 2 B) | frozen-backbone CLAM-MB, Cleanlab proxy, learning curves, species probe |
| B | all tokens output by block n-1 | ~0.3 MB (197 x 768 x 2 B) | last-block unfreezing, cross-attention over patches |
| C | pixels, end to end | n/a | finals only, with augmentation |

- What I called "precaching up to the n-1 layer" is Tier B. I'm already doing it.
- Bytes per image = tokens x width x 2 (fp16). Compute it from each backbone's real shapes.
- Augmentation: cached views are fixed. For Tier A, cache 2-3 augmented views per image and pick one at random.

## Epoch-time analysis (hypothesis to verify)
- 45k images in 74 s is about 610 img/s; in 92 s about 490 img/s.
- At ~0.3 MB per image (ViT-B-sized), a cached epoch reads ~13.6 GB, about 180 MB/s. That looks like disk bandwidth, not GPU. If GPU utilization is low during a cached epoch, it is IO-bound.
- IO scales linearly with images: 150k images is about 45 GB read per epoch per ViT-B-sized backbone.
- BioCLIP2 sped up more (about 3.9x vs 2.2x), consistent with more of its original epoch being frozen forward compute. Check its real token count and width, since its cached read volume may also be larger.

## Scaling estimate (assumptions: linear in images, same epoch count, fp16)
- 50k observations x ~3 images = 150k images, about 3.3x the old set.
- About 100-130 min per converged run, so about 3.5-4.5 units at 1.71 units/h, so roughly 20 runs per month.
- Storage: about 45 GB for the Tier B train cache of one ViT-B-sized backbone, plus val (~15k images).
- Larger data often converges in fewer epochs, but I haven't verified that for this model.

## Embedding job
- A ViT forward pass needs a GPU; CPU is far too slow. L4 is enough. The job is bound by image loading and decoding, so a bigger GPU would idle.
- At my observed rate, 150k images is roughly 30 min, about 1 unit. Units aren't the problem; storage and read speed are.
- Do download and resize on CPU (a CPU runtime or locally), then embed on GPU.
- Embedding outputs don't depend on batch size in eval mode, so batch size is a throughput/memory knob. Keep three sizes separate: embedding batch, shard size, training batch.
- Don't cache test or challenge sets. Run the full forward pass once at the end with identical preprocessing. Do cache val (read every epoch, about 15k images).

## Storage layout
- Current: one file per batch of 128 observations. Problem: every epoch sees identical batches, only in a different order, which reduces gradient noise and locks the training batch size to the file layout.
- Proposed: a flat fp16 memmap of tokens plus an index (observation ID to offset and image count, which handles variable-length bags), sharded by bytes (about 1-4 GB), random-access dataset, shuffling across shards through the index.
- Staging copies of tens of GB from Drive are billed time each session; keep a local-disk copy, and remember that Tier A is tiny.
- Cache key (suggestion): backbone name + weights hash + preprocessing + layer + dtype + manifest version. Invalidate on any change.

## DINOv3 and cross-attention
- Caching full patch tokens for cross-attention cost too much IO and data. At larger scale it likely doesn't fit as is.
- Suggestion (not confirmed): sidebar it. Run DINOv3 + CLAM-MB in Tier A as the main backbone contrast, aggregator held constant, so backbone and aggregator don't change together. Treat cross-attention as a separate aggregator experiment at smaller scale.
- If revisited, shrink the cache: 2x2 average-pooling of the patch grid (about 4x smaller), int8 quantization (about 2x), a fixed PCA from 768-d to 256-d (about 3x), or fewer images per observation.

## GPU choice
- A100 at about 5.4 units/h is about 3.2x the L4 rate. It breaks even per unit only if training is at least ~3.2x faster. A 5-minute benchmark on my model decides; mostly it buys wall-clock time.

## Open questions
- Real bytes per image per backbone (shapes and dtype)?
- GPU utilization during a cached epoch: IO-bound?
- DINOv3 model size, patch grid, and number of register tokens?
- Train cap: 40-60k observations? Decide after the IO measurement.
- Images per observation in train: cap at 3-4?
- Where does the cache live (Drive, local disk, hosted), given the staging time?

## To-do / tests
- [ ] Measure bytes per image and GPU utilization in a cached epoch.
- [ ] Rebuild the cache as flat memmap + index; compare epoch time against per-batch files.
- [ ] Benchmark L4 vs A100 for 5 minutes.
- [ ] Time the embedding job at 150k images.
- [ ] Cached vs end-to-end same-seed check (see 05).
- [ ] Random vs structured train subset at equal size (see 02).
- [ ] Decide the train cap and write the cache-key manifest.
- [ ] Run DINOv3 + CLAM-MB in Tier A.

## Starter prompt for a new chat
"Work through 06-compute-and-caching.md with me, grill-me style. Start with the bytes-per-image calculation for each backbone and whether my cached epochs are IO-bound."
