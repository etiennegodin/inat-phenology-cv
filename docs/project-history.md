# Project history

The project began as an enrichment step for a companion project, [inat-obs-scorer](https://github.com/etiennegodin/inat-obs-scorer), and grew from there. Each version is a response to a limit I hit in the one before.

| Version | What changed | Why |
|---|---|---|
| **v0.1** Baseline | Frozen ResNet-50, custom head (2048 → 256 → ReLU → Dropout → 1), one photo per observation, BCE loss. 736 images, stratified split, early stopping. About 80% validation accuracy and 0.90 ROC-AUC. | Prove the idea works at all. |
| **v0.2** Multi-image | Swapped backbones, expanded the data, trained on multiple photos per observation (first with weak supervision, then mean pooling). MLflow tracking added. | One photo often misses the informative one. |
| **v0.3** MIL | Attention-based multiple-instance learning. | Mean pooling treats every photo equally. |
| **v0.4** Multi-label | Flowers and fruits as separate classes, learning-rate scheduling, multiple backbones (EfficientNet-B0, BioCLIP). | An observation can be several things at once. |
| **v0.5** Pipeline | Better step and metric logging, Colab compatibility, a centralized MLflow server. | I was running on more than one machine. |
| **v0.6** CLAM-MB | Multi-branch attention, reworked attention metrics, per-class loss logging. | One attention head for all classes was a bottleneck. |
| **v0.7** Hardware | `HardwareProfile`, dataset caching decisions, bf16/fp16 support, v2 transforms that accept cached tensors. | Training had to work on both a tiny local GPU and Colab. |
| **v0.8** Objectives | Per-class patience counters, a metrics overhaul (compute, log and plot separated), gated attention with dropout, seeding for determinism. | Early stopping and metrics were misleading me. |
| **v0.9** Inference | MLflow pyfunc registered model, and a command that turns an iNaturalist URL into a prediction. | A model that can only be evaluated inside the training code isn't much use. |
| **v0.10** Backbones and aggregation | DINOv3 backbone and a cross-attention aggregation build, alongside CLAM-MB. | Compare backbones and aggregation strategies under one config. |
| **v0.11** Label audit *(Moved to v0.16, dataset changes)* | Cleanlab k-fold audit of the training labels. | Tune and unfreeze on cleaner labels. |
| **v0.12** Unfreezing *(Skipped)* | Progressive backbone unfreezing, validated with a controlled experiment. | Test whether fine-tuning deeper blocks helps. |
| **v0.13** Embedding caching | Cache full-depth outputs for head-only training, or intermediate tokens and run a trainable backbone tail with MIL or cross-attention. | Enables faster head training while retaining optional end-to-end tuning of the uncached transformer blocks. |
| **v0.14** Optuna setup | Shared optuna db setup, accessible from colab. Resumeable studies from named runs. Reloads parent run config and search space | Persistent studies |
| **v0.15** GBIF v1 dataset & `inat_dataset_tools` | Decoupled `inat_client` & generic DuckDB SQL pipeline into `inat_dataset_tools`; built deterministic observer-disjoint `StratifiedGroupKFold` GBIF v1 manifest, challenge hold-outs (`test_geo_1`–`4`, `test_species`), reconciled Parquet exports, and HF packaging | Reproducible, leakage-free evaluation and out-of-distribution testing |
| **v0.16** Sharded memmap cache & checkpoint reload | Overhauled `plant_pheno.cache` to byte-bounded 2-byte (`bfloat16`/`float16`) memmap shards with crash-resumable `index.parquet`, split-aware multi-view caching, re-keying helper, and `model.backbone_checkpoint_path` + `warm_start_head` | Decouple disk layout from batch size, eliminate full-RAM token loads, and reuse fine-tuned backbones |
| **v0.17** Per-taxon metrics & label audit *(in progress / planned)* | Planned per-taxon `pr_auc_excess` with Bayesian taxonomic hierarchy fallback instead of full-group metrics; group-aware Cleanlab k-fold audit on v1 | Measure phenology beyond species priors and audit training labels cleanly |
| **v0.18** Tuning *(planned)* | Optuna search, two-stage design | Stop hand-tuning. Final knowledge extraction |
| **v0.19** Evaluation *(planned)* | Evaluation on held-out test and challenge sets, reports | Final results and reports |
| **v0.20** Calibration *(planned)* | Calibrated output logits | Interpretable outputs |
| **v0.21** API design *(planned)* | API entrypoint design, POST annotation results on iNaturalist from evaluated observations | Product deployment |
| **v1.0** Release *(planned)* |  |  |

<!-- TODO: version numbers from v0.9 on are my guess. Adjust them to match your own roadmap. -->

## Where it's going

- Implement per-taxon `pr_auc_excess` with Bayesian taxonomic hierarchy fallback
- A controlled comparison of backbones and aggregation strategies on the frozen v1 splits
- Run the group-aware Cleanlab audit and act on what it finds
- A settled rule for when unfreezing fires, then the tuning rounds
- Hosting inference, possibly behind a small API
- Possibly publishing model weights on Hugging Face
