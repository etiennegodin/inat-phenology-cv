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
| **v0.17** Backbone × aggregator benchmark | Controlled 3-seed `val` grid across BioCLIP 2 (`cache_to_layer=1,2`) and DINOv3 (frozen, Cross-Attention vs. CLAM-MB); fixed `MaxImagesBatchSampler` per-epoch reseeding | Select winning backbones and verify patch cross-attention (`+0.092` over CLAM-MB on DINOv3) |
| **v0.18** Unified OOD exports & `evaluation.py` | Unified `photo_observation`-grain OOD exports (`173,675` reconciled photos across all 8 splits), single-split `eval` CLI with per-observation prediction Parquet + DuckDB logging | Clean, reproducible OOD evaluation across `test`, `test_geo_1`–`4`, and `test_species` |
| **v0.19** No-pixel baselines, within-species & cluster bootstrap | 3-rung no-pixel baseline ladder (Global, Bayesian taxonomic-backoff Species Prior, Metadata GBM), within-species `pr_norm_excess`, paired observer-cluster bootstrap 95% CIs, and final benchmark report (`docs/results.md`) | Prove visual phenology skill beyond metadata/species priors with rigorous uncertainty estimates |
| **v0.20** Calibration *(Issue `#5`)* | Post-hoc Platt scaling (`plant_pheno.calibration`, `scripts/fit_calibration.py`), `val`-locked plateau-centered per-class thresholds (`artifacts/calibration/`), `fixed_thresholds` support in `metrics.py`/`evaluation.py`, and stem-matched calibration auto-discovery in inference | Calibrated probabilities (6–8× lower ID ECE) and leak-free fixed-threshold F1 |
| **v0.21** Webapp & HF Spaces *(Issue `#6`)* | Live web demo on Hugging Face Spaces backed by a serverless Modal T4 GPU endpoint (AI-assisted web UI and hosting wrapper around the core inference pipeline) | Let anyone score an iNaturalist observation URL live with BioCLIP 2 or DINOv3 |
| **v2.0** Future directions *(backlog — Issues `#7`, `#9`–`#11`)* | Qualitative error analysis & attention gallery (`#7`), commercial-safe `CC0`/`CC-BY` dataset without Québec filter (`#9`), non-North-America floristic OOD stress test (`#10`), and distillation (`#11`) | Broader generalization, interpretability, permissive licensing, and faster inference |

## Where it's going

- Qualitative error analysis & CLAM-MB attention gallery (Issue `#7`)
- Commercial-safe `v2` dataset (`CC0`/`CC-BY`, broader flora — Issue `#9`)
- Non-North-America floristic OOD stress test (Issue `#10`)
- Knowledge distillation from BioCLIP 2 to a compact student backbone (Issue `#11`)
