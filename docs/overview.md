# Overview

## The problem

Plant phenology is the timing of recurring life-cycle events like flowering and fruiting. It's a useful ecological signal, and iNaturalist is a large source of dated, geolocated plant photos. Some challenges include:

- One observation often has several photos, and the useful evidence may be in only one of them.
- An observation can be flowering and fruiting at once, so the labels aren't mutually exclusive.
- Labels are volunteer annotations, and some classes (Flower Budding especially) are ambiguous even to humans.

## The approach

The unit of prediction is the **observation**, not the photo. Photos from one observation form a bag. A pretrained backbone embeds each photo, and an attention-based head combines them into three independent predictions: Flowering, Fruiting and Flower Budding.

Around the model there's the machinery I wanted to learn properly: configurable experiments, tracked runs, hyperparameter search, staged fine-tuning, label auditing, and a validated batch-scoring path.

## Goals

This is a portfolio and learning project, so the goals are about both the model and the engineering:

1. Build and compare multi-label models for multi-image observations.
2. Keep backbone and aggregation choices configurable so comparisons stay controlled.
3. Track every run so results can be inspected and compared later.
4. Carry a trained model into a validated batch-scoring workflow.
5. Get better at experiment design, which means isolating variables, picking honest metrics, and auditing my own data.

## Scope

- **Data:** GBIF iNaturalist Research-grade Observations (`gbif_cv_pheno` v1) across northeastern North America, filtered to 2,896 plant species observed in Québec. Frozen observer-disjoint core splits hold 50,886 training, 11,947 validation, and 7,301 test observations (69,981 observations / 113,151 photos in the reconciled core export), alongside four geographic hold-outs (`test_geo_1`–`test_geo_4`) and a taxonomic hold-out (`test_species`). See [dataset.md](dataset.md).
- **Classes:** Flowering, Fruiting and Flower Budding. Their positive rates differ, and evaluation is planned to normalize PR-AUC per taxon with a Bayesian taxonomic hierarchy fallback instead of global prevalence alone (see [training and tuning](training-and-tuning.md)).
- **Out of scope for now:** a hosted prediction service, non-flowering plants, and regions/species outside the dataset scope.

## Core terms

- **Observation:** one iNaturalist/GBIF record with one or more photos and phenology annotations.
- **Bag:** the set of photos from one observation, processed together.
- **Multi-label:** several classes can be active at once.
- **MIL:** multiple-instance learning, where labels exist for a bag but not for each instance in it.
- **Progressive unfreezing:** a staged fine-tuning strategy that gradually makes backbone blocks trainable.

## Where things stand

The project is active. The v1 GBIF dataset pipeline, sharded memmap embedding caching, training, MLflow model registration, and command-line inference all work today. Model quality is judged through tracked experiments on the frozen v1 splits rather than assumed from design, so a controlled backbone × aggregation comparison and group-aware Cleanlab audit are in progress, alongside the planned per-taxon `pr_auc_excess` metric with Bayesian taxonomic hierarchy fallback. The results section of the [README](../README.md) will be filled in once the v1 grid is complete.
