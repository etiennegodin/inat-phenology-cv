---
pretty_name: iNaturalist Plant Phenology (CC-BY-NC, 107k)
license: cc-by-nc-4.0
task_categories:
  - image-classification
task_ids:
  - multi-label-image-classification
size_categories:
  - 100K<n<1M
tags:
  - plant-phenology
  - biology
  - ecology
  - inaturalist
  - gbif
  - multiple-instance-learning
  - ood-benchmark
  - computer-vision
---

# iNaturalist Plant Phenology (`inat-plant-phenology-cc-by-nc-107k`)

A curated **106,634-observation / 173,675-photo** multi-image, multi-label plant phenology benchmark derived from [iNaturalist Research-grade Observations](https://doi.org/10.15468/ab3s5x) via GBIF, designed for **Multiple Instance Learning (MIL)** and **out-of-distribution (OOD)** generalization across geography and unseen plant genera.

- **Code & Pipeline:** [github.com/etiennegodin/plant-phenology](https://github.com/etiennegodin/plant-phenology)
- **Live Demo:** [iNaturalist Plant Phenology Predictor (HF Space)](https://huggingface.co/spaces/etiennegodin/inat-plant-phenology)
- **Trained Models:**
  - Flagship: [`etiennegodin/plant-phenology-bioclip2`](https://huggingface.co/etiennegodin/plant-phenology-bioclip2) (BioCLIP 2 vision tower + CLAM-MB MIL)
  - Compact: [`etiennegodin/plant-phenology-dinov3`](https://huggingface.co/etiennegodin/plant-phenology-dinov3) (DINOv3 ViT-B/16 + Patch Cross-Attention)

---

## Dataset Summary

Each sample is an iNaturalist plant observation represented as a **variable-length bag of field photographs** (1–32 photos, mean ~1.63 photos/obs) paired with **multi-label reproductive phenology targets**:

- `Flowering` (`flowers`)
- `Fruiting` (`fruits or seeds`)
- `Flower_Budding` (`flower buds`)

Only explicitly annotated observations are included: all-zero `[0, 0, 0]` targets represent confirmed non-reproductive annotations (`no flowers or fruits`), not missing labels. The rare `[0, 1, 1]` combination is merged into `[0, 0, 1]` during staging.

---

## Split Design & OOD Benchmark Structure

All splits are carved deterministically by geography, taxonomy, and observer (`recordedBy`) from northeastern North America (`40.1°N–52.3°N`, `95.6°W–51.3°W`, filtered to 2,896 plant taxa observed in Québec):

- **Core Splits (`train`, `val`, `test`):** Drawn from `< 400 km` around Montréal, capped at **50 observations per observer** (reducing Kish design effect `DEFF` from `26.88` to `1.85` and top-1% observer share from `38.0%` to `4.6%`), and partitioned via nested `StratifiedGroupKFold` grouped by `recordedBy` (**0 shared observers** across `train`, `val`, and `test`).
- **Geographic OOD Rings (`test_geo_1`–`test_geo_4`):** Four concentric distance bands from Montréal with buffer gaps (`500–600 km`, `650–900 km`, `1,000–1,300 km`, `> 1,350 km`), strictly observer-disjoint from `train` (**0 shared observers**), capped at 400–1,000 obs/observer (`DEFF < 3.2`), and subsampled deterministically to 7,300 observations each.
- **Taxonomic OOD (`test_species`):** Holds out **26 plant genera** (97 candidate species; **87 species** present in the 7,300-row evaluation split; **0 shared species with `train`**) from all core and geographic splits.

| Split | Observer Cap | Eval Obs | Reconciled Photos | Photos/Obs | Observers | Species | Flowering | Fruiting | Flower Budding |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 50 | 50,886 | 82,123 | 1.61 | 4,800 | 1,139 | 60.4% | 22.7% | 14.4% |
| `val` | 50 | 11,947 | 19,464 | 1.63 | 1,203 | 835 | 60.4% | 22.2% | 14.8% |
| `test` | 50 | 7,301 | 11,564 | 1.58 | 670 | 719 | 60.2% | 23.1% | 14.6% |
| `test_geo_1` | 400 | 7,300 | 10,661 | 1.46 | 1,855 | 679 | 54.3% | 25.1% | 13.9% |
| `test_geo_2` | 1,000 | 7,300 | 12,429 | 1.70 | 1,736 | 685 | 56.0% | 22.9% | 13.2% |
| `test_geo_3` | 500 | 7,300 | 12,780 | 1.75 | 1,465 | 678 | 59.0% | 21.0% | 15.6% |
| `test_geo_4` | 500 | 7,300 | 12,276 | 1.68 | 1,694 | 638 | 57.8% | 26.5% | 19.9% |
| `test_species` | 500 | 7,300 | 12,397 | 1.70 | 2,354 | 87 | 69.0% | 18.4% | 20.6% |

---

## Repository Layout

| Path | Contents |
| :--- | :--- |
| `data/` | Split Parquet tables (`train.parquet`, `val.parquet`, `test.parquet`, `test_geo_1.parquet`–`test_geo_4.parquet`, `test_species.parquet`) with columns `['gbifID', 'photo_id', 'label', 'split']` |
| `photo_attribution.parquet` | Per-photo CC-BY-NC attribution table keyed on `photo_id` (`rights_holder`, `creator`, `observation_url`, `photo_url`, `photo_license_url`) |
| `manifests/` | Frozen deterministic split assignment manifest (`gbif_cv_pheno_v1_splits.parquet`) and reconciled `photo_observations.parquet` |
| `photos/core/shard_*.tar` | Uncompressed `.tar` shards containing flat `<photo_id>.jpg` (`medium` size) for core splits (`train`, `val`, `test`) |
| `photos/ood/shard_*.tar` | Uncompressed `.tar` shards containing flat `<photo_id>.jpg` (`medium` size) for OOD challenge splits (`test_geo_1`–`4`, `test_species`) |

---

## Curation & Quality Filters

Built from raw GBIF Darwin Core Archive download [`0000707-261110092616502`](https://www.gbif.org/occurrence/download/0000707-261110092616502) (**8,654,994** raw flowering-plant occurrences, 2000–2026) via ordered DuckDB SQL stages:

- Flowering plants (`Liliopsida` or `Magnoliopsida`), `Human Observation`, `Image` media, `taxonRank IN ('SPECIES', 'SUBSPECIES')`.
- Excluded records with missing coordinates, `hasGeospatialIssues = true`, `coordinateUncertaintyInMeters > 5000`, `photo_count > 32`, or missing `recordedBy`, `eventDate`, or `license`.
- 31 unavailable photos were dropped during download reconciliation, yielding **173,675** verified JPEG images.

Full pipeline documentation and SQL queries are available in [docs/dataset.md](https://github.com/etiennegodin/plant-phenology/blob/main/docs/dataset.md) and [docs/gbif-dataset-pipeline.md](https://github.com/etiennegodin/plant-phenology/blob/main/docs/gbif-dataset-pipeline.md).

---

## Licensing & Attribution

Individual observations and photographs retain their original iNaturalist / GBIF contributor licenses.

**Observation-level licenses (`106,634` GBIF occurrence records):**

| License | Observations | Share |
| :--- | ---: | ---: |
| `CC-BY-NC-4.0` | 97,655 | 91.6% |
| `CC-BY-4.0` | 5,026 | 4.7% |
| `CC0-1.0` | 3,953 | 3.7% |

**Per-photo licenses (`173,675` reconciled images in `photo_attribution.parquet`):**

| License | Photos | Share |
| :--- | ---: | ---: |
| `CC BY-NC 4.0` | 156,131 | 89.90% |
| `CC BY 4.0` | 8,992 | 5.18% |
| `CC0 1.0` | 5,902 | 3.40% |
| `CC BY-NC-ND 4.0` | 1,685 | 0.97% |
| `CC BY-NC-SA 4.0` | 441 | 0.25% |
| `CC BY-SA 4.0` | 349 | 0.20% |
| `CC BY-ND 4.0` | 175 | 0.10% |

Because `91.1%` of photos (`91.6%` of observations) carry Non-Commercial (`-NC`) terms and `1.1%` carry No-Derivatives (`-ND`) terms, this dataset release is restricted to **non-commercial research and educational use only**. Consult `photo_attribution.parquet` (`rights_holder`, `creator`, `observation_url`, `photo_url`, `photo_license_url`) for the exact license and attribution governing each individual photograph.

### Citation

Please cite the underlying GBIF occurrence download and iNaturalist Research-grade Observations dataset:

> GBIF.org (10 November 2026) GBIF Occurrence Download https://doi.org/10.15468/dl.0000707-261110092616502 (Dataset: iNaturalist Research-grade Observations, https://doi.org/10.15468/ab3s5x)
