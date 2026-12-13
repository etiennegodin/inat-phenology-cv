# Dataset (`gbif_cv_pheno` v1)

## Source and scope

The v1 dataset is built from [iNaturalist Research-grade Observations](https://doi.org/10.15468/ab3s5x) accessed via GBIF (download [0000707-261110092616502](https://www.gbif.org/occurrence/download/0000707-261110092616502), 2026-11-10) using the [`inat_dataset_tools`](../external/inat_dataset_tools/README.md) SQL and ingestion pipeline together with [`plant_pheno.data.gbif_dataset`](../src/plant_pheno/data/gbif_dataset.py).

The raw GBIF Darwin Core archive contains **8,654,994** occurrence records matching:

- `OccurrenceStatus`: `Detected`
- `TaxonKey`: `Liliopsida` or `Magnoliopsida` (flowering plants)
- `DatasetKey`: iNaturalist Research-grade Observations
- `BasisOfRecord`: `Human Observation`
- `MediaType`: `Image`
- `Year >= 2000` (observed range: 2000–2026)
- Spatial bounding polygon covering northeastern North America (roughly `40.1°N–52.3°N`, `95.6°W–51.3°W`)

## Filtering and labels

From the raw archive, records are filtered via ordered DuckDB stages in [`queries/gbif/`](../queries/gbif/):

1. **Taxon scope:** restricted to **2,896** plant taxa observed in Québec (`stateProvince ILIKE 'Québec'`).
2. **Phenology annotation:** requires non-null `reproductiveCondition` (**1,456,070** records across the full polygon).
3. **Quality exclusions** (`728,381` raw records flagged):
   - missing coordinates (`hasCoordinate = 'false'`) or `hasGeospatialIssues = 'true'`
   - `coordinateUncertaintyInMeters > 5000`
   - `photo_count > 32`
   - `taxonRank NOT IN ('SPECIES', 'SUBSPECIES')`
   - missing `recordedBy`, `eventDate`, or `license`
4. **Candidate pool:** **1,215,451** eligible observations in `staging.candidates`.

Multi-label targets are ordered as `[Flowering, Fruiting, Flower Budding]`, derived from GBIF `reproductiveCondition` tokens `['flowers', 'fruits or seeds', 'flower buds']`. The rare `[0, 1, 1]` combination is merged into `[0, 0, 1]` during staging.

Only annotated observations are included; negative labels correspond to explicit non-reproductive annotations rather than unannotated records.

## Split design and sizes

Splits are carved deterministically by geography, taxonomy, and observer (`recordedBy`) and frozen in [`manifests/gbif_cv_pheno_v1_splits.parquet`](../manifests/gbif_cv_pheno_v1_splits.parquet) (**295,722** total assignments):

- **Geographic bands (`distance2Montreal`):** core splits draw from `< 400 km` around Montréal (spanning Vermont, Massachusetts, New York, Québec, New Hampshire, Ontario, Maine, Connecticut, Rhode Island, and Pennsylvania). Four concentric distance bands with buffer gaps form geographic challenge splits (`test_geo_1`: 500–600 km, `test_geo_2`: 650–900 km, `test_geo_3`: 1000–1300 km, `test_geo_4`: `> 1350 km`). Observers appearing in multiple bands are excluded from cross-band leakage so each band keeps only band-exclusive observers.
- **Taxonomic hold-out (`test_species`):** **26** genera with 800–1,200 observations in the core distance band (**97** species, **25,632** observations) are held out from both core splits and geographic challenge splits.
- **Observer capping and core partitioning:** core-eligible observations (`135,357`) are capped at **50 observations per observer** (`70,134` observations in `train.candidates_capped`) and partitioned with nested `StratifiedGroupKFold` (outer 10 folds seed 42, inner 5 folds seed 43, grouped by `recordedBy`, stratified by label string). Core splits have **0** overlapping observers between `train`, `val`, and `test`.

| Split | Assigned obs | Observers | Species | Flowering | Fruiting | Flower Budding | Exported obs | Exported photos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 50,886 | 4,800 | 1,139 | 60.36% | 22.68% | 14.44% | 50,763 | 82,123 |
| `val` | 11,947 | 1,203 | 835 | 60.44% | 22.25% | 14.76% | 11,928 | 19,464 |
| `test` | 7,301 | 670 | 719 | 60.18% | 23.15% | 14.57% | 7,290 | 11,564 |
| `test_geo_1` | 62,488 | 15,850 | 1,213 | 54.52% | 25.71% | 14.74% | 62,488 | – |
| `test_geo_2` | 57,631 | 13,437 | 1,146 | 58.61% | 21.66% | 13.41% | 57,631 | – |
| `test_geo_3` | 44,978 | 11,010 | 1,092 | 57.98% | 22.10% | 16.15% | 44,978 | – |
| `test_geo_4` | 34,859 | 8,768 | 1,005 | 58.72% | 26.05% | 17.90% | 34,859 | – |
| `test_species` | 25,632 | 8,361 | 97 | 68.57% | 18.79% | 19.76% | 25,632 | – |

Reconciled core photo exports (`datasets/gbif_cv_pheno/exports/v1/20261207T200641Z-0ef1771e/`) retain **69,981** observations and **113,151** JPEG photos (`medium` size), averaging ~1.62 photos per observation (median 1, max 24).

## Core label combinations

Across the `70,134` core assigned observations:

| Flowering | Fruiting | Flower Budding | Observations |
|---|---|---|---:|
| 0 | 0 | 0 | 9,393 |
| 0 | 0 | 1 | 4,223 |
| 0 | 1 | 0 | 14,186 |
| 1 | 0 | 0 | 35,160 |
| 1 | 0 | 1 | 5,470 |
| 1 | 1 | 0 | 1,220 |
| 1 | 1 | 1 | 482 |

## Photos per observation (core splits)

Across core photo-linked observations (`69,990` pre-reconciliation):

| Photos per observation | Observations |
|---|---|
| 1 | 45,648 |
| 2–5 | 23,565 |
| 6–10 | 739 |
| 11–15 | 31 |
| 16–20 | 5 |
| 21–32 | 2 |

For build, reconciliation, smoke-test (`smoke_300`), and Hugging Face packaging commands, see [GBIF dataset pipeline](gbif-dataset-pipeline.md).
