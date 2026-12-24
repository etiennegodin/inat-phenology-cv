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
- **Taxonomic hold-out (`test_species`):** **26** genera with 800–1,200 observations in the core distance band (**97** species, **25,632** candidate observations) are held out from both core splits and geographic challenge splits.
- **Observer capping and core partitioning:** core-eligible observations (`135,357`) are capped at **50 observations per observer** (`70,134` observations in `train.candidates_capped`) and partitioned with nested `StratifiedGroupKFold` (outer 10 folds seed 42, inner 5 folds seed 43, grouped by `recordedBy`, stratified by label string). Core splits and all four geographic challenge splits have **0** overlapping observers with `train`.
- **Challenge split sampling (Kish `DEFF`):** each of the five challenge splits (`test_geo_1`–`test_geo_4`, `test_species`) is deterministically subsampled to **7,300 observations** to match `test` and bound cluster-adjusted standard error (see below).

| Split | Candidate pool | Eval obs | Reconciled photos | Photos/Obs | Observers | Species | Flowering | Fruiting | Flower Budding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 50,886 | 50,886 | 82,123 | 1.61 | 4,800 | 1,139 | 60.4% | 22.7% | 14.4% |
| `val` | 11,947 | 11,947 | 19,464 | 1.63 | 1,203 | 835 | 60.4% | 22.2% | 14.8% |
| `test` | 7,301 | 7,301 | 11,564 | 1.58 | 670 | 719 | 60.2% | 23.1% | 14.6% |
| `test_geo_1` | 62,488 | 7,300 | 10,661 | 1.46 | 1,855 | 679 | 54.3% | 25.1% | 13.9% |
| `test_geo_2` | 57,631 | 7,300 | 12,429 | 1.70 | 1,736 | 685 | 56.0% | 22.9% | 13.2% |
| `test_geo_3` | 44,978 | 7,300 | 12,780 | 1.75 | 1,465 | 678 | 59.0% | 21.0% | 15.6% |
| `test_geo_4` | 34,859 | 7,300 | 12,276 | 1.68 | 1,694 | 638 | 57.8% | 26.5% | 19.9% |
| `test_species` | 25,632 | 7,300 | 12,397 | 1.70 | 2,354 | 87 | 69.0% | 18.4% | 20.6% |

The unified reconciled snapshot (`datasets/gbif_cv_pheno/exports/v1/20261218T034240Z-6217c4a2/`) retains **173,675** unique JPEG photos (`medium` size) across all 8 splits (only 31 unavailable photos dropped during download reconciliation), averaging `~1.63` photos per observation.

### Observer capping & split sizing (Kish `DEFF`)

Because active iNaturalist users can contribute thousands of correlated observations, uncapped splits suffer high cluster-induced variance. Using `tests.geo1_stats` ($\rho \approx 0.0283$), we evaluated the Kish design effect (`DEFF`) across observer caps to choose a cap of **50 observations/observer** and a **7,300-observation** test-split size:

| Observer cap | Pool size (`N_capped`) | Kish `DEFF` | Mean obs/observer | Top-1% observer share |
|---:|---:|---:|---:|---:|
| Uncapped (`max=2,413`) | 62,488 | 5.91 | 3.94 | 32.0% |
| 500 | 59,562 | 2.91 | 3.76 | 28.6% |
| 200 | 56,262 | 1.98 | 3.55 | 24.4% |
| 100 | 53,358 | 1.59 | 3.37 | 20.3% |
| **50 (chosen)** | **50,050** | **1.37** | **3.16** | **15.0%** |

Capping at 50 cuts the design effect by **4.3×** while keeping `>80%` of the pool, keeping observer-cluster bootstrap CIs tight without overfitting to power-users.

## Data licensing

Across all `106,634` observations in `dataset.licenses_counts`:

| License | Observations | Share |
|---|---:|---:|
| `CC_BY_NC_4_0` | 97,655 | 91.6% |
| `CC_BY_4_0` | 5,026 | 4.7% |
| `CC0_1_0` | 3,953 | 3.7% |

Because `91.6%` of v1 observations carry Non-Commercial (`CC-BY-NC-4.0`) licenses, raw photos and v1 model weights are restricted to non-commercial research/portfolio use and are not redistributed publicly. A commercial-safe `v2` filtering strictly to `CC0`/`CC-BY` (without the Québec species filter) is tracked in Issue `#9`.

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
