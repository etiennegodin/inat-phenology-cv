# Dataset (`inat-plant-phenology-cc-by-nc-107k` / local `gbif_cv_pheno` v1)

Published on Hugging Face Hub as [`etiennegodin/inat-plant-phenology-cc-by-nc-107k`](https://huggingface.co/datasets/etiennegodin/inat-plant-phenology-cc-by-nc-107k).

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

From the raw archive, records are filtered via ordered DuckDB stages in [`queries/datasets/inat_pheno_107k/`](../queries/datasets/inat_pheno_107k/):

1. **Taxon scope:** restricted to **2,896** plant taxa observed in Québec (`stateProvince ILIKE 'Québec'`).
2. **Phenology annotation:** requires non-null `reproductiveCondition` (**1,456,070** records across the full polygon).
3. **Quality exclusions** (728,381 raw records flagged):
   - missing coordinates (`hasCoordinate = 'false'`) or `hasGeospatialIssues = 'true'`
   - `coordinateUncertaintyInMeters > 5000`
   - `photo_count > 32`
   - `taxonRank NOT IN ('SPECIES', 'SUBSPECIES')`
   - missing `recordedBy`, `eventDate`, or `license`
4. **Candidate pool:** **1,215,451** eligible observations in `staging.candidates`.

Multi-label targets are ordered as `[Flowering, Fruiting, Flower Budding]`, derived from GBIF `reproductiveCondition` tokens `['flowers', 'fruits or seeds', 'flower buds']`. The rare `[0, 1, 1]` combination is merged into `[0, 0, 1]` during staging.

Only annotated observations are included; negative labels correspond to explicit non-reproductive annotations (`no flowers or fruits`) rather than unannotated records.

## Split design and sizes

Splits are carved deterministically by geography, taxonomy, and observer (`recordedBy`) and frozen in [`manifests/gbif_cv_pheno_v1_splits.parquet`](../manifests/gbif_cv_pheno_v1_splits.parquet) (**295,722** candidate assignments across core + challenge pools, subsampled to **106,634** evaluation/training observations):

- **Geographic bands (`distance2Montreal`):** core splits draw from `< 400 km` around Montréal (spanning Vermont, Massachusetts, New York, Québec, New Hampshire, Ontario, Maine, Connecticut, Rhode Island, and Pennsylvania). Four concentric distance bands with buffer gaps form geographic challenge splits (`test_geo_1`: 500–600 km, `test_geo_2`: 650–900 km, `test_geo_3`: 1,000–1,300 km, `test_geo_4`: `> 1,350 km`). Observers appearing in multiple bands are excluded from cross-band leakage so core and geographic splits keep strictly disjoint observers.
- **Taxonomic hold-out (`test_species`):** **26** genera with 800–1,200 observations in the core `< 400 km` band (**97** species, **25,632** candidate observations; [`queries/datasets/inat_pheno_107k/tests/01_species.sql`](../queries/datasets/inat_pheno_107k/tests/01_species.sql)) are excluded from all core splits and geographic challenge splits. When `tests.species_candidates` is deterministically subsampled (`md5(gbifID)`) to 7,300 observations, **87** of those 97 species appear in `test_species` (the remaining 10 rare species in those genera had too few records to land in the 7,300 sample).
- **Core observer capping and partitioning:** core-eligible observations (135,357) are capped at **50 observations per observer** (`70,134` rows after observer exclusions in `train.candidates_capped`; [`queries/datasets/inat_pheno_107k/train/01_pre.sql`](../queries/datasets/inat_pheno_107k/train/01_pre.sql)) and partitioned with nested `StratifiedGroupKFold` (outer 10 folds seed 42 → 1 fold of **7,301** rows for `test`; inner 5 folds seed 43 for `val` vs. `train`, grouped by `recordedBy`). Core splits and all four geographic challenge splits have **0** overlapping observers with `train`.
- **Challenge split capping and 7,300-row subsampling:** each of the five challenge candidate pools is lightly capped per observer (400–1,000) to control cluster inflation and deterministically subsampled (`md5(gbifID)`) to **7,300 observations** to match `test` ([`queries/datasets/inat_pheno_107k/tests/03_commit.sql`](../queries/datasets/inat_pheno_107k/tests/03_commit.sql)).

| Split | Candidate pool | Applied observer cap | Eval obs | Reconciled photos | Photos/Obs | Observers | Species | Flowering | Fruiting | Flower Budding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 50,886 | 50 | 50,886 | 82,123 | 1.61 | 4,800 | 1,139 | 60.4% | 22.7% | 14.4% |
| `val` | 11,947 | 50 | 11,947 | 19,464 | 1.63 | 1,203 | 835 | 60.4% | 22.2% | 14.8% |
| `test` | 7,301 | 50 | 7,301 | 11,564 | 1.58 | 670 | 719 | 60.2% | 23.1% | 14.6% |
| `test_geo_1` | 62,488 | 400 | 7,300 | 10,661 | 1.46 | 1,855 | 679 | 54.3% | 25.1% | 13.9% |
| `test_geo_2` | 57,631 | 1,000 | 7,300 | 12,429 | 1.70 | 1,736 | 685 | 56.0% | 22.9% | 13.2% |
| `test_geo_3` | 44,978 | 500 | 7,300 | 12,780 | 1.75 | 1,465 | 678 | 59.0% | 21.0% | 15.6% |
| `test_geo_4` | 34,859 | 500 | 7,300 | 12,276 | 1.68 | 1,694 | 638 | 57.8% | 26.5% | 19.9% |
| `test_species` | 25,632 | 500 | 7,300 | 12,397 | 1.70 | 2,354 | 87 | 69.0% | 18.4% | 20.6% |

The unified reconciled snapshot (`datasets/gbif_cv_pheno/exports/v1/20261218T034240Z-6217c4a2/`) retains **173,675** unique JPEG photos (`medium` size) across all 8 splits (only 31 unavailable photos dropped during download reconciliation), averaging ~1.63 photos per observation.

### Observer capping & 7,300-row split sizing (Kish `DEFF` & standard error)

Active iNaturalist power-users can contribute thousands of correlated observations, inflating cluster variance. Using the `test_set_stats()` DuckDB macro ([`queries/common/macros/observer_stats.sql`](../queries/common/macros/observer_stats.sql)), I estimated the ANOVA intracluster correlation $\rho$ on the rarest class (`Flower_Budding`, `label[3]`) and computed the unequal-cluster **Kish design effect**:

$$\text{DEFF} = 1 + \rho\left(\bar{m} - 1 + \frac{\sigma_m^2}{\bar{m}}\right), \qquad N_{\text{eff}} = \frac{N}{\text{DEFF}}, \qquad \text{SE}(p) = \sqrt{\frac{p(1 - p)}{N_{\text{eff}}}}$$

#### 1. Why core splits needed `cap = 50` while challenge pools only needed `400–1,000`

In the core `< 400 km` pool (`train.candidates_stats`, $N = 135{,}357$, $\rho = 0.0318$), extreme power-user skew (`max = 6,461` obs/observer, top-1% of observers contributing 38.0% of rows) drove uncapped **`DEFF` to 26.88**—meaning uncapped random splits would have 27× higher variance than i.i.d. data and heavily overfit to a handful of prolific local observers. Capping core observers at **50** cut `DEFF` by **14.5× (26.88 → 1.85)** and top-1% observer share to **4.6%**:

| Core pool observer cap (`train.candidates_stats`) | `N_capped` | Kish `DEFF` | Mean obs/observer | Top-1% observer share |
| ---: | ---: | ---: | ---: | ---: |
| Uncapped (`max = 6,461`) | 135,357 | 26.88 | 20.28 | 38.0% |
| 200 | 97,257 | 3.27 | 14.57 | 13.8% |
| 100 | 86,297 | 2.42 | 12.93 | 7.8% |
| **50 (applied to core)** | **73,053** | **1.85** | **10.95** | **4.6%** |

By contrast, the five OOD challenge candidate pools already had much lower mean cluster sizes ($\bar{m} \approx 3.1\text{–}4.3$), so uncapped `DEFF` was only **2.41–5.91**. Applying lighter caps (**400–1,000**) clipped extreme single-observer outliers while preserving realistic regional observer distributions and keeping capped pool **`DEFF` below 3.2** across every split:

| Candidate pool | Uncapped `N` | $\rho$ (`Flower_Budding`) | Uncapped max obs | Uncapped `DEFF` | Applied cap | Capped pool `DEFF` | Eval `N` | Approx. $N_{\text{eff}}$ | Cluster-adj. `Budding` SE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Core `test` (`train.test_stats`) | 135,357\* | 0.0254 | 6,461\* | 26.88\* | **50** | **1.65** (realized) | 7,301 | ~4,425 | **0.53%** |
| `test_geo_1` | 62,488 | 0.0283 | 2,413 | 5.91 | **400** | **2.66** | 7,300 | ~2,740 | **0.66%** |
| `test_geo_2` | 57,631 | 0.0134 | 1,480 | 2.67 | **1,000** | **2.33** | 7,300 | ~3,130 | **0.61%** |
| `test_geo_3` | 44,978 | 0.0303 | 726 | 3.29 | **500** | **2.85** | 7,300 | ~2,560 | **0.72%** |
| `test_geo_4` | 34,859 | 0.0611 | 573 | 3.33 | **500** | **3.19** | 7,300 | ~2,290 | **0.83%** |
| `test_species` | 25,632 | 0.0269 | 469 | 2.41 | **500** | **2.41** | 7,300 | ~3,030 | **0.73%** |

*\*Uncapped statistics measured on the full `train.candidates` core pool before observer exclusions and 10-fold partitioning; `1.65` is the realized `DEFF` on the `7,301`-row `test` fold.*

#### 2. Why 7,300 observations per evaluation split?

1. **Matched to the core 10% hold-out fold:** Partitioning the `70,134` capped core observations via 10-fold `StratifiedGroupKFold` placed one fold (**7,301 observations**) into `test`, yielding $N_{\text{eff}} \approx 4{,}425$ and a cluster-adjusted prevalence SE of **0.53%** on `Flower_Budding` ($p = 14.6\%$).
2. **Bounded SE under Colab photo-download constraints:** Matching all five OOD splits to **7,300 observations** (`~11k–12.8k` photos per split, ~60k OOD photos total) kept every split's effective sample size above **$N_{\text{eff}} \approx 2{,}300$** and bounded cluster-adjusted `Flower_Budding` SE below **0.85%** (95% half-width $< \pm 1.7\%$), empirically confirmed by the tight observer-cluster bootstrap `std` (`0.0069–0.0125` on macro `pr_norm_excess` in [Benchmark Results](results.md)).

## Data licensing

Across all 106,634 observations in `dataset.licenses_counts`:

| License | Observations | Share |
| --- | ---: | ---: |
| `CC_BY_NC_4_0` | 97,655 | 91.6% |
| `CC_BY_4_0` | 5,026 | 4.7% |
| `CC0_1_0` | 3,953 | 3.7% |

Because 91.6% of v1 observations carry Non-Commercial (`CC-BY-NC-4.0`) licenses, the dataset and v1 model weights are released strictly for **non-commercial research and educational use**, with per-photo creator, source URL, and license attribution exported via `scripts/export_photo_attribution.py` into `photo_attribution.parquet`. A commercial-safe `v2` filtering strictly to `CC0`/`CC-BY` (without the Québec species filter) is tracked in Issue `#9`.

## Core label combinations

Across the 70,134 core assigned observations:

| Flowering | Fruiting | Flower Budding | Observations |
| --- | --- | --- | ---: |
| 0 | 0 | 0 | 9,393 |
| 0 | 0 | 1 | 4,223 |
| 0 | 1 | 0 | 14,186 |
| 1 | 0 | 0 | 35,160 |
| 1 | 0 | 1 | 5,470 |
| 1 | 1 | 0 | 1,220 |
| 1 | 1 | 1 | 482 |

## Photos per observation (core splits)

Across core photo-linked observations (69,990 pre-reconciliation):

| Photos per observation | Observations |
| --- | ---: |
| 1 | 45,648 |
| 2–5 | 23,565 |
| 6–10 | 739 |
| 11–15 | 31 |
| 16–20 | 5 |
| 21–32 | 2 |

For build, reconciliation, smoke-test (`smoke_300`), and Hugging Face packaging commands, see [GBIF dataset pipeline](gbif-dataset-pipeline.md).
