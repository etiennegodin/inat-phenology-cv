-- Dataset split summary card, train-overlap leakage audit, and license counts.
-- Target DB: datasets/gbif_cv_pheno/gbif_cv_pheno_v1.duckdb (run from repository root).
-- Requires the DuckDB community markdown extension for FORMAT MARKDOWN exports:
--   INSTALL markdown FROM community; LOAD markdown;

-- 1) Pre-aggregate photos to the (split, gbifID) observation grain first
--    so joining back to all_splits doesn't fan out (duplicate) observation rows.
COPY (
WITH photo_counts AS (
    SELECT
        split,
        gbifID,
        COUNT(*) AS n_photos
    FROM dataset.photo_observations
    GROUP BY split, gbifID
),
-- 2) Enrich each observation with its photo count and unpack the 1-indexed
--    DuckDB INTEGER[] label vector: [Flowering, Fruiting, Flower_Budding].
obs_enriched AS (
    SELECT
        s.split,
        s.gbifID,
        COALESCE(p.n_photos, 0) AS n_photos,
        s.recordedBy,
        s.speciesKey,
        s.ecoregion_3,
        s.label[1] AS flowering,
        s.label[2] AS fruiting,
        s.label[3] AS flower_budding
    FROM dataset.all_splits s
    LEFT JOIN photo_counts p
        ON s.split = p.split AND s.gbifID = p.gbifID
)
-- 3) Aggregate per split. AVG() on a 0/1 integer column gives the class prevalence.
SELECT
    split,
    COUNT(*)                              AS n_obs,
    SUM(n_photos)                         AS n_photos,
    ROUND(AVG(n_photos), 2)               AS photos_per_obs,
    COUNT(DISTINCT recordedBy)            AS n_observers,
    COUNT(DISTINCT speciesKey)            AS n_species,
    COUNT(DISTINCT ecoregion_3)           AS n_ecoregions_l3,
    ROUND(100.0 * AVG(flowering), 1)      AS pct_flowering,
    ROUND(100.0 * AVG(fruiting), 1)       AS pct_fruiting,
    ROUND(100.0 * AVG(flower_budding), 1) AS pct_budding
FROM obs_enriched
GROUP BY split
ORDER BY CASE split
    WHEN 'train'        THEN 1
    WHEN 'val'          THEN 2
    WHEN 'test'         THEN 3
    WHEN 'test_geo_1'   THEN 4
    WHEN 'test_geo_2'   THEN 5
    WHEN 'test_geo_3'   THEN 6
    WHEN 'test_geo_4'   THEN 7
    WHEN 'test_species' THEN 8
    ELSE 9
END
)
TO 'results/dataset_card.md' (FORMAT MARKDOWN);

-- Build the reference sets from train, then count how many distinct entities
-- in every evaluation split also appear in train.
COPY (
WITH train_sets AS (
    SELECT DISTINCT recordedBy, speciesKey, ecoregion_3
    FROM dataset.all_splits
    WHERE split = 'train'
)
SELECT
    s.split,
    COUNT(DISTINCT CASE
        WHEN s.recordedBy IN (SELECT recordedBy FROM train_sets) THEN s.recordedBy
    END) AS shared_observers_with_train,
    COUNT(DISTINCT CASE
        WHEN s.speciesKey IN (SELECT speciesKey FROM train_sets) THEN s.speciesKey
    END) AS shared_species_with_train,
    COUNT(DISTINCT CASE
        WHEN s.ecoregion_3 IN (SELECT ecoregion_3 FROM train_sets) THEN s.ecoregion_3
    END) AS shared_eco_l3_with_train
FROM dataset.all_splits s
WHERE s.split <> 'train'
GROUP BY s.split
ORDER BY CASE s.split
    WHEN 'val'          THEN 1
    WHEN 'test'         THEN 2
    WHEN 'test_geo_1'   THEN 3
    WHEN 'test_geo_2'   THEN 4
    WHEN 'test_geo_3'   THEN 5
    WHEN 'test_geo_4'   THEN 6
    WHEN 'test_species' THEN 7
    ELSE 8
END
)
TO 'results/overlap.md' (FORMAT MARKDOWN);

-- License distribution across all splits
CREATE OR REPLACE VIEW dataset.licenses_counts AS
SELECT
    license,
    COUNT(*) AS n_obs
FROM dataset.all_splits
GROUP BY license;
