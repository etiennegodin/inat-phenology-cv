
LOAD spatial;

-- create raw table
CREATE TABLE IF NOT EXISTS raw.ecoregions  AS
SELECT *
FROM ST_Read('/home/etienne/projects/inat-phenology-cv/data/CEC_ecoregions/terr_ecoregions_v2_level_iii_shapefile/NA_TerrEcoregions_III/data/NA_Terrestrial_Ecoregions_v2_level3.shp');


-- Spatial join: assign ecoregion codes to each candidate observation.
-- Two-pass strategy:
--   Pass 1: simplified polygons (500m tolerance) — fast, covers ~96% of points
--   Pass 2: original polygons — precise, only for the ~4% NULLs near boundaries
-- Points outside ecoregion coverage remain NULL.

-- ============================================================
-- Pass 1: Simplified geometries (fast bulk pass)
-- ============================================================
CREATE OR REPLACE TEMP TABLE ecoregions_simple AS
SELECT
    LEVEL1,
    LEVEL2,
    LEVEL3,
    ST_Simplify(geom, 500) AS geom
FROM raw.ecoregions;

UPDATE staging.candidates AS c
SET
    ecoregion_1 = TRY_CAST(e.LEVEL1 AS INTEGER),
    ecoregion_2 = TRY_CAST(list_extract(string_split(e.LEVEL2, '.'), 2) AS INTEGER),
    ecoregion_3 = TRY_CAST(list_extract(string_split(e.LEVEL3, '.'), 3) AS INTEGER)
FROM ecoregions_simple AS e
WHERE ST_CoveredBy(c.geom_laea, e.geom);

DROP TABLE IF EXISTS ecoregions_simple;

-- ============================================================
-- Pass 2: Original geometries (precise recovery for NULLs)
-- ============================================================
-- Only ~39K rows with ecoregion_1 IS NULL need the expensive check.
-- Smallest-area polygon wins when a point sits on a shared boundary.
UPDATE staging.candidates AS c
SET
    ecoregion_1 = eco.l1,
    ecoregion_2 = eco.l2,
    ecoregion_3 = eco.l3
FROM (
    SELECT
        gbifID,
        TRY_CAST(LEVEL1 AS INTEGER) AS l1,
        TRY_CAST(list_extract(string_split(LEVEL2, '.'), 2) AS INTEGER) AS l2,
        TRY_CAST(list_extract(string_split(LEVEL3, '.'), 3) AS INTEGER) AS l3
    FROM (
        SELECT
            c2."gbifID" AS gbifID,
            e.LEVEL1,
            e.LEVEL2,
            e.LEVEL3,
            ROW_NUMBER() OVER (PARTITION BY c2."gbifID" ORDER BY e.Area_SqKm ASC) AS rn
        FROM staging.candidates AS c2
        JOIN raw.ecoregions AS e
          ON ST_CoveredBy(c2.geom_laea, e.geom)
        WHERE c2.ecoregion_1 IS NULL
    )
    WHERE rn = 1
) AS eco
WHERE c."gbifID" = eco.gbifID;

-- ============================================================
-- Validation
-- ============================================================

CREATE OR REPLACE VIEW staging.ecoregions_join_stats AS
SELECT
    count(*) AS total,
    count(*) FILTER (WHERE ecoregion_1 IS NOT NULL) AS with_ecoregion,
    count(*) FILTER (WHERE ecoregion_1 IS NULL) AS without_ecoregion,
    round(100.0 * count(*) FILTER (WHERE ecoregion_1 IS NOT NULL) / count(*), 2) AS pct_matched
FROM staging.candidates;


CREATE OR REPLACE VIEW staging.ecoregions_stats AS
SELECT
    repeat('  ', (1 - GROUPING(ecoregion_1))
                 + (1 - GROUPING(ecoregion_2))
                 + (1 - GROUPING(ecoregion_3))) ||
    CASE
        WHEN GROUPING(ecoregion_1) = 1 THEN 'All ecoregions'
        WHEN GROUPING(ecoregion_2) = 1 THEN CAST(ecoregion_1 AS VARCHAR)
        WHEN GROUPING(ecoregion_3) = 1 THEN
             CAST(ecoregion_1 AS VARCHAR) || '.' || CAST(ecoregion_2 AS VARCHAR)
        ELSE CAST(ecoregion_1 AS VARCHAR) || '.' || CAST(ecoregion_2 AS VARCHAR)
             || '.' || CAST(ecoregion_3 AS VARCHAR)
    END AS ecoregion_code,
    COUNT(*) AS n_points,
    COUNT(DISTINCT "recordedBy") AS n_observers,
    COUNT(DISTINCT "taxonID") AS n_species
FROM staging.candidates
GROUP BY ROLLUP (ecoregion_1, ecoregion_2, ecoregion_3)
ORDER BY ecoregion_1 NULLS FIRST,
         ecoregion_2 NULLS FIRST,
         ecoregion_3 NULLS FIRST;


COPY staging.ecoregions_stats TO "/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/ecoregions.csv";
