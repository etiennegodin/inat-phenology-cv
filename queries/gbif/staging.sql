-- non-commercial set

ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);

CREATE SCHEMA IF NOT EXISTS staging;

-- main table
CREATE OR REPLACE TABLE staging.candidates
(
    gbifID BIGINT PRIMARY KEY,
    label INT[],
    reproductiveCondition VARCHAR,
    license VARCHAR,
    catalogNumber BIGINT,
    "references" VARCHAR,
    recordedBy VARCHAR,
    taxonID BIGINT,
    scientificName VARCHAR,
    endDayOfYear INT,
    year INT,
    month INT,
    day INT,
    countryCode VARCHAR,
    stateProvince VARCHAR,
    decimalLatitude DOUBLE,
    decimalLongitude DOUBLE,
    occurrenceRemarks VARCHAR,
    hasCoordinate BOOL,
    hasGeospatialIssues BOOL,
    coordinateUncertaintyInMeters BIGINT,
    taxonRank VARCHAR,
    geom GEOMETRY,
    ecoregion_1 INT,
    ecoregion_2 INT,
    ecoregion_3 INT
)

-- main table
INSERT INTO staging.candidates (gbifID, label,
        reproductiveCondition,
        license,
        catalogNumber,
        "references",
        recordedBy,
        taxonID,
        scientificName,
        endDayOfYear,
        year,
        month,
        day,
        countryCode,
        stateProvince,
        decimalLatitude,
        decimalLongitude,
        occurrenceRemarks,
        hasCoordinate,
        hasGeospatialIssues,
        coordinateUncertaintyInMeters,
        taxonRank)
WITH base AS(
    SELECT
        o.gbifID,
        o.reproductiveCondition,
        license,
        catalogNumber,
        "references",
        recordedBy,
        o.taxonID,
        o.scientificName,
        endDayOfYear,
        year,
        month,
        day,
        countryCode,
        stateProvince,
        decimalLatitude,
        decimalLongitude,
        occurrenceRemarks,
        hasCoordinate,
        hasGeospatialIssues,
        coordinateUncertaintyInMeters,
        taxonRank,
    FROM source.main.occurrence o
    WHERE o.gbifID IN (SELECT gbifID FROM raw.with_pheno) -- with annotations
    AND o.taxonID IN (SELECT taxonID FROM raw.species_list) --from raw quebec species
    AND NOT EXISTS (SELECT 1 FROM exclusions.occurence e WHERE e.gbifID = o.gbifID)
),
categories AS (
    -- Master list, in the order you want the positions to follow
    SELECT ['flowers', 'fruits or seeds', 'flower buds'] AS cats
),
data AS (
    SELECT
        gbifID,
        reproductiveCondition AS s
    FROM base
), labels AS(
SELECT
    gbifID,
    list_transform(
        cats,
        c -> CASE WHEN list_contains(str_split(s, '|'), c) THEN 1 ELSE 0 END
    ) AS flags
FROM data, categories
)
SELECT
    b.gbifID,
    l.flags AS label,
    b.*EXCLUDE(gbifID),
    g.geom

FROM base b
JOIN labels l
    ON l.gbifID = b.gbifID
ON CONFLICT (gbifID) DO NOTHING;


-- label distribution
CREATE OR REPLACE VIEW staging.label_hist AS
SELECT * FROM histogram(staging.candidates, label, bin_count := 52, technique := 'auto');

-- mean observation per observer

CREATE OR REPLACE VIEW staging.observers_observations_hist AS
WITH counts AS(

SELECT
    recordedBy,
    COUNT(*) AS obs_count
FROM staging.candidates
GROUP BY recordedBy
),
binned AS (
  SELECT
    floor(log10(obs_count) * 4)::INTEGER AS bin
  FROM counts
  WHERE obs_count > 0
)
SELECT
  greatest(1, ceil(pow(10, bin / 4.0)))::BIGINT AS lower_bound,
  (ceil(pow(10, (bin + 1) / 4.0)) - 1)::BIGINT AS upper_bound,
  count(*) AS n_observers
FROM binned
GROUP BY bin
ORDER BY bin;

CREATE OR REPLACE VIEW staging.observers_observations_stats AS
WITH
params AS(
    SELECT
        0.05 AS rho,
        44 AS cap
),
capped AS(
    SELECT *
    FROM staging.candidates
    CROSS JOIN params AS p

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY recordedBy
        ORDER BY random()
    ) <= p.cap
),
counts AS(
    SELECT
        recordedBy,
        COUNT(*) AS obs_count
    FROM capped
    GROUP BY recordedBy
    ORDER BY obs_count DESC
), top1p AS(
    -- top 1% rows
    SELECT *
    FROM counts
    QUALIFY row_number() OVER (ORDER BY obs_count DESC)
            <= ceil(count(*) OVER () * 0.01)
), top1p_sum AS(
    SELECT
        SUM(obs_count) AS top1
    FROM top1p
), stats AS(
    SELECT
        avg(obs_count) AS mean,
        max(obs_count) AS max,
        var_pop(obs_count)  AS population_variance,
        stddev_pop(obs_count) AS population_sd,
        median(obs_count) AS median,
        any_value(top1) AS top1_obs,
        any_value(top1) / SUM(obs_count) AS top1_fraction

    FROM counts
    CROSS JOIN top1p_sum
)
SELECT
    *,
    1 + rho * (mean-1) + rho * (population_variance/mean) AS DEFF
FROM stats
CROSS JOIN params


CREATE OR REPLACE VIEW staging.top1p_observers AS
WITH counts AS(
    SELECT
        recordedBy,
        COUNT(*) AS obs_count
    FROM staging.candidates
    GROUP BY recordedBy
    ORDER BY obs_count DESC
)
-- top 1% rows
SELECT *
FROM counts
QUALIFY row_number() OVER (ORDER BY obs_count DESC)
        <= ceil(count(*) OVER () * 0.01)


--ecoregions
INSTALL spatial;
LOAD spatial;

-- create raw table
CREATE TABLE raw.ecoregions AS
SELECT *
FROM ST_Read('/home/etienne/projects/inat-phenology-cv/data/CEC_ecoregions/terr_ecoregions_v2_level_iii_shapefile/NA_TerrEcoregions_III/data/NA_Terrestrial_Ecoregions_v2_level3.shp');


-- compute geom from observations
UPDATE candidates AS c
SET geom = ST_Point(
    TRY_CAST(c.decimalLongitude AS DOUBLE),
    TRY_CAST(c.decimalLatitude AS DOUBLE)
)
WHERE c.geom IS NULL;


-- geo query
UPDATE candidates AS c
SET
    ecoregion_1 = TRY_CAST(e.LEVEL1 AS INTEGER),
    ecoregion_2 = TRY_CAST(string_split(e.LEVEL2, '.')[2] AS INTEGER),
    ecoregion_3 = TRY_CAST(string_split(e.LEVEL3, '.')[3] AS INTEGER)
FROM raw.ecoregions AS e
WHERE ST_Covers(e.geom, c.geom);
;
