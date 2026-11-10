-- non-commercial set

ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);

CREATE SCHEMA IF NOT EXISTS staging;

-- main table
CREATE OR REPLACE TABLE staging.candidates AS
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
        taxonRank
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
    b.*EXCLUDE(gbifID)

FROM base b
JOIN labels l
    ON l.gbifID = b.gbifID;


-- wip for species observations
--no just raw count, number of positives and negatives for each class
,
species_obs AS (

SELECT
    taxonID,
    count(DISTINCT gbifID) AS obs_count
FROM base
GROUP BY taxonID
)
SELECT
    b.*

FROM base b
JOIN species_obs s
    ON s.taxonID = b.taxonID
WHERE s.obs_count > 300;
