-- non-commercial set

ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);
INSTALL spatial;
LOAD spatial;
SET geometry_always_xy = true;

CREATE SCHEMA IF NOT EXISTS staging;

-- main table schema
CREATE OR REPLACE TABLE staging.candidates
(
    gbifID BIGINT PRIMARY KEY,
    label INT[],
    split VARCHAR,
    reproductiveCondition VARCHAR,
    license VARCHAR,
    catalogNumber BIGINT,
    "references" VARCHAR,
    recordedBy VARCHAR,
    taxonID BIGINT,
    speciesKey VARCHAR,
    genusKey VARCHAR,
    familyKey VARCHAR,
    orderKey VARCHAR,
    classKey VARCHAR,
    scientificName VARCHAR,
    genus VARCHAR,
    "family" VARCHAR,
    "order" VARCHAR,
    "class" VARCHAR,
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
    geom_laea GEOMETRY, -- transformed to match ecoregions' Lambert Azimuthal Equal Area projection
    ecoregion_1 INT,
    ecoregion_2 INT,
    ecoregion_3 INT,
    distance2Montreal DOUBLE,
    distance_bucket INT,
    test_geo_set INT,
    train_geo_set INT,
    test_species_set INT
);

-- main table
INSERT INTO staging.candidates (gbifID, label,
        reproductiveCondition,
        license,
        catalogNumber,
        "references",
        recordedBy,
        taxonID,
        speciesKey,
        genusKey,
        familyKey,
        orderKey,
        classKey,
        scientificName,
        genus,
        "family",
        "order",
        "class",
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
        geom,
        geom_laea,
        distance2Montreal,
        distance_bucket)
WITH params
AS (
    SELECT
    ST_POINT(-73.6126695851, 45.5046480626) AS montreal_point

),
base AS(
    SELECT
        o.gbifID,
        o.reproductiveCondition,
        license,
        catalogNumber,
        "references",
        recordedBy,
        o.taxonID,
        o.speciesKey,
        o.genusKey,
        o.familyKey,
        o.orderKey,
        o.classKey,
        o.scientificName,
        o.genus,
        o.family,
        o.order,
        o.class,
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
        ST_Point(
            TRY_CAST(decimalLongitude AS DOUBLE),
            TRY_CAST(decimalLatitude AS DOUBLE)
            ) AS geom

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
        lambda c: CASE
            WHEN list_contains(str_split(s, '|'), c) THEN 1
            ELSE 0
        END
    ) AS flags
FROM data, categories
), distance AS(
    SELECT
    gbifID,
    ROUND(ST_Distance_Spheroid(geom, montreal_point) / 1000,3) AS distance2Montreal
    FROM base b
    CROSS JOIN params p
)
SELECT
    b.gbifID,
    l.flags AS label,
    b.*EXCLUDE(gbifID),
    ST_Transform(
        b.geom,
        'EPSG:4326',
        '+proj=laea +lat_0=45 +lon_0=-100 +x_0=0 +y_0=0 +a=6370997 +b=6370997 +units=m +no_defs',
        always_xy := true
    ) AS geom_laea, --Lambert Azimuthal Equal Area projection
    d.distance2Montreal,
    CASE
        WHEN d.distance2Montreal < 400 THEN 0
        WHEN d.distance2Montreal BETWEEN 500 AND 600 THEN 1
        WHEN d.distance2Montreal BETWEEN 650 AND 900 THEN 2
        WHEN d.distance2Montreal BETWEEN 1000 AND 1300 THEN 3
        WHEN d.distance2Montreal > 1350 THEN 4
        ELSE NULL
    END as distance_bucket
FROM base b
JOIN labels l
    ON l.gbifID = b.gbifID
JOIN distance d
    ON d.gbifID = b.gbifID
ON CONFLICT (gbifID) DO NOTHING;


CREATE OR REPLACE TABLE staging.observers(
    recordedBy VARCHAR PRIMARY KEY,
    geo_set_train BOOL,
    geo_set_1 BOOL,
    geo_set_2 BOOL,
    geo_set_3 BOOL,
    geo_set_4 BOOL,
    species_set BOOL
);




-- PREPARE GEO SETS


-- insert which observer has obs in the test sets
INSERT INTO staging.observers
(recordedBy, geo_set_train, geo_set_1, geo_set_2, geo_set_3, geo_set_4)
SELECT
    DISTINCT "recordedBy",
    BOOL_OR(distance_bucket = 0) OVER (PARTITION BY "recordedBy") AS geo_set_train,
    BOOL_OR(distance_bucket = 1) OVER (PARTITION BY "recordedBy") AS geo_set_1,
    BOOL_OR(distance_bucket = 2) OVER (PARTITION BY "recordedBy") AS geo_set_2,
    BOOL_OR(distance_bucket = 3) OVER (PARTITION BY "recordedBy") AS geo_set_3,
    BOOL_OR(distance_bucket = 4) OVER (PARTITION BY "recordedBy") AS geo_set_4,
FROM staging.candidates
ON CONFLICT (recordedBy) DO NOTHING;


-- how many observation in each sets survives after removing observations from observers in other sets
CREATE OR REPLACE TABLE staging.geo_obv_grouped_obs AS
SELECT
    COUNT(*) FILTER (WHERE c.distance_bucket = 0) AS train_n,
    COUNT(*) FILTER (
        WHERE o.geo_set_train
          AND NOT (o.geo_set_1 OR o.geo_set_2 OR o.geo_set_3 OR o.geo_set_4)

    ) AS train_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 1) AS test_1,
    COUNT(*) FILTER (
        WHERE o.geo_set_1
          AND NOT (o.geo_set_train OR o.geo_set_2 OR o.geo_set_3 OR o.geo_set_4)


    ) AS geo_set_1_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 2) AS test_2,
    COUNT(*) FILTER (
        WHERE o.geo_set_2
          AND NOT (o.geo_set_train OR o.geo_set_1 OR o.geo_set_3 OR o.geo_set_4)


    ) AS geo_set_2_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 3) AS test_3,
    COUNT(*) FILTER (
        WHERE o.geo_set_3
          AND NOT (o.geo_set_train OR o.geo_set_1 OR o.geo_set_2 OR o.geo_set_4)


    ) AS geo_set_3_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 4) AS test_4,
    COUNT(*) FILTER (
        WHERE o.geo_set_4
          AND NOT (o.geo_set_train OR o.geo_set_1 OR o.geo_set_2 OR o.geo_set_3)


    ) AS geo_set_4_only_rows
FROM staging.candidates AS c
JOIN staging.observers AS o
  ON o."recordedBy" = c."recordedBy";


-- update candidates with same rules for geo sets
UPDATE staging.candidates AS c
SET
    test_geo_set = g.test_buckets,
    train_geo_set = g.train_bucket

FROM (
    SELECT
        "recordedBy",
        CASE
            WHEN geo_set_1
             AND NOT (geo_set_train OR geo_set_2 OR geo_set_3 OR geo_set_4) THEN 1
            WHEN geo_set_2
             AND NOT (geo_set_train OR geo_set_1 OR geo_set_3 OR geo_set_4) THEN 2
            WHEN geo_set_3
             AND NOT (geo_set_train OR geo_set_1 OR geo_set_2 OR geo_set_4) THEN 3
            WHEN geo_set_4
             AND NOT (geo_set_train OR geo_set_1 OR geo_set_2 OR geo_set_3) THEN 4
            ELSE NULL
        END AS test_buckets,
        CASE
            WHEN geo_set_train
             AND NOT (geo_set_1 OR geo_set_2 OR geo_set_3 OR geo_set_4) THEN 1
        END AS train_bucket
    FROM staging.observers
) AS g
WHERE c."recordedBy" = g."recordedBy";

SELECT test_geo_set, COUNT(*)
FROM staging.candidates
GROUP BY test_geo_set
ORDER BY test_geo_set;

SELECT train_geo_set, COUNT(*)
FROM staging.candidates
GROUP BY train_geo_set
