

CREATE SCHEMA IF NOT EXISTS tests;

CREATE OR REPLACE TABLE tests.geo4 AS
SELECT
    gbifID,
    label,
    "recordedBy",
    geom,
    geom_laea, -- transformed to match ecoregions' Lambert Azimuthal Equal Area projection
    ecoregion_1,
    ecoregion_2,
    ecoregion_3,
    distance2Montreal,
    distance_bucket
FROM staging.candidates
WHERE test_geo_set = 4;

CREATE OR REPLACE TABLE tests.geo3 AS
SELECT
    gbifID,
    label,
    "recordedBy",
    geom,
    geom_laea, -- transformed to match ecoregions' Lambert Azimuthal Equal Area projection
    ecoregion_1,
    ecoregion_2,
    ecoregion_3,
    distance2Montreal,
    distance_bucket
FROM staging.candidates
WHERE test_geo_set = 3;

CREATE OR REPLACE TABLE tests.geo2 AS
SELECT
    gbifID,
    label,
    "recordedBy",
    geom,
    geom_laea, -- transformed to match ecoregions' Lambert Azimuthal Equal Area projection
    ecoregion_1,
    ecoregion_2,
    ecoregion_3,
    distance2Montreal,
    distance_bucket
FROM staging.candidates
WHERE test_geo_set = 2;

CREATE OR REPLACE TABLE tests.geo1 AS
SELECT
    gbifID,
    label,
    "recordedBy",
    geom,
    geom_laea, -- transformed to match ecoregions' Lambert Azimuthal Equal Area projection
    ecoregion_1,
    ecoregion_2,
    ecoregion_3,
    distance2Montreal,
    distance_bucket
FROM staging.candidates
WHERE test_geo_set = 1;
