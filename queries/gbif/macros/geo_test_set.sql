
CREATE OR REPLACE MACRO geo_test_set(bucket) AS TABLE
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
WHERE test_geo_set = bucket;
