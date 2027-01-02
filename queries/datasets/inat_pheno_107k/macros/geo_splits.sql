-- Helper macro for materializing concentric Montreal geographic OOD candidate buckets.
-- Bound to staging.candidates, so run during `stage` after staging/02_main.sql.

CREATE OR REPLACE MACRO geo_test_set(bucket) AS TABLE
SELECT
    gbifID,
    label,
    'test_geo_' || bucket AS split,
    *EXCLUDE("gbifID", label)
FROM staging.candidates
WHERE test_geo_set = bucket;
