


CREATE OR REPLACE TABLE tests.val AS
SELECT
    gbifID,
    label,
    "recordedBy",
    test_geo_set,
    test_species_set
FROM staging.candidates
WHERE test_geo_set = 0
    AND test_species_set IS FALSE;
