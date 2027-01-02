

CREATE OR REPLACE TABLE tests.val AS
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
    distance_bucket,
    test_species_set
FROM staging.candidates
WHERE test_geo_set = 0
    AND test_species_set IS FALSE;


-- label distribution
CREATE OR REPLACE VIEW tests.val_label_hist AS
SELECT * FROM histogram(tests.val, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE tests.val_stats AS
SELECT * FROM test_set_stats('tests.val');
