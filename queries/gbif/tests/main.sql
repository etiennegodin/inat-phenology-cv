
CREATE SCHEMA IF NOT EXISTS tests;

-- SPECIES TEST SET

-- create table with stats about species obs
CREATE OR REPLACE TABLE tests.species_breakdown AS
SELECT
    "classKey",
    "orderKey",
    "familyKey",
    "genusKey",
    "speciesKey",
    any_value("scientificName") AS scientificName,
    any_value("genus") AS genus,
    any_value("family") AS family,
    any_value("order") AS order,
    any_value("class") AS class,

    COUNT(*) AS n,
    GROUPING_ID(classKey, orderKey, familyKey, genusKey, speciesKey) AS grouping_level
FROM staging.candidates
WHERE train_geo_set = 1
GROUP BY ROLLUP (classKey, orderKey, familyKey, genusKey, speciesKey)
ORDER BY classKey, orderKey, familyKey, genusKey, grouping_level, speciesKey;

--grouping_level = 0 means a species row;
--1 means a genus subtotal;
--3 means a family subtotal;
-- and 7 means the grand total


-- create rough candidates for eda

CREATE OR REPLACE VIEW tests.genus_candidates AS
SELECT s.*
FROM species_breakdown s
WHERE s.grouping_level = 1
    AND s.genusKey IN (
        SELECT
            DISTINCT genusKey,
        FROM tests.species_breakdown
        WHERE n > 500
         AND grouping_level = 1
    )
ORDER BY n DESC;


COPY tests.genus_candidates TO '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/genus_candidates_holdout.csv' (FORMAT CSV);



-- apply that range to an actual lookup table
CREATE OR REPLACE TABLE staging.species_holdout AS
SELECT
    DISTINCT "genusKey" AS genusKey,
    "class",
    "order",
    genus,
    n
FROM tests.genus_candidates
WHERE n BETWEEN 800 AND 1200
ORDER BY "class", "order", n;


-- update species set in candidates

UPDATE staging.candidates AS c
SET test_species_set = TRUE
WHERE "genusKey" IN( SELECT "genusKey" FROM staging.species_holdout)
    AND train_geo_set = 1;

-- update observer table if seen genera
UPDATE staging.observers AS c
SET species_set = FALSE;

UPDATE staging.observers
SET species_set = TRUE
WHERE "recordedBy" IN (
    SELECT "recordedBy"
    FROM  staging.candidates
    WHERE test_species_set IS TRUE
);

-- remove held out species from geo sets
UPDATE staging.candidates AS c
SET test_geo_set = NULL
WHERE "genusKey" IN (
    SELECT "genusKey"
    FROM  staging.species_holdout
);

-- create test set
CREATE OR REPLACE TABLE tests.species AS
SELECT
    gbifID,
    label,
    "recordedBy",
    "classKey",
    "orderKey",
    "familyKey",
    "genusKey",
    "speciesKey",
    test_species_set
FROM staging.candidates
WHERE test_species_set IS TRUE;

-- label distribution
CREATE OR REPLACE VIEW tests.species_label_hist AS
SELECT * FROM histogram(tests.species, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE tests.species_stats AS
SELECT * FROM test_set_stats('tests.species');

CREATE OR REPLACE VIEW tests.species_dist AS
SELECT
    COUNT(*),
    COUNT (DISTINCT "classKey"),
    COUNT (DISTINCT "orderKey"),
    COUNT (DISTINCT "familyKey"),
    COUNT (DISTINCT "genusKey"),
    COUNT (DISTINCT "speciesKey")

FROM tests.species;


-- GEO TEST SETS


-- test set 4
CREATE OR REPLACE TABLE tests.geo4 AS
SELECT * FROM geo_test_set(4);

-- label distribution
CREATE OR REPLACE VIEW tests.geo4_label_hist AS
SELECT * FROM histogram(tests.geo4, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE tests.geo4_stats AS
SELECT * FROM test_set_stats('tests.geo4');

-- test set 3
CREATE OR REPLACE TABLE tests.geo3 AS
SELECT * FROM geo_test_set(3);

-- label distribution
CREATE OR REPLACE VIEW tests.geo3_label_hist AS
SELECT * FROM histogram(tests.geo3, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE tests.geo3_stats AS
SELECT * FROM test_set_stats('tests.geo3');

-- test set 2
CREATE OR REPLACE TABLE tests.geo2 AS
SELECT * FROM geo_test_set(2);

-- label distribution
CREATE OR REPLACE VIEW tests.geo2_label_hist AS
SELECT * FROM histogram(tests.geo2, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE tests.geo2_stats AS
SELECT * FROM test_set_stats('tests.geo2');

-- test set 1
CREATE OR REPLACE TABLE tests.geo1 AS
SELECT * FROM geo_test_set(1);

-- label distribution
CREATE OR REPLACE VIEW tests.geo1_label_hist AS
SELECT * FROM histogram(tests.geo1, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE tests.geo1_stats AS
SELECT * FROM test_set_stats('tests.geo1');


SELECT test_geo_set, COUNT(*)
FROM staging.candidates
GROUP BY test_geo_set
ORDER BY test_geo_set;

SELECT test_species_set, COUNT(*)
FROM staging.candidates
GROUP BY test_species_set
