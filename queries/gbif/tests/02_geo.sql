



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
