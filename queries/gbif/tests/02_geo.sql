



-- GEO TEST SETS


-- test set 4
CREATE OR REPLACE TABLE tests.geo4_candidates AS
SELECT * FROM geo_test_set(4);

-- label distribution
CREATE OR REPLACE VIEW tests.geo4_candidates_label_hist AS
SELECT * FROM histogram(tests.geo4_candidates, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE tests.geo4_candidates_stats AS
SELECT * FROM test_set_stats('tests.geo4_candidates');

-- test set 3
CREATE OR REPLACE TABLE tests.geo3_candidates AS
SELECT * FROM geo_test_set(3);

-- label distribution
CREATE OR REPLACE VIEW tests.geo3_candidates_label_hist AS
SELECT * FROM histogram(tests.geo3_candidates, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE tests.geo3_candidates_stats AS
SELECT * FROM test_set_stats('tests.geo3_candidates');

-- test set 2
CREATE OR REPLACE TABLE tests.geo2_candidates AS
SELECT * FROM geo_test_set(2);

-- label distribution
CREATE OR REPLACE VIEW tests.geo2_candidates_label_hist AS
SELECT * FROM histogram(tests.geo2_candidates, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE tests.geo2_candidates_stats AS
SELECT * FROM test_set_stats('tests.geo2_candidates');

-- test set 1
CREATE OR REPLACE TABLE tests.geo1_candidates AS
SELECT * FROM geo_test_set(1);

-- label distribution
CREATE OR REPLACE VIEW tests.geo1_candidates_label_hist AS
SELECT * FROM histogram(tests.geo1_candidates, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE tests.geo1_candidates_stats AS
SELECT * FROM test_set_stats('tests.geo1_candidates');


SELECT test_geo_set, COUNT(*)
FROM staging.candidates
GROUP BY test_geo_set
ORDER BY test_geo_set;

SELECT test_species_set, COUNT(*)
FROM staging.candidates
GROUP BY test_species_set
