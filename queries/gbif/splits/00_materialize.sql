CREATE SCHEMA IF NOT EXISTS dataset;

CREATE OR REPLACE TABLE dataset.split_manifest AS
SELECT
    CAST(gbifID AS BIGINT) AS gbifID,
    CAST(split AS VARCHAR) AS split
FROM sources.frozen_splits;

CREATE OR REPLACE TABLE dataset.all_splits AS
SELECT
    m.gbifID,
    c.label,
    m.split,
    c.* EXCLUDE (gbifID, label, split)
FROM dataset.split_manifest AS m
JOIN staging.candidates AS c USING (gbifID);

CREATE OR REPLACE TABLE train.main AS
SELECT *
FROM dataset.all_splits
WHERE split IN ('train', 'val', 'test');

CREATE OR REPLACE TABLE tests.geo1 AS
SELECT *
FROM dataset.all_splits
WHERE split = 'test_geo_1';

CREATE OR REPLACE TABLE tests.geo2 AS
SELECT *
FROM dataset.all_splits
WHERE split = 'test_geo_2';

CREATE OR REPLACE TABLE tests.geo3 AS
SELECT *
FROM dataset.all_splits
WHERE split = 'test_geo_3';

CREATE OR REPLACE TABLE tests.geo4 AS
SELECT *
FROM dataset.all_splits
WHERE split = 'test_geo_4';

CREATE OR REPLACE TABLE tests.species AS
SELECT *
FROM dataset.all_splits
WHERE split = 'test_species';

CREATE OR REPLACE TABLE dataset.photo_observations AS
SELECT DISTINCT
    TRY_CAST(split_part(m.identifier, '/', -2) AS BIGINT) AS photo_id,
    s.gbifID,
    s.split
FROM sources.gbif_multimedia AS m
JOIN dataset.all_splits AS s USING (gbifID)
WHERE s.split IN ('train', 'val', 'test')
  AND m.format IN ('image/jpeg', 'image/png')
  AND split_part(m."references", '/', 3) = 'www.inaturalist.org'
  AND TRY_CAST(split_part(m.identifier, '/', -2) AS BIGINT) IS NOT NULL;

CREATE OR REPLACE TABLE dataset.photo_observations_tests AS
SELECT DISTINCT
    TRY_CAST(split_part(m.identifier, '/', -2) AS BIGINT) AS photo_id,
    s.gbifID,
    s.split
FROM sources.gbif_multimedia AS m
JOIN dataset.all_splits AS s USING (gbifID)
WHERE split IN ('test_species', 'test_geo_1', 'test_geo_2', 'test_geo_3', 'test_geo_4')
  AND m.format IN ('image/jpeg', 'image/png')
  AND split_part(m."references", '/', 3) = 'www.inaturalist.org'
  AND TRY_CAST(split_part(m.identifier, '/', -2) AS BIGINT) IS NOT NULL;


CREATE OR REPLACE VIEW dataset.train_label_hist AS
WITH train_set AS(

    SELECT * FROM dataset.all_splits WHERE split IN ('train', 'val', 'test')
)
SELECT * FROM histogram(train_set, label, bin_count := 52, technique := 'auto');
