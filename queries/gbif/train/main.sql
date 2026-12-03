
CREATE SCHEMA IF NOT EXISTS train;

CREATE OR REPLACE TABLE train.candidates AS
-- observers did not contribute to any test sets
WITH observers_kept AS(
    SELECT "recordedBy"
    FROM staging.observers
    WHERE geo_set_1 = FALSE
        AND geo_set_1 = FALSE
        AND geo_set_2 = FALSE
        AND geo_set_3 = FALSE
        AND geo_set_4 = FALSE
        AND species_set = FALSE
)
SELECT
    gbifID,
    label,
    'train_candidate' AS split,
    *EXCLUDE("gbifID", label),

FROM staging.candidates

WHERE train_geo_set = 1
    AND test_species_set IS NULL
    AND "recordedBy" NOT IN ( SELECT * FROM observers_kept);

-- label distribution
CREATE OR REPLACE VIEW train.candidates_label_hist AS
SELECT * FROM histogram(train.candidates, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE train.candidates_stats AS
SELECT * FROM test_set_stats('train.candidates');



CREATE OR REPLACE TABLE train.candidates_capped AS
-- observers did not contribute to any test sets
WITH params AS(
    SELECT
    50 as cap
),
capped AS (
    SELECT *
    FROM (
        SELECT
            c.*,
            params.cap,
            random() AS sample_key
        FROM staging.candidates AS c
        CROSS JOIN params
    ) AS sampled
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY cap, recordedBy
        ORDER BY sample_key
    ) <= cap
),
observers_kept AS(
    SELECT "recordedBy"
    FROM staging.observers
    WHERE geo_set_1 = FALSE
        AND geo_set_1 = FALSE
        AND geo_set_2 = FALSE
        AND geo_set_3 = FALSE
        AND geo_set_4 = FALSE
        AND species_set = FALSE
)
SELECT
    gbifID,
    label,
    'train_candidate' AS split,
    *EXCLUDE("gbifID", label),

FROM capped

WHERE train_geo_set = 1
    AND test_species_set IS NULL
    AND "recordedBy" NOT IN ( SELECT * FROM observers_kept);

-- label distribution
CREATE OR REPLACE VIEW train.candidates_capped_label_hist AS
SELECT * FROM histogram(train.candidates_capped, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE train.candidates_capped_stats AS
SELECT * FROM test_set_stats('train.candidates_capped');


-- train

CREATE OR REPLACE TABLE train.train AS
SELECT *
FROM train.split
WHERE split = 'train'

CREATE OR REPLACE VIEW train.train_label_hist AS
SELECT * FROM histogram(train.train, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE train.train_stats AS
SELECT * FROM test_set_stats('train.train');

-- val
CREATE OR REPLACE TABLE train.val AS
SELECT *
FROM train.split
WHERE split = 'val'

CREATE OR REPLACE VIEW train.val_label_hist AS
SELECT * FROM histogram(train.val, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE train.val_stats AS
SELECT * FROM test_set_stats('train.val');


-- test

CREATE OR REPLACE TABLE train.test AS
SELECT *
FROM train.split
WHERE split = 'test'

CREATE OR REPLACE VIEW train.test_label_hist AS
SELECT * FROM histogram(train.test, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE train.test_stats AS
SELECT * FROM test_set_stats('train.test');
