
CREATE SCHEMA IF NOT EXISTS train;

CREATE OR REPLACE TABLE train.all AS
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
CREATE OR REPLACE VIEW train.all_label_hist AS
SELECT * FROM histogram(train.all, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE train.all_stats AS
SELECT * FROM test_set_stats('train.all');



CREATE OR REPLACE TABLE train.all_capped AS
-- observers did not contribute to any test sets
WITH params AS(
    SELECT
    300 as cap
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
CREATE OR REPLACE VIEW train.all_capped_label_hist AS
SELECT * FROM histogram(train.all_capped, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE train.all_capped_stats AS
SELECT * FROM test_set_stats('train.all_capped');


SELECT
    split,
    COUNT(*)
FROM train.split
GROUP BY split
