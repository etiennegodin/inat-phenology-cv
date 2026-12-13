

--
CREATE OR REPLACE TABLE tests.geo1 AS
-- observers did not contribute to any test sets
WITH params AS(
    SELECT
    400 as cap
),
capped AS (
    SELECT *
    FROM (
        SELECT
            c.*,
            params.cap,
            md5(CAST(c.gbifID AS VARCHAR)) AS sample_key
        FROM tests.geo1_candidates AS c
        CROSS JOIN params
    ) AS sampled
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY cap, recordedBy
        ORDER BY sample_key, gbifID
    ) <= cap
),

SELECT * FROM capped LIMIT 7300;

CREATE OR REPLACE TABLE tests.geo2 AS
-- observers did not contribute to any test sets
WITH params AS(
    SELECT
    1000 as cap
),
capped AS (
    SELECT *
    FROM (
        SELECT
            c.*,
            params.cap,
            md5(CAST(c.gbifID AS VARCHAR)) AS sample_key
        FROM tests.geo2_candidates AS c
        CROSS JOIN params
    ) AS sampled
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY cap, recordedBy
        ORDER BY sample_key, gbifID
    ) <= cap
),

SELECT * FROM capped LIMIT 7300;

CREATE OR REPLACE TABLE tests.geo3 AS
-- observers did not contribute to any test sets
WITH params AS(
    SELECT
    500 as cap
),
capped AS (
    SELECT *
    FROM (
        SELECT
            c.*,
            params.cap,
            md5(CAST(c.gbifID AS VARCHAR)) AS sample_key
        FROM tests.geo3_candidates AS c
        CROSS JOIN params
    ) AS sampled
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY cap, recordedBy
        ORDER BY sample_key, gbifID
    ) <= cap
),

SELECT * FROM capped LIMIT 7300;

CREATE OR REPLACE TABLE tests.geo4 AS
-- observers did not contribute to any test sets
WITH params AS(
    SELECT
    500 as cap
),
capped AS (
    SELECT *
    FROM (
        SELECT
            c.*,
            params.cap,
            md5(CAST(c.gbifID AS VARCHAR)) AS sample_key
        FROM tests.geo4_candidates AS c
        CROSS JOIN params
    ) AS sampled
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY cap, recordedBy
        ORDER BY sample_key, gbifID
    ) <= cap
),

SELECT * FROM capped LIMIT 7300;


CREATE OR REPLACE TABLE tests.species AS
-- observers did not contribute to any test sets
WITH params AS(
    SELECT
    500 as cap
),
capped AS (
    SELECT *
    FROM (
        SELECT
            c.*,
            params.cap,
            md5(CAST(c.gbifID AS VARCHAR)) AS sample_key
        FROM tests.species_candidates AS c
        CROSS JOIN params
    ) AS sampled
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY cap, recordedBy
        ORDER BY sample_key, gbifID
    ) <= cap
),

SELECT * FROM capped LIMIT 7300;
