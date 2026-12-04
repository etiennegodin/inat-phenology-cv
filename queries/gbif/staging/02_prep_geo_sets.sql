



-- PREPARE GEO SETS

-- insert which observer has obs in the test sets
INSERT INTO staging.observers
(recordedBy, geo_set_train, geo_set_1, geo_set_2, geo_set_3, geo_set_4)
SELECT
    DISTINCT "recordedBy",
    BOOL_OR(distance_bucket = 0) OVER (PARTITION BY "recordedBy") AS geo_set_train,
    BOOL_OR(distance_bucket = 1) OVER (PARTITION BY "recordedBy") AS geo_set_1,
    BOOL_OR(distance_bucket = 2) OVER (PARTITION BY "recordedBy") AS geo_set_2,
    BOOL_OR(distance_bucket = 3) OVER (PARTITION BY "recordedBy") AS geo_set_3,
    BOOL_OR(distance_bucket = 4) OVER (PARTITION BY "recordedBy") AS geo_set_4,
FROM staging.candidates
ON CONFLICT (recordedBy) DO NOTHING;


-- how many observation in each sets survives after removing observations from observers in other sets
CREATE OR REPLACE TABLE staging.geo_obv_grouped_obs AS
SELECT
    COUNT(*) FILTER (WHERE c.distance_bucket = 0) AS train_n,
    COUNT(*) FILTER (
        WHERE o.geo_set_train
          AND NOT (o.geo_set_1 OR o.geo_set_2 OR o.geo_set_3 OR o.geo_set_4)

    ) AS train_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 1) AS test_1,
    COUNT(*) FILTER (
        WHERE o.geo_set_1
          AND NOT (o.geo_set_train OR o.geo_set_2 OR o.geo_set_3 OR o.geo_set_4)


    ) AS geo_set_1_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 2) AS test_2,
    COUNT(*) FILTER (
        WHERE o.geo_set_2
          AND NOT (o.geo_set_train OR o.geo_set_1 OR o.geo_set_3 OR o.geo_set_4)


    ) AS geo_set_2_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 3) AS test_3,
    COUNT(*) FILTER (
        WHERE o.geo_set_3
          AND NOT (o.geo_set_train OR o.geo_set_1 OR o.geo_set_2 OR o.geo_set_4)


    ) AS geo_set_3_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 4) AS test_4,
    COUNT(*) FILTER (
        WHERE o.geo_set_4
          AND NOT (o.geo_set_train OR o.geo_set_1 OR o.geo_set_2 OR o.geo_set_3)


    ) AS geo_set_4_only_rows
FROM staging.candidates AS c
JOIN staging.observers AS o
  ON o."recordedBy" = c."recordedBy";


-- update candidates with same rules for geo sets
UPDATE staging.candidates AS c
SET
    test_geo_set = g.test_buckets,
    train_geo_set = g.train_bucket

FROM (
    SELECT
        "recordedBy",
        CASE
            WHEN geo_set_1
             AND NOT (geo_set_train OR geo_set_2 OR geo_set_3 OR geo_set_4) THEN 1
            WHEN geo_set_2
             AND NOT (geo_set_train OR geo_set_1 OR geo_set_3 OR geo_set_4) THEN 2
            WHEN geo_set_3
             AND NOT (geo_set_train OR geo_set_1 OR geo_set_2 OR geo_set_4) THEN 3
            WHEN geo_set_4
             AND NOT (geo_set_train OR geo_set_1 OR geo_set_2 OR geo_set_3) THEN 4
            ELSE NULL
        END AS test_buckets,
        CASE
            WHEN geo_set_train
             AND NOT (geo_set_1 OR geo_set_2 OR geo_set_3 OR geo_set_4) THEN 1
        END AS train_bucket
    FROM staging.observers
) AS g
WHERE c."recordedBy" = g."recordedBy";

SELECT test_geo_set, COUNT(*)
FROM staging.candidates
GROUP BY test_geo_set
ORDER BY test_geo_set;

SELECT train_geo_set, COUNT(*)
FROM staging.candidates
GROUP BY train_geo_set
