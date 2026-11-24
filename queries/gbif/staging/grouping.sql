

CREATE OR REPLACE TABLE staging.geo_observers AS
SELECT
    DISTINCT "recordedBy",
    BOOL_OR(distance_bucket = 0) OVER (PARTITION BY "recordedBy") AS bucket_train,
    BOOL_OR(distance_bucket = 1) OVER (PARTITION BY "recordedBy") AS bucket_1,
    BOOL_OR(distance_bucket = 2) OVER (PARTITION BY "recordedBy") AS bucket_2,
    BOOL_OR(distance_bucket = 3) OVER (PARTITION BY "recordedBy") AS bucket_3,
    BOOL_OR(distance_bucket = 4) OVER (PARTITION BY "recordedBy") AS bucket_4
FROM staging.candidates;

-- how many observation in each sets survives after removing observations from observers in other sets

CREATE OR REPLACE TABLE staging.geo_grouped_observations AS
SELECT
    COUNT(*) FILTER (WHERE c.distance_bucket = 0) AS train_n,
    COUNT(*) FILTER (
        WHERE o.bucket_train
          AND NOT (o.bucket_1 OR o.bucket_2 OR o.bucket_3 OR o.bucket_4)
    ) AS train_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 1) AS test_1,
    COUNT(*) FILTER (
        WHERE o.bucket_1
          AND NOT (o.bucket_train OR o.bucket_2 OR o.bucket_3 OR o.bucket_4)
    ) AS bucket_1_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 2) AS test_2,
    COUNT(*) FILTER (
        WHERE o.bucket_2
          AND NOT (o.bucket_train OR o.bucket_1 OR o.bucket_3 OR o.bucket_4)
    ) AS bucket_2_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 3) AS test_3,
    COUNT(*) FILTER (
        WHERE o.bucket_3
          AND NOT (o.bucket_train OR o.bucket_1 OR o.bucket_2 OR o.bucket_4)
    ) AS bucket_3_only_rows,

    COUNT(*) FILTER (WHERE c.distance_bucket = 4) AS test_4,
    COUNT(*) FILTER (
        WHERE o.bucket_4
          AND NOT (o.bucket_train OR o.bucket_1 OR o.bucket_2 OR o.bucket_3)
    ) AS bucket_4_only_rows
FROM staging.candidates AS c
JOIN staging.geo_observers AS o
  ON o."recordedBy" = c."recordedBy";


UPDATE staging.candidates AS c
SET test_geo_set = g.exclusive_bucket
FROM (
    SELECT
        "recordedBy",
        CASE
            WHEN bucket_train
             AND NOT (bucket_1 OR bucket_2 OR bucket_3 OR bucket_4) THEN 0
            WHEN bucket_1
             AND NOT (bucket_train OR bucket_2 OR bucket_3 OR bucket_4) THEN 1
            WHEN bucket_2
             AND NOT (bucket_train OR bucket_1 OR bucket_3 OR bucket_4) THEN 2
            WHEN bucket_3
             AND NOT (bucket_train OR bucket_1 OR bucket_2 OR bucket_4) THEN 3
            WHEN bucket_4
             AND NOT (bucket_train OR bucket_1 OR bucket_2 OR bucket_3) THEN 4
            ELSE NULL
        END AS exclusive_bucket
    FROM staging.geo_observers
) AS g
WHERE c."recordedBy" = g."recordedBy";


SELECT test_geo_set, COUNT(*)
FROM staging.candidates
GROUP BY test_geo_set
ORDER BY test_geo_set;
