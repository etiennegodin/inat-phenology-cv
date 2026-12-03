
ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);

CREATE SCHEMA IF NOT EXISTS ingest;


-- table with photo per row from train set


CREATE OR REPLACE TABLE ingest.train (
    photoID BIGINT PRIMARY KEY,
    gbifID BIGINT,
    split VARCHAR,
    "url" VARCHAR
);

INSERT INTO ingest.train (
    photoID,
    gbifID,
    "url"
)
SELECT
    split_part("identifier", '/', -2) AS photoID,
    gbifID,
    identifier as "url"

FROM source.main.multimedia
WHERE TRY_CAST("gbifID" AS BIGINT) IN (
    SELECT "gbifID" FROM train.main

    )
AND split_part(identifier, '/', -2) IS NOT NULL
ON CONFLICT (photoID) DO NOTHING;


-- ADD SPLIT
UPDATE ingest.train AS i
SET
    split = m.split
FROM train.main m
WHERE i."gbifID" = m."gbifID"
