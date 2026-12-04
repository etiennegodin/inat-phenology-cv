
ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);

ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_fetch.duckdb' AS newdb;


CREATE SCHEMA IF NOT EXISTS "fetch";


-- table with photo per row from train set

CREATE OR REPLACE TABLE "fetch".train (
    photoID BIGINT PRIMARY KEY,
    gbifID BIGINT,
    split VARCHAR,
    "url" VARCHAR
);

INSERT INTO "fetch".train (
    photoID,
    gbifID,
    "url"
)
WITH filtered AS(
    SELECT
        *
    FROM source.main.multimedia
    WHERE format IN ('image/jpeg', 'image/png')
        AND split_part("references", '/', 3) IN ('www.inaturalist.org')
        AND "gbifID" IN (
                SELECT "gbifID" FROM train.main
            )
)
SELECT
    split_part("identifiexecute_asyncer", '/', -2) AS photoID,
    gbifID,
    identifier as "url"

FROM filtered
ORDER BY "gbifID"
ON CONFLICT (photoID) DO NOTHING;


-- ADD SPLIT
UPDATE "fetch".train AS i
SET
    split = m.split
FROM train.main m
WHERE i."gbifID" = m."gbifID";

-- copy to outside table

CREATE TABLE newdb.main.to_fetch AS
SELECT
    photoID,
    url
FROM "fetch".train LIMIT 10;



WITH grouped AS(
    SELECT
        gbifID,
        COUNT(*DETACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_fetch.duckdb' AS newdb;
) as count,
    FROM ingest.train
    GROUP BY "gbifID"
)

SELECT * FROM histogram(grouped, count, bin_count := 52, technique := 'auto');




DETACH newdb;

DETACH  source;
