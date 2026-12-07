
ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);

ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/train_photos.duckdb' AS train_db;


CREATE SCHEMA IF NOT EXISTS "fetch";

-- table with photo per row from train set

CREATE OR REPLACE TABLE "fetch".train (
    photo_id BIGINT PRIMARY KEY,
    gbifID BIGINT,
    split VARCHAR,
    "url" VARCHAR
);

INSERT INTO "fetch".train (
    photo_id,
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
    DISTINCT(split_part("identifier", '/', -2)) AS photo_id,
    gbifID,
    identifier as "url"

FROM filtered
ORDER BY "gbifID"
ON CONFLICT (photo_id) DO NOTHING;


-- ADD SPLIT
UPDATE "fetch".train AS i
SET
    split = m.split
FROM train.main m
WHERE i."gbifID" = m."gbifID";

-- copy to outside table

CREATE OR REPLACE TABLE train_db.main.to_ingest AS
SELECT
    photo_id,
    gbifID,
    url
FROM "fetch".train;



WITH grouped AS(
    SELECT
        gbifID,
        COUNT(*
) as count,
    FROM "fetch".train
    GROUP BY "gbifID"
)
SELECT * FROM histogram(grouped, count, bin_count := 52, technique := 'auto');


DETACH train_db;

DETACH  source;
