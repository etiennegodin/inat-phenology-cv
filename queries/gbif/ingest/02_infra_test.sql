
ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);


ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/infra_test.duckdb' AS infra_test_db;


-- train table with small subset of trai to test colab

CREATE OR REPLACE TABLE "fetch".infra_test (
    photo_id BIGINT PRIMARY KEY,
    gbifID BIGINT,
    split VARCHAR,
    "url" VARCHAR
);

INSERT INTO "fetch".infra_test (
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
                SELECT "gbifID" FROM train.main LIMIT 300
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
UPDATE "fetch".infra_test AS i
SET
    split = m.split
FROM train.main m
WHERE i."gbifID" = m."gbifID";

-- copy to outside table

CREATE OR REPLACE TABLE infra_test_db.main.to_ingest AS
SELECT
    photo_id,
    "gbifID",
    url
FROM "fetch".infra_test;


DETACH infra_test_db
