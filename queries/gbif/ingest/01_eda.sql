
ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);


CREATE OR REPLACE VIEW ingest.format AS
SELECT
    format,
    COUNT(*),
    any_value("identifier"),
    any_value("references")
FROM source.main.multimedia
GROUP BY format;

CREATE VIEW ingest.identifier AS
WITH iden AS (

    SELECT
        gbifID,
        "references",
        split_part("references", '/', 3) AS id,
    FROM source.main.multimedia
)
SELECT
    id,
    COUNT(*),
    any_value("references")
FROM iden
GROUP BY id;


-- filter photos, ingest
--merge back with observation in sets
--filter out observations with missing photos
--report n
