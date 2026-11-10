
ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);

-- exclusion set
-- photos over 10
-- observations less than 100
-- has no coordinate
-- hasGeospatialIssues
-- taxonomicStatus not ACCEPTED
CREATE OR REPLACE TABLE raw.exclusions AS
SELECT
    o.gbifID,
    CASE
        WHEN  p.photo_count > 10  THEN 'high_photo_count'
        WHEN s.obs_count < 200 THEN  'low_obs_count'
        WHEN o.hasGeospatialIssues = TRUE THEN 'hasGeospatialIssues'
        WHEN o.hasCoordinate = FALSE THEN 'noCoordinates'
        WHEN o.taxonRank NOT IN ('SPECIES','SUBSPECIES', 'GENUS') THEN 'taxonRank'
        ELSE  NULL
    END AS "rule"

FROM source.main.occurrence o
JOIN raw.photo_per_obs p
    ON p.gbifID = o.gbifID
JOIN raw.species_list s
    ON s.taxonID = o.taxonID
WHERE p.photo_count > 10
    OR s.obs_count < 200
    OR o.hasGeospatialIssues = TRUE
    OR o.hasCoordinate = FALSE
    OR o.taxonRank NOT IN ('SPECIES','SUBSPECIES', 'GENUS')
    ;


-- exclusion info
CREATE OR REPLACE VIEW raw.exclusion_summary AS
SELECT "rule", count(*) AS n
FROM raw.exclusions
GROUP BY "rule"
ORDER BY n DESC;
