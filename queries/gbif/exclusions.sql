
ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);

CREATE SCHEMA IF NOT EXISTS exclusions;


-- exclusion set
-- photos over 10
-- has no coordinate
-- hasGeospatialIssues
-- coordinate unertainty over 50m

CREATE OR REPLACE TABLE exclusions.occurence AS
SELECT
    o.gbifID,
    concat_ws(', ',
        CASE WHEN o.hasCoordinate = 'false' THEN 'noCoordinates' END,
        CASE WHEN o.hasGeospatialIssues = 'true' THEN 'hasGeospatialIssues' END,
        CASE WHEN o.coordinateUncertaintyInMeters::FLOAT > 50 THEN 'coordUncertainty' END,
        CASE WHEN o.taxonRank NOT IN ('SPECIES','SUBSPECIES') THEN 'taxonRank' END,
        CASE WHEN p.photo_count > 10 THEN 'high_photo_count' END
    ) AS rules_failed
FROM source.main.occurrence o
LEFT JOIN raw.photo_per_obs p ON p.gbifID = o.gbifID
WHERE o.hasCoordinate = 'false'
   OR o.hasGeospatialIssues = 'true'
   OR o.coordinateUncertaintyInMeters::FLOAT > 50
   OR p.photo_count > 10
   OR o.taxonRank NOT IN ('SPECIES','SUBSPECIES');


-- taxon rank not species or subspecies
-- observations less than 100

CREATE OR REPLACE TABLE exclusions.taxon AS
SELECT
    taxonID,
    obs_count
FROM raw.species_list
WHERE obs_count < 300
;


-- exclusion info
CREATE OR REPLACE VIEW exclusions.occurence_summary AS
SELECT rules_failed, count(*) AS n
FROM exclusions.occurence
GROUP BY rules_failed
ORDER BY n DESC;
