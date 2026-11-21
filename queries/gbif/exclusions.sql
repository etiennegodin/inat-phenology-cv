
ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);

CREATE SCHEMA IF NOT EXISTS exclusions;


-- exclusion set
-- photos over 32
-- has no coordinate
-- hasGeospatialIssues
-- coordinate unertainty over 500m
-- taxonRank is not SPECIES or under
-- needs
    -- recordedBy
    -- eventDate
    -- license

-- TODO
-- same occurence
    -- same day, same observer, same plant, same place

CREATE OR REPLACE TABLE exclusions.occurence AS
SELECT
    o.gbifID,
    concat_ws(', ',
        CASE WHEN o.hasCoordinate = 'false' THEN 'noCoordinates' END,
        CASE WHEN o.hasGeospatialIssues = 'true' THEN 'hasGeospatialIssues' END,
        CASE WHEN o.coordinateUncertaintyInMeters::FLOAT > 5000 THEN 'coordUncertainty' END,
        CASE WHEN o.taxonRank NOT IN ('SPECIES','SUBSPECIES') THEN 'taxonRank' END,
        CASE WHEN p.photo_count > 32 THEN 'high_photo_count' END,
        CASE WHEN o.recordedBy IS NULL THEN 'no observer' END,
        CASE WHEN o.eventDate IS NULL THEN 'no event date' END,
        CASE WHEN  o.license IS NULL THEN 'no license' END
    ) AS rules_failed,
    o.hasCoordinate,
    o.hasGeospatialIssues,
    o.coordinateUncertaintyInMeters,
    o.taxonRank,
    p.photo_count,
    o.recordedBy,
    o.eventDate,
    o.license
FROM source.main.occurrence o
LEFT JOIN raw.photo_per_obs p ON p.gbifID = o.gbifID
WHERE o.hasCoordinate = 'false'
   OR o.hasGeospatialIssues = 'true'
   OR o.coordinateUncertaintyInMeters::FLOAT > 5000
   OR p.photo_count > 32
   OR o.taxonRank NOT IN ('SPECIES','SUBSPECIES')
   OR o.recordedBy IS NULL
   OR o.eventDate IS NULL
   OR o.license IS NULL

-- exclusion info
CREATE OR REPLACE VIEW exclusions.occurence_summary AS
SELECT rules_failed, count(*) AS n
FROM exclusions.occurence
GROUP BY rules_failed
ORDER BY n DESC;
