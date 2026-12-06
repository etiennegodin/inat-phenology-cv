CREATE OR REPLACE TABLE main.photo_observations AS
SELECT DISTINCT
    CAST(photoID AS BIGINT) AS photoID,
    CAST(gbifID AS BIGINT) AS gbifID,
    CAST(split AS VARCHAR) AS split
FROM sources.core_photo_observations
WHERE split IN ('train', 'val', 'test');

CREATE OR REPLACE TABLE main.to_ingest AS
SELECT DISTINCT photoID
FROM main.photo_observations;
