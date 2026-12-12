CREATE OR REPLACE TABLE main.photo_observations AS
SELECT DISTINCT
    CAST(photo_id AS BIGINT) AS photo_id,
    CAST(gbifID AS BIGINT) AS gbifID,
    CAST(split AS VARCHAR) AS split
FROM sources.core_photo_observations
WHERE split IN ('train', 'val', 'test');

CREATE OR REPLACE TABLE main.to_ingest AS
SELECT DISTINCT photo_id
FROM main.photo_observations;
