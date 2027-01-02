CREATE OR REPLACE TABLE smoke_data.photo_observations AS
WITH eligible AS (
    SELECT
        s.gbifID,
        s.label,
        row_number() OVER (
            ORDER BY md5(CAST(s.gbifID AS VARCHAR)), s.gbifID
        ) AS sample_rank
    FROM sources.smoke_candidates AS s
    WHERE s.split = 'train'
      AND EXISTS (
          SELECT 1
          FROM sources.core_photo_observations AS p
          WHERE p.gbifID = s.gbifID
            AND p.split = 'train'
      )
),
selected AS (
    SELECT
        gbifID,
        label,
        sample_rank,
        CASE
            WHEN sample_rank <= :train_size THEN 'train'
            WHEN sample_rank <= :train_size + :val_size THEN 'val'
            ELSE 'test'
        END AS smoke_split
    FROM eligible
    WHERE sample_rank <= :sample_size
)
SELECT DISTINCT
    s.gbifID,
    p.photo_id,
    s.label,
    s.smoke_split AS split
FROM selected AS s
JOIN sources.core_photo_observations AS p
  ON p.gbifID = s.gbifID
 AND p.split = 'train';
