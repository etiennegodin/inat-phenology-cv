-- mean observation per observer
CREATE OR REPLACE MACRO obv_obs_hist(input_table) AS TABLE
WITH counts AS(

SELECT
    recordedBy,
    COUNT(*) AS obs_count
FROM query_table(input_table)
GROUP BY recordedBy
),
binned AS (
  SELECT
    floor(log10(obs_count) * 4)::INTEGER AS bin
  FROM counts
  WHERE obs_count > 0
)
SELECT
  greatest(1, ceil(pow(10, bin / 4.0)))::BIGINT AS lower_bound,
  (ceil(pow(10, (bin + 1) / 4.0)) - 1)::BIGINT AS upper_bound,
  count(*) AS n_observers
FROM binned
GROUP BY bin
ORDER BY bin;

-- top 1% rows
CREATE OR REPLACE MACRO top1p_obv(input_table) AS TABLE
WITH counts AS(
    SELECT
        recordedBy,
        COUNT(*) AS obs_count
    FROM tests.geo4
    GROUP BY recordedBy
    ORDER BY obs_count DESC
)-- top 1% rows
SELECT *
FROM counts
QUALIFY row_number() OVER (ORDER BY obs_count DESC)
        <= ceil(count(*) OVER () * 0.01);
