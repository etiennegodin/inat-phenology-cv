

-- label distribution
CREATE OR REPLACE VIEW tests.g4_label_hist AS
SELECT * FROM histogram(tests.geo4, label, bin_count := 52, technique := 'auto');

-- mean observation per observer
CREATE OR REPLACE VIEW tests.g4_observers_observations_hist AS
WITH counts AS(

SELECT
    recordedBy,
    COUNT(*) AS obs_count
FROM tests.geo4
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


CREATE OR REPLACE VIEW tests.g4_observers_observations_stats AS
WITH
params AS(
    SELECT
        0.05 AS rho,
        70 AS cap

),
capped AS (
    SELECT *
    FROM (
        SELECT
            c.*,
            p.cap,
            random() AS sample_key
        FROM tests.geo4 AS c
        CROSS JOIN params AS p
    ) AS sampled
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY recordedBy
        ORDER BY sample_key
    ) <= cap
),
counts AS(
    SELECT
        recordedBy,
        COUNT(*) AS obs_count
    FROM capped
    GROUP BY recordedBy
    ORDER BY obs_count DESC
), top1p AS(
    -- top 1% rows
    SELECT *
    FROM counts
    QUALIFY row_number() OVER (ORDER BY obs_count DESC)
            <= ceil(count(*) OVER () * 0.01)
), top1p_sum AS(
    SELECT
        SUM(obs_count) AS top1
    FROM top1p
), stats AS(
    SELECT
        avg(obs_count) AS mean,
        max(obs_count) AS max,
        var_pop(obs_count)  AS population_variance,
        stddev_pop(obs_count) AS population_sd,
        median(obs_count) AS median,
        any_value(top1) AS top1_obs,
        any_value(top1) / SUM(obs_count) AS top1_fraction

    FROM counts
    CROSS JOIN top1p_sum
)
SELECT
    *,
    1 + rho * (mean-1) + rho * (population_variance/mean) AS DEFF
FROM stats
CROSS JOIN params;


CREATE OR REPLACE VIEW tests.g4_top1p_observers AS
WITH counts AS(
    SELECT
        recordedBy,
        COUNT(*) AS obs_count
    FROM tests.geo4
    GROUP BY recordedBy
    ORDER BY obs_count DESC
)
-- top 1% rows
SELECT *
FROM counts
QUALIFY row_number() OVER (ORDER BY obs_count DESC)
        <= ceil(count(*) OVER () * 0.01);
