-- Dataset-agnostic observer distribution and Kish design-effect (DEFF) macros.
-- Uses query_table(input_table) for deferred binding so macros load before staging tables exist.

-- Log-binned observer observation-count histogram
CREATE OR REPLACE MACRO obv_obs_hist(input_table) AS TABLE
WITH counts AS (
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


-- Top 1% most prolific observers
CREATE OR REPLACE MACRO top1p_obv(input_table) AS TABLE
WITH counts AS (
    SELECT
        recordedBy,
        COUNT(*) AS obs_count
    FROM query_table(input_table)
    GROUP BY recordedBy
    ORDER BY obs_count DESC
)
SELECT *
FROM counts
QUALIFY row_number() OVER (ORDER BY obs_count DESC)
        <= ceil(count(*) OVER () * 0.01);


-- ANOVA intracluster correlation (rho) and unequal-cluster Kish design effect (DEFF)
-- across deterministic MD5 per-observer cap levels. Defaults to class_idx := 3.
CREATE OR REPLACE MACRO test_set_stats(input_table, class_idx := 3) AS TABLE
WITH caps(cap) AS (
    VALUES
    (10000),
    (5000),
    (1000),
    (900),
    (800),
    (700),
    (600),
    (500),
    (400),
    (300),
    (200),
    (100),
    (75),
    (50)
),
per_observer AS (
    -- m_i and x_i (positives) per observer, then p_i
    SELECT
        recordedBy,
        COUNT(*)                                                    AS m_i,
        SUM(label[class_idx])                                       AS x_i,
        CAST(SUM(label[class_idx]) AS DOUBLE PRECISION) / COUNT(*)  AS p_i
    FROM query_table(input_table)
    GROUP BY recordedBy
),
totals AS (
    -- k, N, overall positive rate p_bar, and sum(m_i^2)
    SELECT
        COUNT(*)                                        AS k,
        SUM(m_i)                                        AS N,
        CAST(SUM(x_i) AS DOUBLE PRECISION) / SUM(m_i)   AS p_bar,
        SUM(m_i * m_i)                                  AS sum_m2
    FROM per_observer
),
sums AS (
    -- SSB and SSW across observers
    SELECT
        SUM(po.m_i * POWER(po.p_i - t.p_bar, 2))        AS SSB,
        SUM(po.m_i * po.p_i * (1 - po.p_i))             AS SSW
    FROM per_observer po
    CROSS JOIN totals t
),
ms AS (
    -- Mean squares and m_0
    SELECT
        s.SSB / (t.k - 1)                               AS MSB,
        s.SSW / (t.N - t.k)                             AS MSW,
        (t.N - CAST(t.sum_m2 AS DOUBLE PRECISION) / t.N) / (t.k - 1) AS m0
    FROM sums s
    CROSS JOIN totals t
),
rho AS (
    SELECT
        (MSB - MSW) / (MSB + (m0 - 1) * MSW) AS p
    FROM ms
),
capped AS (
    SELECT *
    FROM (
        SELECT
            c.*,
            caps.cap,
            md5(CAST(c.gbifID AS VARCHAR) || ':' || CAST(caps.cap AS VARCHAR))
                AS sample_key
        FROM query_table(input_table) AS c
        CROSS JOIN caps
    ) AS sampled
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY cap, recordedBy
        ORDER BY sample_key, gbifID
    ) <= cap
),
counts AS (
    SELECT
        cap,
        recordedBy,
        COUNT(*) AS obs_count
    FROM capped
    GROUP BY cap, recordedBy
    ORDER BY obs_count DESC
),
top1p AS (
    SELECT *
    FROM counts
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY cap
        ORDER BY obs_count DESC
    ) <= CEIL(COUNT(*) OVER (PARTITION BY cap) * 0.01)
),
top1p_sum AS (
    SELECT
        cap,
        SUM(obs_count) AS top1
    FROM top1p
    GROUP BY cap
),
stats AS (
    SELECT
        c.cap,
        SUM(c.obs_count) AS N_capped,
        avg(c.obs_count) AS mean,
        max(c.obs_count) AS max,
        var_pop(c.obs_count) AS population_variance,
        stddev_pop(c.obs_count) AS population_sd,
        median(c.obs_count) AS median,
        t.top1 AS top1_obs,
        t.top1 / SUM(c.obs_count) AS top1_fraction
    FROM counts c
    JOIN top1p_sum t USING (cap)
    GROUP BY c.cap, t.top1
)
SELECT
    s.cap,
    s.N_capped,
    1 + r.p * (mean - 1) + r.p * (population_variance / mean) AS DEFF,
    r.p AS rho,
    s.* EXCLUDE(cap, N_capped)
FROM stats s
CROSS JOIN rho r
ORDER BY cap DESC;
