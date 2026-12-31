-- Reporting schemas, macros, and summary views for benchmark evaluations.
-- Target DB: data/model_evaluations.duckdb (run from repository root).

CREATE SCHEMA IF NOT EXISTS lift;
CREATE SCHEMA IF NOT EXISTS ws;
CREATE SCHEMA IF NOT EXISTS results;
CREATE SCHEMA IF NOT EXISTS plot;

-- Within-species macro metric pivoted across evaluation splits
CREATE OR REPLACE MACRO within_species_metric_macro(metric) AS TABLE
WITH class_scores AS (
    SELECT
        model_name,
        split,
        class_name,
        AVG(metric) AS class_metric
    FROM within_species_evaluation
    GROUP BY model_name, split, class_name
),
macro_scores AS (
    SELECT
        model_name,
        split,
        AVG(class_metric) AS metric_macro
    FROM class_scores
    GROUP BY model_name, split
)
PIVOT macro_scores
ON split IN (
    'test', 'test_species',
    'test_geo_1', 'test_geo_2', 'test_geo_3', 'test_geo_4'
)
USING max(metric_macro)
GROUP BY model_name;

-- Within-species per-class metric pivoted across evaluation splits
CREATE OR REPLACE MACRO within_species_metric_cls(metric, cls) AS TABLE
SELECT
    model_name,
    MAX(metric) FILTER (WHERE split = 'test')         AS test,
    MAX(metric) FILTER (WHERE split = 'test_species') AS test_species,
    MAX(metric) FILTER (WHERE split = 'test_geo_1')   AS test_geo_1,
    MAX(metric) FILTER (WHERE split = 'test_geo_2')   AS test_geo_2,
    MAX(metric) FILTER (WHERE split = 'test_geo_3')   AS test_geo_3,
    MAX(metric) FILTER (WHERE split = 'test_geo_4')   AS test_geo_4
FROM within_species_evaluation
WHERE class_name = cls
GROUP BY model_name;

-- Within-species summary views
CREATE OR REPLACE VIEW ws.pr_auc_macro AS
SELECT *
FROM within_species_metric_macro(within_species_pr_auc);

CREATE OR REPLACE VIEW ws.pr_norm_excess_macro AS
SELECT *
FROM within_species_metric_macro(within_species_pr_norm_excess);

CREATE OR REPLACE VIEW ws.pr_norm_excess_Flowering AS
SELECT *
FROM within_species_metric_cls(within_species_pr_norm_excess, 'Flowering');

CREATE OR REPLACE VIEW ws.pr_norm_excess_Fruiting AS
SELECT *
FROM within_species_metric_cls(within_species_pr_norm_excess, 'Fruiting');

CREATE OR REPLACE VIEW ws.pr_norm_excess_Flower_Budding AS
SELECT *
FROM within_species_metric_cls(within_species_pr_norm_excess, 'Flower_Budding');

-- Paired within-species deltas between two models
CREATE OR REPLACE MACRO model_deltas(cv_model, base_model) AS TABLE
WITH class_scores AS (
    SELECT
        model_name,
        split,
        class_name,
        AVG(within_species_pr_auc) AS pr_auc,
        AVG(within_species_pr_norm_excess) AS norm_excess
    FROM within_species_evaluation
    GROUP BY model_name, split, class_name
),
macro_scores AS (
    SELECT
        model_name,
        split,
        AVG(pr_auc) AS macro_pr_auc,
        AVG(norm_excess) AS macro_norm_excess
    FROM class_scores
    GROUP BY model_name, split
)
SELECT
    cv.split,
    cv.macro_pr_auc - base.macro_pr_auc AS macro_pr_auc_delta,
    cv.macro_norm_excess - base.macro_norm_excess AS macro_norm_excess_delta
FROM macro_scores AS cv
JOIN macro_scores AS base
    ON cv.split = base.split
WHERE cv.model_name = cv_model
    AND base.model_name = base_model
ORDER BY cv.split;

-- Pixel-lift and finalist comparison views
CREATE OR REPLACE VIEW lift.pixel_lift_bioclip2 AS
SELECT *
FROM model_deltas('plant_pheno_bioclip2', 'baseline_gbm');

CREATE OR REPLACE VIEW lift.pixel_lift_dinov3 AS
SELECT *
FROM model_deltas('plant_pheno_dinov3', 'baseline_gbm');

CREATE OR REPLACE VIEW lift.bioclip2_dinov3_lift AS
SELECT *
FROM model_deltas('plant_pheno_bioclip2', 'plant_pheno_dinov3');

-- Final pooled + within-species summary table macro
CREATE OR REPLACE MACRO final_results_per_class(metric) AS TABLE
WITH pooled_by_split AS (
    -- Average across seeds first so each geo split gets equal weight
    SELECT
        model_name,
        split,
        AVG(metric) AS metric_macro
    FROM main.model_evaluations
    WHERE split != 'val'
    GROUP BY model_name, split
),
pooled AS (
    SELECT
        model_name,
        AVG(metric_macro) FILTER (WHERE split = 'test')         AS pooled_test,
        AVG(metric_macro) FILTER (WHERE split LIKE 'test_geo_%') AS pooled_geo_ood,
        AVG(metric_macro) FILTER (WHERE split = 'test_species') AS pooled_test_species
    FROM pooled_by_split
    GROUP BY model_name
),
within_sp AS (
    SELECT
        model_name,
        test                                                       AS ws_test,
        (test_geo_1 + test_geo_2 + test_geo_3 + test_geo_4) / 4.0 AS ws_geo_ood,
        test_species                                               AS ws_test_species
    FROM query_table('ws.' || metric::VARCHAR)
)
SELECT
    p.model_name,
    ROUND(p.pooled_test, 3)         AS pooled_test,
    ROUND(p.pooled_geo_ood, 3)      AS pooled_geo_ood,
    ROUND(p.pooled_test_species, 3) AS pooled_test_species,
    COALESCE(ROUND(w.ws_test, 3), 0.0)         AS ws_test,
    COALESCE(ROUND(w.ws_geo_ood, 3), 0.0)      AS ws_geo_ood,
    COALESCE(ROUND(w.ws_test_species, 3), 0.0) AS ws_test_species
FROM pooled p
LEFT JOIN within_sp w USING (model_name)
ORDER BY CASE p.model_name
    WHEN 'baseline_global'   THEN 1
    WHEN 'baseline_species'  THEN 2
    WHEN 'baseline_gbm'      THEN 3
    WHEN 'plant_pheno_dinov3'   THEN 4
    WHEN 'plant_pheno_bioclip2' THEN 5
    ELSE 99
END;
