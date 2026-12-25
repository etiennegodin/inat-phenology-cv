-- Materialize final benchmark result views and export CSVs to results/.
-- Target DB: data/model_evaluations.duckdb (run from repository root after 01_eval_macros_and_views.sql).

CREATE OR REPLACE VIEW results.pr_norm_excess_macro AS
SELECT * FROM final_results_per_class(pr_norm_excess_macro);
COPY results.pr_norm_excess_macro TO 'results/pr_norm_excess_macro.csv';

CREATE OR REPLACE VIEW results.pr_auc_macro AS
SELECT * FROM final_results_per_class(pr_auc_macro);
COPY results.pr_auc_macro TO 'results/pr_auc_macro.csv';

CREATE OR REPLACE VIEW results.pr_norm_excess_Flowering AS
SELECT * FROM final_results_per_class(pr_norm_excess_Flowering);
COPY results.pr_norm_excess_Flowering TO 'results/pr_norm_excess_Flowering.csv';

CREATE OR REPLACE VIEW results.pr_norm_excess_Fruiting AS
SELECT * FROM final_results_per_class(pr_norm_excess_Fruiting);
COPY results.pr_norm_excess_Fruiting TO 'results/pr_norm_excess_Fruiting.csv';

CREATE OR REPLACE VIEW results.pr_norm_excess_Flower_Budding AS
SELECT * FROM final_results_per_class(pr_norm_excess_Flower_Budding);
COPY results.pr_norm_excess_Flower_Budding TO 'results/pr_norm_excess_Flower_Budding.csv';
