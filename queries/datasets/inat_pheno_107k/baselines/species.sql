-- Empirical Bayes hierarchical taxonomic backoff table for inat_pheno_107k.
-- Requires bayesian_rates() from queries/common/macros/taxonomy_priors.sql
-- (auto-loaded by SQLPipelineRunner via macros_dir).

CREATE OR REPLACE TABLE baselines.species AS
WITH hyper_params AS(
  SELECT
    10 AS alpha
),
-- base table
base AS(
  SELECT
    label,
    taxonID,
    genusKey,
    familyKey,
    orderKey,
    classKey
  FROM dataset.all_splits
  WHERE split = 'train'

),
-- taxa grain base table
taxas AS (
  SELECT DISTINCT (taxonID),
  genusKey,
  familyKey,
  orderKey,
  classKey
  FROM base

),
-- taxon grain counts
taxon_counts AS (
    SELECT
        taxonID,
        genusKey,
        familyKey,
        orderKey,
        classKey,
        COUNT(*) AS taxon_obs_count,
        COUNT(*) FILTER (WHERE label[1] = 1) AS pos_1,
        COUNT(*) FILTER (WHERE label[2] = 1) AS pos_2,
        COUNT(*) FILTER (WHERE label[3] = 1) AS pos_3
    FROM base
    GROUP BY taxonID, genusKey, familyKey, orderKey, classKey
),

-- counts and pos_counts
counts AS (
    SELECT
        taxonID,
        genusKey,
        familyKey,
        orderKey,
        classKey,
        taxon_obs_count,
        [pos_1, pos_2, pos_3] AS taxon_pos_counts,

        SUM(taxon_obs_count) OVER (PARTITION BY genusKey) AS genus_obs_count,
        [
            SUM(pos_1) OVER (PARTITION BY genusKey),
            SUM(pos_2) OVER (PARTITION BY genusKey),
            SUM(pos_3) OVER (PARTITION BY genusKey)
        ] AS genus_pos_counts,

        SUM(taxon_obs_count) OVER (PARTITION BY familyKey) AS family_obs_count,
        [
            SUM(pos_1) OVER (PARTITION BY familyKey),
            SUM(pos_2) OVER (PARTITION BY familyKey),
            SUM(pos_3) OVER (PARTITION BY familyKey)
        ] AS family_pos_counts,

        SUM(taxon_obs_count) OVER (PARTITION BY orderKey) AS order_obs_count,
        [
            SUM(pos_1) OVER (PARTITION BY orderKey),
            SUM(pos_2) OVER (PARTITION BY orderKey),
            SUM(pos_3) OVER (PARTITION BY orderKey)
        ] AS order_pos_counts,

        SUM(taxon_obs_count) OVER (PARTITION BY classKey) AS class_obs_count,
        [
            SUM(pos_1) OVER (PARTITION BY classKey),
            SUM(pos_2) OVER (PARTITION BY classKey),
            SUM(pos_3) OVER (PARTITION BY classKey)
        ] AS class_pos_counts
    FROM taxon_counts
),

--global rate
global_rate AS(
SELECT
  p_global
FROM baselines.global
),
-- bayesian shunken rates
rates AS(
  SELECT
    taxonID,
    genusKey,
    familyKey,
    orderKey,
    classKey,
    -- class
    bayesian_rates(class_pos_counts, gl.p_global, class_obs_count, hp.alpha) AS class_rate,
    -- order
    bayesian_rates(order_pos_counts, class_rate, order_obs_count, hp.alpha)  AS order_rate,
    -- family
    bayesian_rates(family_pos_counts, order_rate, family_obs_count, hp.alpha)   AS family_rate,
    --genus
     bayesian_rates(genus_pos_counts, family_rate, genus_obs_count, hp.alpha)   AS genus_rate,
    --species
     bayesian_rates(taxon_pos_counts, genus_rate, taxon_obs_count, hp.alpha)   AS taxon_rate,

  FROM counts
  CROSS JOIN baselines.global gl
  CROSS JOIN hyper_params hp
),

-- Deduplicate rates into one lookup CTE per rank using DISTINCT ON, then LEFT JOIN each rank on its own key
-- for zero fan-out and clean fallback (taxon -> genus -> family -> order -> class) for unseen species.

species_rates  AS (SELECT DISTINCT ON (taxonID)  taxonID,  taxon_rate  FROM rates),
genus_rates  AS (SELECT DISTINCT ON (genusKey)  genusKey,  genus_rate  FROM rates),
family_rates AS (SELECT DISTINCT ON (familyKey) familyKey, family_rate FROM rates),
order_rates  AS (SELECT DISTINCT ON (orderKey)  orderKey,  order_rate  FROM rates),
class_rates  AS (SELECT DISTINCT ON (classKey)  classKey,  class_rate  FROM rates)

SELECT
  t.*,
  gl.p_global,
  cl.class_rate,
  o.order_rate,
  fl.family_rate,
  gn.genus_rate,
  sp.taxon_rate
FROM taxas t
CROSS JOIN global_rate gl
LEFT JOIN class_rates cl ON cl.classKey = t.classKey
LEFT JOIN order_rates o ON o.orderKey = t.orderKey
LEFT JOIN family_rates fl ON fl.familyKey = t.familyKey
LEFT JOIN genus_rates gn ON gn.genusKey = t.genusKey
LEFT JOIN species_rates sp ON sp.taxonID = t.taxonID

ORDER BY taxonID DESC;

SELECT * FROM baselines.species
