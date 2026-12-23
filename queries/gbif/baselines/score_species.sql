WITH
  sp AS (SELECT DISTINCT ON (taxonID)   taxonID,   taxon_rate  FROM baselines.species),
  gn AS (SELECT DISTINCT ON (genusKey)  genusKey,  genus_rate  FROM baselines.species),
  fl AS (SELECT DISTINCT ON (familyKey) familyKey, family_rate FROM baselines.species),
  od AS (SELECT DISTINCT ON (orderKey)  orderKey,  order_rate  FROM baselines.species),
  cl AS (SELECT DISTINCT ON (classKey)  classKey,  class_rate  FROM baselines.species),
  gl AS (SELECT p_global FROM baselines.global)
SELECT
    e.gbifID,
    e.split,
    e.label AS y_true,
    COALESCE(
        sp.taxon_rate,
        gn.genus_rate,
        fl.family_rate,
        od.order_rate,
        cl.class_rate,
        gl.p_global
    ) AS y_prob
FROM dataset.all_splits e
LEFT JOIN sp ON e.taxonID   = sp.taxonID
LEFT JOIN gn ON e.genusKey  = gn.genusKey
LEFT JOIN fl ON e.familyKey = fl.familyKey
LEFT JOIN od ON e.orderKey  = od.orderKey
LEFT JOIN cl ON e.classKey  = cl.classKey
CROSS JOIN gl
WHERE e.split != 'train';
