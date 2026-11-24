
CREATE OR REPLACE TABLE tests.species_breakdown AS
SELECT
    "familyKey",
    "genusKey",
    "speciesKey",
    any_value("scientificName") AS scientificName,
    COUNT(*) AS n,
    GROUPING_ID(familyKey, genusKey, speciesKey) AS grouping_level
FROM staging.candidates
WHERE distance_bucket = 0
GROUP BY ROLLUP (familyKey, genusKey, speciesKey)
ORDER BY familyKey, genusKey, grouping_level, speciesKey

--grouping_level = 0 means a species row;
--1 means a genus subtotal;
--3 means a family subtotal;
-- and 7 means the grand total


CREATE OR REPLACE VIEW tests.genus_candidates AS
SELECT s.*
FROM species_breakdown s
WHERE s.grouping_level = 1
    AND s.genusKey IN (
        SELECT
            DISTINCT genusKey,
        FROM tests.species_breakdown
        WHERE n > 1000
         AND grouping_level = 1
    )
ORDER BY n DESC;

COPY tests.genus_candidates TO '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/genus_candidates_holdout.csv' (FORMAT CSV);
