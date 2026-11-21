CREATE SCHEMA IF NOT EXISTS tests;



-- taxon
-- unseen species

CREATE OR REPLACE VIEW tests.taxon_stats AS
SELECT
    count(DISTINCT genusKey) AS n_genus,
    count(DISTINCT familyKey) AS n_family,
    count(DISTINCT orderKey) AS n_order
FROM raw.species_list;


CREATE OR REPLACE VIEW tests.species_strat_genus AS
SELECT *,
       row_number() OVER (PARTITION BY genusKey ORDER BY random()) AS rn,
       count(*)      OVER (PARTITION BY genusKey)                  AS stratum_n
FROM raw.species_list
ORDER BY stratum_n DESC;


CREATE OR REPLACE VIEW tests.species_strat_family AS
SELECT *,
       row_number() OVER (PARTITION BY familyKey ORDER BY random()) AS rn,
       count(*)      OVER (PARTITION BY familyKey)                  AS stratum_n
FROM raw.species_list
JOIN staging.candidates c
    ON c."taxonID" =
ORDER BY stratum_n DESC;




-- geo
-- unseen region
