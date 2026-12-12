-- Active: 1794340529697@@127.0.0.1@3306
CREATE SCHEMA IF NOT EXISTS raw;

-- Species list in Quebec
CREATE OR REPLACE TABLE raw.species_list AS
WITH quebec_species AS(
    SELECT DISTINCT taxonID
    FROM sources.gbif_occurrence
    WHERE stateProvince ILIKE 'Québec'
)
SELECT
    taxonID,
    any_value(speciesKey) AS speciesKey,
    any_value(genusKey) AS genusKey,
    any_value(familyKey) AS familyKey,
    any_value(orderKey) AS orderKey,
    any_value(classKey) AS classKey,
    any_value(scientificName)                  AS scientificName,
    any_value(taxonRank)                        AS taxonRank,
    count(DISTINCT gbifID) AS obs_count

FROM sources.gbif_occurrence
WHERE taxonID IN (SELECT taxonID FROM quebec_species)
GROUP BY taxonID
ORDER BY obs_count DESC;

-- observations with pheno
CREATE OR REPLACE TABLE raw.with_pheno AS
SELECT gbifID
FROM sources.gbif_occurrence
WHERE reproductiveCondition IS NOT NULL;


-- photo per obs
CREATE OR REPLACE TABLE raw.photo_per_obs AS
SELECT o.gbifID,
COUNT(m.gbifID) AS photo_count
FROM sources.gbif_occurrence o
JOIN sources.gbif_multimedia m ON o.gbifID = m.gbifID
GROUP BY o.gbifID
ORDER BY photo_count DESC;

-- photo count histogram
CREATE OR REPLACE VIEW raw.photo_counts_hist AS
SELECT * FROM histogram(raw.photo_per_obs, photo_count, bin_count := 10, technique := 'auto');

-- species obs histogram

CREATE OR REPLACE VIEW raw.species_list_hist AS
SELECT
    2 ^ floor(log2(obs_count))                    AS bin_min,
    count(*)                                      AS n_species,
    sum(obs_count) AS obs_total,

    repeat('.', CAST(round(60.0 * count(*) / max(count(*)) OVER ()) AS INTEGER)) AS bar
FROM raw.species_list
GROUP BY bin_min
ORDER BY bin_min;




-- taxonRank info
CREATE OR REPLACE VIEW raw.taxonRank AS
SELECT taxonRank, count(*) AS n
FROM sources.gbif_occurrence
GROUP BY taxonRank
ORDER BY n DESC;

-- taxonomicStatus info
CREATE OR REPLACE VIEW raw.taxonomicStatus AS
SELECT taxonomicStatus, count(*) AS n
FROM sources.gbif_occurrence
GROUP BY taxonomicStatus
ORDER BY n DESC;


-- taxonomicStatus info
CREATE OR REPLACE VIEW raw.reproductiveCondition AS
SELECT reproductiveCondition, count(*) AS n
FROM sources.gbif_occurrence
GROUP BY reproductiveCondition
ORDER BY n DESC;


-- endDayOfYear info
CREATE OR REPLACE VIEW raw.endDayOfYear AS
SELECT endDayOfYear::INT, count(*) AS n
FROM sources.gbif_occurrence
GROUP BY endDayOfYear
ORDER BY endDayOfYear;



-- endDayOfYear hist
CREATE OR REPLACE TABLE raw.endDayOfYear_hist AS
SELECT * FROM histogram(sources.gbif_occurrence, endDayOfYear::INT, bin_count := 52, technique := 'equi-width-nice');
