-- non-commercial set

ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_nc.duckdb' AS source (READ_ONLY);

CREATE SCHEMA IF NOT EXISTS nc;

-- main table
CREATE OR REPLACE TABLE nc.occurrence AS
SELECT
    gbifID,
    license,
    taxonID,
    scientificName,
    identificationID,
    occurrenceRemarks,
    endDayOfYear,
    year,
    month,
    day,
    countryCode,
    stateProvince,
    decimalLatitude,
    decimalLongitude

FROM source.main.occurrence
WHERE gbifID IN (SELECT gbifID FROM raw.with_pheno)
    AND taxonID IN (SELECT taxonID FROM raw.species_list)
    AND gbifID NOT IN (SELECT gbifID FROM raw.exclusions);

-- species list
CREATE OR REPLACE TABLE nc.species_list AS
SELECT
    taxonID,
    any_value(scientificName)                  AS scientificName,
    count(DISTINCT gbifID) AS obs_count
FROM nc.occurrence
GROUP BY taxonID
ORDER BY obs_count DESC;

-- species obs histogram
CREATE OR REPLACE VIEW nc.species_list_hist AS
SELECT
    2 ^ floor(log2(obs_count))                    AS bin_min,
    count(*)                                      AS n_species,
    sum(obs_count) AS obs_total,

    repeat('.', CAST(round(60.0 * count(*) / max(count(*)) OVER ()) AS INTEGER)) AS bar
FROM nc.species_list
GROUP BY bin_min
ORDER BY bin_min;

-- photo per obs
CREATE OR REPLACE TABLE nc.photo_per_obs AS
SELECT o.gbifID,
COUNT(p.*) AS photo_count
FROM nc.occurrence o
JOIN source.main.multimedia m
    ON o.gbifID = m.gbifID
GROUP BY o.gbifID
ORDER BY photo_count DESC;

-- photo count histogram
CREATE OR REPLACE VIEW nc.photo_counts_hist AS
SELECT * FROM histogram(nc.photo_per_obs, photo_count, bin_count := 10, technique := 'auto');


-- obs count per license
CREATE OR REPLACE TABLE nc.license AS
SELECT
    license,
    count(*)                        AS n,
    round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct

FROM nc.occurrence
GROUP BY license
ORDER BY pct DESC;
