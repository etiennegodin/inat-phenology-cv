INSTALL spatial;
LOAD spatial;

--ecoregions

-- create raw table
CREATE TABLE raw.ecoregions AS
SELECT *
FROM ST_Read('/home/etienne/projects/inat-phenology-cv/data/CEC_ecoregions/terr_ecoregions_v2_level_iii_shapefile/NA_TerrEcoregions_III/data/NA_Terrestrial_Ecoregions_v2_level3.shp');

CREATE INDEX ecoregions_geom_idx ON raw.ecoregions USING RTREE (geom);


-- spatial join

-- check before running
EXPLAIN ANALYZE
SELECT "gbifID", l1, l2, l3
FROM (
    SELECT
        c."gbifID",
        TRY_CAST(e.LEVEL1 AS INTEGER) AS l1,
        TRY_CAST(list_extract(string_split(e.LEVEL2, '.'), 2) AS INTEGER) AS l2,
        TRY_CAST(list_extract(string_split(e.LEVEL3, '.'), 3) AS INTEGER) AS l3,
        ROW_NUMBER() OVER (PARTITION BY c.gbifID ORDER BY e.Area_SqKm) AS rn
    FROM staging.candidates AS c
    JOIN raw.ecoregions AS e
      ON ST_CoveredBy(c.geom_laea, e.geom)
)
WHERE rn = 1
LIMIT 10;
