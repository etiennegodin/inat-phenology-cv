
ATTACH '/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/gbif_cv_pheno_raw.duckdb' AS source (READ_ONLY);
INSTALL spatial;
LOAD spatial;
SET geometry_always_xy = true;

CREATE SCHEMA IF NOT EXISTS staging;
