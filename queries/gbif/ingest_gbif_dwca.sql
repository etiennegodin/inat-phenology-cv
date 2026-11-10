SET memory_limit = '8GB';
SET temp_directory = '/home/etienne/duckdb_tmp';

CREATE OR REPLACE TABLE occurrence AS
SELECT * FROM read_csv('/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/dwca/occurrence.txt',
                       delim = '\t',
                       header = true,
                       quote = '',
                       escape = '',
                       nullstr = '',
                       all_varchar = true);

-- Extension rows link to the core through coreid
CREATE OR REPLACE TABLE multimedia AS
SELECT * FROM read_csv('/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/dwca/multimedia.txt',
                       delim = '\t',
                       header = true,
                       quote = '',
                       escape = '',
                       nullstr = '',
                       all_varchar = true);

CREATE SCHEMA IF NOT EXISTS eda;

CREATE TABLE occurrence_meta AS SELECT * FROM (DESCRIBE occurrence);
CREATE TABLE occurrence_summary AS SELECT * FROM (SUMMARIZE occurrence);
