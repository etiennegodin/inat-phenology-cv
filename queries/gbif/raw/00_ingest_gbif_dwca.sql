SET memory_limit = '8GB';
SET temp_directory = '/home/etienne/duckdb_tmp';

CREATE OR REPLACE TABLE main.occurrence AS
SELECT * FROM read_csv('/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/dwca/occurrence.txt',
                       delim = '\t',
                       header = true,
                       quote = '',
                       escape = '',
                       nullstr = '',
                       types = {'gbifID': 'BIGINT'});

-- Extension rows link to the core through coreid
CREATE OR REPLACE TABLE main.multimedia AS
SELECT * FROM read_csv('/home/etienne/projects/inat-phenology-cv/datasets/gbif_cv_pheno/dwca/multimedia.txt',
                       delim = '\t',
                       header = true,
                       quote = '',
                       escape = '',
                       nullstr = '',
                       types = {'gbifID': 'BIGINT'});

CREATE SCHEMA IF NOT EXISTS eda;

CREATE OR REPLACE TABLE eda.occurrence_meta AS SELECT * FROM (DESCRIBE occurrence);
CREATE OR REPLACE TABLE eda.occurrence_summary AS SELECT * FROM (SUMMARIZE occurrence);

CREATE OR REPLACE TABLE eda.multimedia_meta AS SELECT * FROM (DESCRIBE multimedia);
CREATE OR REPLACE TABLE eda.multimedia_summary AS SELECT * FROM (SUMMARIZE multimedia);
