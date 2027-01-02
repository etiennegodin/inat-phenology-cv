-- Ingest a GBIF Darwin Core Archive (occurrence.txt + multimedia.txt) into DuckDB.
-- Override `dwca_dir` beforehand if ingesting a different archive:
--   SET VARIABLE dwca_dir = 'datasets/my_dataset/dwca';

SET memory_limit = '8GB';
SET temp_directory = '/tmp/duckdb_tmp';
SET VARIABLE dwca_dir = COALESCE(getvariable('dwca_dir'), 'datasets/gbif_cv_pheno/dwca');

CREATE OR REPLACE TABLE main.occurrence AS
SELECT * FROM read_csv(getvariable('dwca_dir') || '/occurrence.txt',
                       delim = '\t',
                       header = true,
                       quote = '',
                       escape = '',
                       nullstr = '',
                       types = {'gbifID': 'BIGINT'});

-- Extension rows link to the core through gbifID
CREATE OR REPLACE TABLE main.multimedia AS
SELECT * FROM read_csv(getvariable('dwca_dir') || '/multimedia.txt',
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
