
CREATE OR REPLACE TABLE eda.multimedia_format AS
SELECT
    format,
    COUNT(*),
    any_value("identifier"),
    any_value("references")
FROM main.multimedia
GROUP BY format;

CREATE TABLE eda.multimedia_identifier AS
WITH iden AS (

    SELECT
        gbifID,
        "references",
        split_part("references", '/', 3) AS id,
    FROM main.multimedia
)
SELECT
    id,
    COUNT(*),
    any_value("references")
FROM iden
GROUP BY id;


-- filter photos, ingest
--merge back with observation in sets
--filter out observations with missing photos
--report n
