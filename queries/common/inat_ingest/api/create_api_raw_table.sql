CREATE TABLE IF NOT EXISTS {table_name} (
    raw_id VARCHAR PRIMARY KEY,
    raw_json JSON,
    scraped_at VARCHAR,
    scrapper_version VARCHAR
);
