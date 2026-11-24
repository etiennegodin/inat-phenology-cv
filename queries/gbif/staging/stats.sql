

-- label distribution
CREATE OR REPLACE VIEW staging.label_hist AS
SELECT * FROM histogram(staging.candidates, label, bin_count := 52, technique := 'auto');

-- mean observation per observer

CREATE OR REPLACE TABLE staging.val_stats AS
SELECT * FROM test_set_stats('staging.candidates');

CREATE OR REPLACE VIEW staging.obv_obs_hist AS
SELECT * FROM obv_obs_hist('staging.candidates');

CREATE OR REPLACE VIEW staging.top1p_observers AS
SELECT * FROM top1p_obv('staging.candidates');

-- distance distribution
CREATE OR REPLACE VIEW staging.dist_hist AS
SELECT * FROM histogram(staging.candidates, distance2Montreal, bin_count := 20, technique := 'auto');

-- distance bucket distribution

CREATE OR REPLACE VIEW staging.dist_buck_hist AS
SELECT * FROM histogram(staging.candidates, distance_bucket, bin_count := 20, technique := 'auto');
