





-- train

CREATE OR REPLACE TABLE train.train AS
SELECT *
FROM train.main
WHERE split = 'train';

CREATE OR REPLACE VIEW train.train_label_hist AS
SELECT * FROM histogram(train.train, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE train.train_stats AS
SELECT * FROM test_set_stats('train.train');

-- val
CREATE OR REPLACE TABLE train.val AS
SELECT *
FROM train.main
WHERE split = 'val';

CREATE OR REPLACE VIEW train.val_label_hist AS
SELECT * FROM histogram(train.val, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE train.val_stats AS
SELECT * FROM test_set_stats('train.val');


-- test

CREATE OR REPLACE TABLE train.test AS
SELECT *
FROM train.main
WHERE split = 'test';

CREATE OR REPLACE VIEW train.test_label_hist AS
SELECT * FROM histogram(train.test, label, bin_count := 52, technique := 'auto');

CREATE OR REPLACE TABLE train.test_stats AS
SELECT * FROM test_set_stats('train.test');
