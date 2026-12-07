CREATE OR REPLACE TABLE smoke_data.observations AS
SELECT DISTINCT gbifID, label, split
FROM smoke_data.photo_observations;

CREATE OR REPLACE VIEW smoke_data.train AS
SELECT gbifID, photo_id, label, split
FROM smoke_data.photo_observations
WHERE split = 'train';

CREATE OR REPLACE VIEW smoke_data.val AS
SELECT gbifID, photo_id, label, split
FROM smoke_data.photo_observations
WHERE split = 'val';

CREATE OR REPLACE VIEW smoke_data.test AS
SELECT gbifID, photo_id, label, split
FROM smoke_data.photo_observations
WHERE split = 'test';
