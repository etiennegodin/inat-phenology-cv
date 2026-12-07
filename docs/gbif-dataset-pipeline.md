# GBIF dataset pipeline


## Build a new dataset version

Keep the prior manifest and export snapshot immutable. For a v2, first update
`configs/gbif_dataset_prepare.yaml` to point at a new working DuckDB and the
desired GBIF source. Run raw and staging SQL, then generate a new manifest from
the deterministic candidate pool:

```bash
inat-tools sql raw --config configs/gbif_dataset_prepare.yaml
inat-tools sql stage --config configs/gbif_dataset_prepare.yaml

python -m plant_pheno.data.gbif_dataset generate \
  --db datasets/gbif_cv_pheno/gbif_cv_pheno_v1.duckdb \
  --manifest manifests/gbif_cv_pheno_v1_splits.parquet \
  --source-id gbif-cv-pheno-v1

inat-tools sql run --config configs/gbif_dataset_v1.yaml

python -m plant_pheno.data.gbif_dataset export \
  --db datasets/gbif_cv_pheno/gbif_cv_pheno_v1.duckdb \
  --manifest manifests/gbif_cv_pheno_v1_splits.parquet \
  --output-dir datasets/gbif_cv_pheno/exports \
  --version v1 \
  --source-id gbif-cv-pheno-v1


inat-tools ingest  \
  --project-dir . \
  --config configs/ingest_photos_train_config.yaml photos

python -m plant_pheno.data.gbif_dataset reconcile \
  --snapshot-dir <snapshot_path-from-export> \
  --photos-dir datasets/gbif_cv_pheno/photos/train \
  --output-dir datasets/gbif_cv_pheno/exports \
  --version v1
```

```bash
/home/etienne/miniconda3/envs/inat_cv/bin/python scripts/package_and_upload_hf.py \
  --dataset v1 \
  --v1-export-dir <snapshot_path-from-reconcile>
```

```bash
/home/etienne/miniconda3/envs/inat_cv/bin/python scripts/package_and_upload_hf.py --dataset smoke_300
```

Reconciliation writes a new immutable snapshot; use the returned `snapshot_path`
with `--v1-export-dir`. It keeps photo rows backed by `.jpg` or `.jpeg` files,
drops observations with no remaining core photos, and copies challenge exports
unchanged. The parent export and photo tar files are not modified.



### Generate

The generator uses the notebook's nested `StratifiedGroupKFold` protocol
(outer 10 folds, seed 42; inner 5 folds, seed 43), stratifies on the label
array string, groups by `recordedBy`, and orders candidates by `gbifID`.
Observer capping and the stats sampling use stable MD5 orderings. Challenge
memberships still come from the staged SQL tables. To materialize and export
v2, copy `configs/gbif_dataset_v1.yaml` to a v2 config, update its working DB,
manifest, and runner export paths, then run its `features` stage and the export
command with `--version v2`. If v2 uses the shared photo cache, copy
`configs/gbif_photo_queue_v1.yaml` and change only its source DuckDB to the v2
build; keep its destination at `train_photos.duckdb`.

The current core memberships are checked for observer disjointness. Challenge
sets remain separate and may share observers with core sets; this existing
property is recorded rather than silently changed.


### Export

Each export run creates a new immutable directory under
`datasets/gbif_cv_pheno/exports/v1/`. `train.parquet`, `val.parquet`, and
`test.parquet` are photo-observation-grain files with `observation_id`,
`photo_id`, `label`, and `split`; challenge files are observation-grain and
contain `observation_id`, `label`, and `split`. The adjacent `manifest.json`
records checksums, row counts, split provenance, and photo-link counts.

Export
verification compares every Parquet row against its working-database query.
The manifest distinguishes assigned observations from observations represented
in the photo-level core exports, so records without an eligible photo remain
visible in the counts rather than being silently counted as exported.

## Reuse the shared photo cache

Synchronize the version's unique core photo IDs into the existing queue and
then invoke the normal photo-ingest config:

`main.photo_observations` retains the photo-to-observation relationship,
including one photo linked to multiple observations. `main.to_ingest` contains
distinct photo IDs from only `train`, `val`, and `test`. Syncing replaces those
two derived tables but leaves `main.ingested_photos` and the existing photo
files untouched.

## Smoke-test the pipeline with 300 observations

The smoke config reuses the built v1 DuckDB and the standard SQL runner. It
selects 300 train observations with photos in stable hash order and creates
240/30/30 debug train/val/test partitions. All three are sampled from the
original training partition, so this is for infrastructure validation, not
model evaluation.

```bash
inat-tools sql features --config configs/gbif_smoke_300.yaml
inat-tools sql features --config configs/gbif_photo_queue_smoke_300.yaml
inat-tools ingest  \
  --project-dir . \
  --config configs/ingest_photos_smoke_300.yaml photos
```

The small Parquets are written to `datasets/gbif_cv_pheno/exports/smoke_300/`.
The isolated photo-ingest ledger is `datasets/gbif_cv_pheno/data/smoke_300_photos.duckdb`;
images go to `datasets/gbif_cv_pheno/data/photos_smoke_300/`. This does not
modify the production photo ledger or image directory. The SQL config defaults
to 300 observations, 240 debug train, 30 debug validation, and 30 debug test;
edit `params` in `configs/gbif_smoke_300.yaml` to change those numbers.


# Freeze and build v1

Run commands from the repository root in the `inat_cv` environment. Confirm
that the raw GBIF DuckDB and ecoregion shapefile paths in
`configs/gbif_dataset_v1.yaml` match the local data.

```bash
python -m plant_pheno.data.gbif_dataset freeze \
  --db datasets/gbif_cv_pheno/gbif_cv_pheno_staged.duckdb \
  --manifest manifests/gbif_cv_pheno_v1_splits.parquet \
  --source-id gbif-cv-pheno-v1

inat-tools sql run --config configs/gbif_dataset_v1.yaml

python -m plant_pheno.data.gbif_dataset export \
  --db datasets/gbif_cv_pheno/gbif_cv_pheno_v1.duckdb \
  --manifest manifests/gbif_cv_pheno_v1_splits.parquet \
  --output-dir datasets/gbif_cv_pheno/exports \
  --version v1 \
  --source-id gbif-cv-pheno-v1

# Create photo queue for ingestion
inat-tools sql features --config configs/gbif_photo_queue_v1.yaml

# Ingest missing photos
inat-tools ingest \
  --project-dir . \
  --config configs/ingest_photos_train_config.yaml \
  photos

# Reconcile the export to the files now on disk. Use the export command's
# returned snapshot_path as --snapshot-dir.
python -m plant_pheno.data.gbif_dataset reconcile \
  --snapshot-dir <snapshot_path-from-export> \
  --photos-dir datasets/gbif_cv_pheno/photos/train \
  --output-dir datasets/gbif_cv_pheno/exports \
  --version v1
```


## Notes

The GBIF build uses `inat-tools sql` for ordered SQL staging and keeps the
downloaded-photo ledger in `datasets/gbif_cv_pheno/train_photos.duckdb`.

The YAML `schema`section lists namespace SQL files that the runner applies before loading macros
or executing each raw/stage/features stage. Keep GBIF namespaces in
[00_namespaces.sql](../queries/gbif/schema/00_namespaces.sql) as the central,
ordered schema declaration.

Since GBIF macros reference tables created during
staging, `macros/main.sql` is an explicit stage step after `staging/02_main`,
not an early `macros_dir` load.
