from __future__ import annotations

from inat_dataset_tools.sql_pipeline.db import DBConnection, DuckDbSQL, SQLEngine

from .adapters import DuckDBAdapter
from .db import (
    CREATE_EVALUATIONS_TABLE_SQL,
    get_df_from_table,
    get_model_evaluations,
    log_model_evaluation,
    read_parquet,
    save_eval_predictions,
)
from .persistence import LocalTorchSaver, RemoteTorchSaver

__all__ = [
    "CREATE_EVALUATIONS_TABLE_SQL",
    "get_df_from_table",
    "read_parquet",
    "get_model_evaluations",
    "log_model_evaluation",
    "save_eval_predictions",
    "DuckDBAdapter",
    "DBConnection",
    "DuckDbSQL",
    "SQLEngine",
    "RemoteTorchSaver",
    "LocalTorchSaver",
]
