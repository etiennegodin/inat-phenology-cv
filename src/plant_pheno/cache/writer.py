from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.amp import grad_scaler

from ..config import DTYPE_MAP
from ..utils import atomic_write_json
from .schema import CachedEmbeddingSchema

logger = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = "memmap_v1"
BACKBONE_WEIGHTS_NOT_APPLICABLE = "not_applicable"


dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
scaler = None
if dtype == torch.float16:
    scaler = grad_scaler.GradScaler()


class ShardedMemmapWriter:
    """Appends 2-byte (bfloat16/float16) tensors to byte-bounded binary shards
    and maintains a crash-resumable index."""

    def __init__(
        self,
        cache_dir: Path,
        schema: CachedEmbeddingSchema,
        shard_max_bytes: int = 2 * 1024**3,
        flush_every: int = 64,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.schema = schema
        self.torch_dtype = DTYPE_MAP[schema.dtype_name]
        self.shard_max_bytes = max(1, int(shard_max_bytes))
        self.flush_every = max(1, int(flush_every))

        self.manifest_path = self.cache_dir / "manifest.json"
        self.jsonl_path = self.cache_dir / "index.jsonl"
        self.parquet_path = self.cache_dir / "index.parquet"

        self.existing_keys: set[tuple[int, int]] = set()
        self.token_shape: list[int] | None = None
        self.shard_id: int = 0
        self.row_offset: int = 0
        self.current_shard_bytes: int = 0
        self.total_images: int = 0
        self._pending_records: list[str] = []
        self._shard_file = None

        self._recover_existing_state()
        atomic_write_json(
            self.manifest_path,
            self.schema.to_manifest_dict(
                token_shape=self.token_shape or [],
                shard_max_bytes=self.shard_max_bytes,
                num_shards=self.shard_id + 1,
                total_observations=len(self.existing_keys),
                total_images=self.total_images,
                complete=False,
            ),
        )

    def _shard_path(self, shard_id: int) -> Path:
        return self.cache_dir / f"shard_{shard_id:05d}.bin"

    def _recover_existing_state(self) -> None:
        if self.manifest_path.is_file():
            with self.manifest_path.open("r", encoding="utf-8") as f:
                prev = json.load(f)
            if prev.get("token_shape"):
                self.token_shape = list(prev["token_shape"])

        records: list[dict[str, Any]] = []
        if self.jsonl_path.is_file():
            with self.jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        break
        elif self.parquet_path.is_file():
            df = pd.read_parquet(self.parquet_path)
            records = df.to_dict(orient="records")
            with self.jsonl_path.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")

        if records:
            for rec in records:
                self.existing_keys.add((int(rec["obs_id"]), int(rec["view_idx"])))
                self.total_images += int(rec["n_images"])
            last = records[-1]
            self.shard_id = int(last["shard_id"])
            self.row_offset = int(last["row_offset"]) + int(last["n_images"])
            shard_p = self._shard_path(self.shard_id)
            if shard_p.is_file():
                self.current_shard_bytes = shard_p.stat().st_size

    def _open_shard(self) -> None:
        if self._shard_file is None:
            shard_p = self._shard_path(self.shard_id)
            self._shard_file = shard_p.open("ab")

    def _close_shard(self) -> None:
        if self._shard_file is not None:
            self._shard_file.flush()
            self._shard_file.close()
            self._shard_file = None

    def flush(self) -> None:
        if self._shard_file is not None:
            self._shard_file.flush()
        if self._pending_records:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.writelines(self._pending_records)
            self._pending_records.clear()

    def append(self, obs_id: int, view_idx: int, tensor: torch.Tensor) -> None:
        key = (int(obs_id), int(view_idx))
        if key in self.existing_keys:
            return

        if tensor.ndim < 2:
            raise ValueError(
                f"Expected tensor with >=2 dims, got shape {tuple(tensor.shape)}"
            )
        t_shape = list(tensor.shape[1:])
        if self.token_shape is None:
            self.token_shape = t_shape
        elif self.token_shape != t_shape:
            raise ValueError(
                f"Inconsistent token shape {t_shape}; expected {self.token_shape}"
            )

        arr = (
            tensor.detach()
            .to(device="cpu", dtype=self.torch_dtype)
            .contiguous()
            .view(torch.uint16)
            .numpy()
        )
        raw_bytes = arr.tobytes()
        nbytes = len(raw_bytes)
        n_images = int(arr.shape[0])

        if (
            self.current_shard_bytes > 0
            and self.current_shard_bytes + nbytes > self.shard_max_bytes
        ):
            self.flush()
            self._close_shard()
            self.shard_id += 1
            self.row_offset = 0
            self.current_shard_bytes = 0

        self._open_shard()
        assert self._shard_file is not None
        self._shard_file.write(raw_bytes)

        record = {
            "obs_id": int(obs_id),
            "view_idx": int(view_idx),
            "shard_id": self.shard_id,
            "row_offset": self.row_offset,
            "n_images": n_images,
        }
        self._pending_records.append(json.dumps(record) + "\n")
        self.existing_keys.add(key)
        self.row_offset += n_images
        self.current_shard_bytes += nbytes
        self.total_images += n_images

        if len(self._pending_records) >= self.flush_every:
            self.flush()

    def finalize(self) -> None:
        self.flush()
        self._close_shard()

        records: list[dict[str, Any]] = []
        if self.jsonl_path.is_file():
            with self.jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))

        df = pd.DataFrame(
            records,
            columns=["obs_id", "view_idx", "shard_id", "row_offset", "n_images"],
        )
        if not df.empty:
            df = df.astype(
                {
                    "obs_id": "int64",
                    "view_idx": "int32",
                    "shard_id": "int32",
                    "row_offset": "int64",
                    "n_images": "int32",
                }
            )
        tmp_pq = self.parquet_path.with_name(f"{self.parquet_path.name}.tmp")
        df.to_parquet(tmp_pq, index=False)
        os.replace(tmp_pq, self.parquet_path)

        num_shards = self.shard_id + 1 if records else 0
        atomic_write_json(
            self.manifest_path,
            self.schema.to_manifest_dict(
                token_shape=self.token_shape or [],
                shard_max_bytes=self.shard_max_bytes,
                num_shards=num_shards,
                total_observations=len(self.existing_keys),
                total_images=self.total_images,
                complete=True,
            ),
        )

    def __enter__(self) -> ShardedMemmapWriter:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.flush()
        self._close_shard()
