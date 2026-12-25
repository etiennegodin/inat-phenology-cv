from __future__ import annotations

import torch

LABEL_MAPPING = {
    0: "Flowering",
    1: "Fruiting",
    2: "Flower_Budding",
}

CLASS_ORDER = ["Flowering", "Fruiting", "Flower_Budding"]

OBSERVATIONS_FIELDS = {"id": True, "photos": True, "taxon": {"ancestor_ids": True}}

ANGIOSPERMAE_ID = 47125

DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


CORE_SPLITS = ("train", "val", "test")

CHALLENGE_SPLITS = (
    "test_geo_1",
    "test_geo_2",
    "test_geo_3",
    "test_geo_4",
    "test_species",
)
ALL_SPLITS = CORE_SPLITS + CHALLENGE_SPLITS

CHECKPOINT_SHA256_TAG = "checkpoint_sha256"
