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
