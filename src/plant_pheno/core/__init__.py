from .backbone import (
    BACKBONE_REGISTRY,
    Backbone,
    BioClip2Backbone,
    BioClipBackbone,
    DinoV3Backbone,
    EfficientNetBackbone,
    resolve_truncation_depth,
)

# from .checkpoint import Checkpoint
from .device import get_device, set_device
from .model import (
    AttentionBranch,
    CrossAttentionBlock,
    CrossAttentionModel,
    MilAttentionModel,
    MLPProjectionNeck,
    PhenologyModel,
    build_pipeline_model,
    resolve_start_unfreezed,
)


def __getattr__(name: str):
    if name == "PhenologyPyfunc":
        from .pyfunc import PhenologyPyfunc

        return PhenologyPyfunc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BACKBONE_REGISTRY",
    "Backbone",
    "BioClipBackbone",
    "BioClip2Backbone",
    "DinoV3Backbone",
    "EfficientNetBackbone",
    "get_device",
    "set_device",
    "AttentionBranch",
    "CrossAttentionBlock",
    "CrossAttentionModel",
    "MLPProjectionNeck",
    "MilAttentionModel",
    "PhenologyModel",
    "build_pipeline_model",
    "resolve_start_unfreezed",
    "PhenologyPyfunc",
    "resolve_truncation_depth",
]
