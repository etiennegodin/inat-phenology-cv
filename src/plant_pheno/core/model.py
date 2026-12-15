from __future__ import annotations

import itertools
import logging
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from ..config import CLASS_ORDER
from ..utils.misc import unfreeze
from .backbone import Backbone, build_backbone, load_checkpoint_payload

if TYPE_CHECKING:
    from torch import nn

    from ..config.params import ModelParams

logger = logging.getLogger(__name__)


def resolve_start_unfreezed(
    cache_to_layer: int | None = None,
    progressive_unfreeze: bool = False,
    starting_block: int = 0,
) -> int:
    """Resolve the effective number of backbone blocks unfrozen at initialization."""
    if cache_to_layer is not None and cache_to_layer == 0:
        return 0
    if progressive_unfreeze:
        if starting_block < 0:
            raise ValueError(
                "train.progressive_unfreezing.starting_block must be >= 0."
            )
        if cache_to_layer is not None and starting_block > cache_to_layer:
            raise ValueError(
                f"train.progressive_unfreezing.starting_block={starting_block} "
                f"exceeds the {cache_to_layer} uncached tail blocks. Reduce "
                "starting_block or increase cache_to_layer."
            )
        return starting_block
    if cache_to_layer is not None and cache_to_layer > 0:
        return cache_to_layer
    return 0


def _validate_cache_depth(
    backbone: Backbone, params: ModelParams, cache_to_layer: int | None
) -> int | None:
    if cache_to_layer is None:
        return None
    if cache_to_layer < 0:
        raise ValueError("cache_to_layer must be >= 0.")

    total_blocks = backbone.trainable_block_count
    if cache_to_layer == 0:
        return total_blocks
    if cache_to_layer >= total_blocks:
        raise ValueError(
            f"cache_to_layer={cache_to_layer} must be less than the backbone "
            f"depth ({total_blocks}) so at least one block is cached."
        )
    if not backbone.supports_token_continuation:
        raise ValueError(
            f"Backbone '{params.backbone}' does not support partial token caching."
        )
    return total_blocks - cache_to_layer


class BaseAttentionPooling(nn.Module):
    def __init__(
        self, in_features: int, neurons: int, dropout_rate: float, *args, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.V = nn.Linear(in_features, neurons)
        self.U = nn.Linear(in_features, neurons)
        self.w = nn.Linear(neurons, 1)
        self.dim = 0  # collapses on axis 0 (images)
        self.d = nn.Dropout(dropout_rate)

    def _compute_scores(self, x: torch.Tensor) -> torch.Tensor:
        v = torch.tanh(self.V(x))
        return self.w(v)

    def forward(self, x: torch.Tensor):
        scores = self._compute_scores(x)
        weights = F.softmax(scores, dim=self.dim)
        weights = self.d(weights)
        pooled = (weights * x).sum(dim=self.dim)
        return pooled, weights


class AttentionPooling(BaseAttentionPooling):
    """Simple (ungated) attention pooling: w^T tanh(V x)"""

    pass


class GatedAttentionPooling(BaseAttentionPooling):
    """Gated attention pooling: w^T (tanh(V x) * sigm(U x))"""

    def _compute_scores(self, x: torch.Tensor) -> torch.Tensor:
        v = torch.tanh(self.V(x))
        u = torch.sigmoid(self.U(x))
        return self.w(v * u)


class ClassifierHead(nn.Module):
    def __init__(
        self,
        in_features: int,
        neurons: int,
        outputs: int,
        dropout_rate: float,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.V = nn.Linear(in_features, neurons)
        self.r = nn.ReLU()
        self.d = nn.Dropout(dropout_rate)
        self.w = nn.Linear(neurons, outputs)

    def forward(self, x):
        w1 = self.r(self.V(x))
        w2 = self.d(w1)
        return self.w(w2)


class AttentionBranch(nn.Module):
    def __init__(
        self, input_dim: int, params: ModelParams, named_class: str, *args, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.named_class = named_class
        attn_cls = GatedAttentionPooling if params.gated else AttentionPooling
        self.attention = attn_cls(
            in_features=input_dim,
            neurons=params.attention_neurons,
            dropout_rate=params.attention_dropout_prob,
        )
        self.head = ClassifierHead(
            input_dim,
            params.head_neurons,
            params.head_outputs,
            params.head_dropout_prob,
        )

    def forward_packed(
        self,
        stacked: torch.Tensor,
        obs_ids: torch.Tensor,
        num_obs: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized forward pass over concatenated observation embeddings.

        Args:
            stacked: Concatenated image embeddings of shape ``(total_images, D)``.
            obs_ids: Observation index per image of shape ``(total_images,)``.
            num_obs: Number of observations in the batch.

        Returns:
            Tuple of ``(predictions, weights)`` with shapes ``(num_obs,)`` and
            ``(total_images, 1)``.
        """
        scores = self.attention._compute_scores(stacked)
        scores_f32 = scores.float()

        max_scores = torch.full(
            (num_obs, 1),
            -float("inf"),
            device=stacked.device,
            dtype=torch.float32,
        )
        max_scores.scatter_reduce_(
            0, obs_ids.unsqueeze(1), scores_f32, reduce="amax", include_self=False
        )
        exp_scores = torch.exp(scores_f32 - max_scores[obs_ids])
        sum_exp = torch.zeros((num_obs, 1), device=stacked.device, dtype=torch.float32)
        sum_exp.index_add_(0, obs_ids, exp_scores)

        weights = (exp_scores / sum_exp[obs_ids]).to(dtype=stacked.dtype)
        weights = self.attention.d(weights)

        weighted = weights * stacked
        pooled = torch.zeros(
            (num_obs, stacked.size(1)), device=stacked.device, dtype=stacked.dtype
        )
        pooled.index_add_(0, obs_ids, weighted)

        predictions = self.head(pooled).squeeze(1)
        return predictions, weights

    def forward(
        self, observations: list[torch.Tensor] | tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        image_counts = [obs.size(0) for obs in observations]
        stacked = torch.cat(list(observations), dim=0)
        counts = torch.tensor(image_counts, device=stacked.device, dtype=torch.long)
        obs_ids = torch.repeat_interleave(
            torch.arange(len(image_counts), device=stacked.device), counts
        )
        predictions, weights = self.forward_packed(stacked, obs_ids, len(image_counts))
        return predictions, list(torch.split(weights, image_counts))


class MLPProjectionNeck(nn.Module):
    def __init__(
        self, in_features: int, out_features: int, dropout_rate: float = 0.1
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.LayerNorm(out_features),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(out_features, out_features),
            nn.LayerNorm(out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.1,
        dim_feedforward: int | None = None,
    ) -> None:
        super().__init__()
        d_ff = dim_feedforward or (d_model * 4)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.cross_attn(
            query, key, value, key_padding_mask=key_padding_mask
        )
        x = self.norm1(query + self.dropout1(attn_out))
        ffn_out = self.ffn(x)
        out = self.norm2(x + self.dropout2(ffn_out))
        return out, attn_weights


class MilAttentionModel(nn.Module):
    def __init__(
        self,
        params: ModelParams,
        cache_to_layer: int | None = None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.params = params
        self.backbone = build_backbone(
            params.backbone,
            params.dinov3.checkpoint_path,
            backbone_checkpoint_path=params.backbone_checkpoint_path,
        )
        self.cache_to_layer = cache_to_layer
        self.cache_prefix_blocks = _validate_cache_depth(
            self.backbone, params, cache_to_layer
        )
        self.branches = nn.ModuleList(
            [AttentionBranch(self.backbone.output_dim, params, c) for c in CLASS_ORDER]
        )

    def _run_branches_packed(
        self,
        stacked: torch.Tensor,
        image_counts: list[int],
        *,
        return_packed_weights: bool = False,
    ) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]] | dict[str, torch.Tensor]]:
        num_obs = len(image_counts)
        counts = torch.tensor(image_counts, device=stacked.device, dtype=torch.long)
        obs_ids = torch.repeat_interleave(
            torch.arange(num_obs, device=stacked.device), counts
        )

        class_predictions = []
        class_attention_weights: dict[str, list[torch.Tensor] | torch.Tensor] = {}

        for b in self.branches:
            predictions, weights = b.forward_packed(stacked, obs_ids, num_obs)
            class_predictions.append(predictions)
            detached_weights = weights.detach()
            if return_packed_weights:
                class_attention_weights[b.named_class] = detached_weights
            else:
                class_attention_weights[b.named_class] = list(
                    torch.split(detached_weights, image_counts)
                )

        predictions = torch.stack(class_predictions, dim=1)
        return predictions, class_attention_weights

    def forward(
        self,
        x: list[torch.Tensor] | torch.Tensor,
        image_counts: list[int] | None = None,
        *,
        return_packed_weights: bool = False,
    ):
        """Forward pass for MIL Attention Pooling.

        Args:
            x: Either a list of image tensors per observation
                ``[Tensor(N_i, C, H, W)]`` or a pre-concatenated tensor
                ``Tensor(total_images, C, H, W)`` paired with ``image_counts``.
            image_counts: Number of images per observation when ``x`` is a
                pre-concatenated tensor.
            return_packed_weights: When True, return detached flat weight
                tensors ``(total_images, 1)`` per class instead of splitting
                into per-observation lists.

        Returns:
            tuple[torch.Tensor, dict[str, list[torch.Tensor] | torch.Tensor]]:
        """
        if isinstance(x, torch.Tensor):
            if image_counts is None:
                raise ValueError(
                    "image_counts must be provided when x is a packed Tensor."
                )
            stacked = x
        else:
            image_counts = [img.size(0) for img in x]
            stacked = torch.cat(x, dim=0)

        embeddings = self.backbone.encode(stacked)
        return self._run_branches_packed(
            embeddings,
            image_counts,
            return_packed_weights=return_packed_weights,
        )

    def forward_from_embeddings(
        self,
        embeddings: list[torch.Tensor] | torch.Tensor,
        image_counts: list[int] | None = None,
        *,
        return_packed_weights: bool = False,
    ):
        """Forward cached CLS features or intermediate tokens through the model."""
        if isinstance(embeddings, torch.Tensor):
            if image_counts is None:
                raise ValueError(
                    "image_counts must be provided when embeddings is a packed Tensor."
                )
            stacked = embeddings
        else:
            image_counts = [emb.size(0) for emb in embeddings]
            stacked = torch.cat(embeddings, dim=0)

        if self.cache_to_layer:
            assert self.cache_prefix_blocks is not None
            stacked = self.backbone.continue_intermediate_tokens(
                stacked, self.cache_prefix_blocks, use_patches=False
            )
        else:
            dtype = next(self.branches[0].attention.parameters()).dtype
            stacked = stacked.to(dtype=dtype)

        return self._run_branches_packed(
            stacked,
            image_counts,
            return_packed_weights=return_packed_weights,
        )

    def get_attention_params(self):
        return itertools.chain.from_iterable(
            branch.attention.parameters() for branch in self.branches
        )

    def get_head_params(self):
        return itertools.chain.from_iterable(
            branch.head.parameters() for branch in self.branches
        )


# Backward-compatible alias
PhenologyModel = MilAttentionModel


class CrossAttentionModel(nn.Module):
    def __init__(
        self,
        params: ModelParams,
        cache_to_layer: int | None = None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.params = params
        self.backbone = build_backbone(
            params.backbone,
            params.dinov3.checkpoint_path,
            backbone_checkpoint_path=params.backbone_checkpoint_path,
        )
        self.cache_to_layer = cache_to_layer
        self.cache_prefix_blocks = _validate_cache_depth(
            self.backbone, params, cache_to_layer
        )

        if not self.backbone.has_patch_support:
            raise ValueError(
                f"Backbone '{params.backbone}' "
                "does not support patch encoding required"
                " by cross_attention architecture."
            )

        self.projection_neck = MLPProjectionNeck(
            in_features=self.backbone.patch_dim,
            out_features=params.proj_dim,
            dropout_rate=params.cross_attn_dropout,
        )
        self.image_index_embed = nn.Embedding(
            params.max_images_per_obs, params.proj_dim
        )
        scale = params.proj_dim**-0.5
        self.class_queries = nn.Parameter(
            torch.randn(len(CLASS_ORDER), params.proj_dim) * scale
        )
        self.cross_attention = CrossAttentionBlock(
            d_model=params.proj_dim,
            nhead=params.cross_attn_heads,
            dropout=params.cross_attn_dropout,
        )
        self.heads = nn.ModuleList([nn.Linear(params.proj_dim, 1) for _ in CLASS_ORDER])

    def _head_forward(
        self,
        projected: torch.Tensor,
        obs_image_counts: list[int],
        device: torch.device,
        *,
        return_packed_weights: bool = False,
    ) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]] | torch.Tensor]:
        batch_size = len(obs_image_counts)
        total_images, num_patches, proj_dim = projected.shape
        max_imgs = max(obs_image_counts)

        # Vectorized 1D image index embedding across all images in the batch
        counts = torch.tensor(obs_image_counts, device=device, dtype=torch.long)
        obs_ids = torch.repeat_interleave(
            torch.arange(batch_size, device=device), counts
        )
        starts = torch.cumsum(counts, dim=0) - counts
        img_pos = torch.arange(total_images, device=device) - starts[obs_ids]
        clamped_pos = img_pos.clamp(max=self.params.max_images_per_obs - 1)
        projected = projected + self.image_index_embed(clamped_pos).unsqueeze(1)

        # Scatter all observations into a single padded tensor in one GPU op
        padded_imgs = torch.zeros(
            (batch_size, max_imgs, num_patches, proj_dim),
            dtype=projected.dtype,
            device=device,
        )
        padded_imgs[obs_ids, img_pos] = projected
        padded_keys = padded_imgs.reshape(batch_size, max_imgs * num_patches, proj_dim)

        img_mask = torch.arange(max_imgs, device=device).unsqueeze(0) >= (
            counts.unsqueeze(1)
        )
        key_padding_mask = img_mask.repeat_interleave(num_patches, dim=1)

        # Expand class queries to batch: [batch_size, num_classes, proj_dim]
        queries = self.class_queries.unsqueeze(0).expand(batch_size, -1, -1)

        # Cross-attention pass
        query_out, attn_weights = self.cross_attention(
            query=queries,
            key=padded_keys,
            value=padded_keys,
            key_padding_mask=key_padding_mask,
        )

        # Classifier heads
        logits = [self.heads[c](query_out[:, c, :]) for c in range(len(CLASS_ORDER))]
        predictions = torch.cat(logits, dim=1)

        detached_attn = attn_weights.detach()
        if return_packed_weights:
            return predictions, detached_attn

        token_counts = [c * num_patches for c in obs_image_counts]
        class_attention_weights: dict[str, list[torch.Tensor]] = {}
        for c, class_name in enumerate(CLASS_ORDER):
            class_attention_weights[class_name] = [
                detached_attn[i, c, : token_counts[i]] for i in range(batch_size)
            ]

        return predictions, class_attention_weights

    def forward(
        self,
        x: list[torch.Tensor] | torch.Tensor,
        image_counts: list[int] | None = None,
        *,
        return_packed_weights: bool = False,
    ):
        """Runs forward pass through patch backbone, projection neck,
        1D image index embedding, cross-attention with class queries, and linear heads.

        Args:
            x: Either a list of image tensors per observation
                ``[Tensor(N_i, C, H, W)]`` or a pre-concatenated tensor
                paired with ``image_counts``.
            image_counts: Number of images per observation when ``x`` is a
                pre-concatenated tensor.
            return_packed_weights: When True, return the detached padded
                attention tensor ``(B, C, max_tokens)`` instead of unpadded
                per-observation lists.

        Returns:
            tuple[torch.Tensor, dict[str, list[torch.Tensor]] | torch.Tensor]:
        """
        if isinstance(x, torch.Tensor):
            if image_counts is None:
                raise ValueError(
                    "image_counts must be provided when x is a packed Tensor."
                )
            stacked = x
            obs_image_counts = image_counts
        else:
            obs_image_counts = [obs.size(0) for obs in x]
            stacked = torch.cat(x, dim=0)

        device = stacked.device
        patch_tokens = self.backbone.encode_patches(stacked)
        projected = self.projection_neck(patch_tokens)

        return self._head_forward(
            projected,
            obs_image_counts,
            device,
            return_packed_weights=return_packed_weights,
        )

    def forward_from_embeddings(
        self,
        patch_embeddings: list[torch.Tensor] | torch.Tensor,
        image_counts: list[int] | None = None,
        *,
        return_packed_weights: bool = False,
    ):
        """Forward cached patch features or intermediate tokens through the model."""
        if isinstance(patch_embeddings, torch.Tensor):
            if image_counts is None:
                raise ValueError(
                    "image_counts must be provided when patch_embeddings is a"
                    " packed Tensor."
                )
            stacked = patch_embeddings
            obs_image_counts = image_counts
        else:
            obs_image_counts = [obs.size(0) for obs in patch_embeddings]
            stacked = torch.cat(patch_embeddings, dim=0)

        device = stacked.device
        if self.cache_to_layer:
            assert self.cache_prefix_blocks is not None
            stacked = self.backbone.continue_intermediate_tokens(
                stacked, self.cache_prefix_blocks, use_patches=True
            )
        else:
            dtype = next(self.projection_neck.parameters()).dtype
            stacked = stacked.to(dtype=dtype)
        projected = self.projection_neck(stacked)

        return self._head_forward(
            projected,
            obs_image_counts,
            device,
            return_packed_weights=return_packed_weights,
        )

    def get_attention_params(self):
        return itertools.chain(
            self.projection_neck.parameters(),
            self.image_index_embed.parameters(),
            [self.class_queries],
            self.cross_attention.parameters(),
        )

    def get_head_params(self):
        return self.heads.parameters()


def load_head_weights_from_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    architecture: str,
) -> None:
    """Load non-backbone (attention/head) weights from a training .pth checkpoint."""
    payload = load_checkpoint_payload(checkpoint_path)
    if "model_state_dict" not in payload:
        raise ValueError(
            f"Cannot warm-start head from '{checkpoint_path}': "
            "checkpoint does not contain 'model_state_dict'."
        )

    ckpt_params = payload.get("model_params")
    if ckpt_params is not None:
        ckpt_arch = (
            ckpt_params.get("architecture")
            if isinstance(ckpt_params, dict)
            else getattr(ckpt_params, "architecture", None)
        )
        if ckpt_arch is not None and ckpt_arch != architecture:
            raise ValueError(
                f"Checkpoint architecture '{ckpt_arch}' does not match "
                f"configured architecture '{architecture}'."
            )

    head_sd = {
        k: v
        for k, v in payload["model_state_dict"].items()
        if not k.startswith("backbone.")
    }
    missing, unexpected = model.load_state_dict(head_sd, strict=False)
    non_backbone_missing = [k for k in missing if not k.startswith("backbone.")]
    if non_backbone_missing or unexpected:
        raise ValueError(
            "Head checkpoint state_dict mismatch: "
            f"missing={non_backbone_missing}, unexpected={unexpected}"
        )
    logger.info(f"Warm-started head weights from {checkpoint_path}")


def build_pipeline_model(
    device: torch.device,
    model_params: ModelParams,
    cache_to_layer: int | None = None,
    progressive_unfreeze: bool = False,
    starting_block: int = 0,
) -> nn.Module:
    """Instantiate model and unfreezes backbone last params.

    Dispatches to MilAttentionModel (formerly PhenologyModel) or
    CrossAttentionModel based on model_params.architecture. When caching is
    enabled, ``cache_to_layer`` controls how many final backbone blocks are
    executed after the cached prefix.

    Returns:
        nn.Module: instantiated model
    """
    if model_params.architecture == "cross_attention":
        model: nn.Module = CrossAttentionModel(model_params, cache_to_layer)
    elif model_params.architecture == "mil_pooling":
        model = MilAttentionModel(model_params, cache_to_layer)
    else:
        raise ValueError(
            f"Unknown architecture '{model_params.architecture}'",
            " Must be 'mil_pooling' or 'cross_attention'.",
        )

    if model_params.warm_start_head and model_params.backbone_checkpoint_path:
        load_head_weights_from_checkpoint(
            model,
            model_params.backbone_checkpoint_path,
            model_params.architecture,
        )

    blocks = model.backbone.get_trainable_blocks()

    # Cached full-depth features cannot update the backbone; partial caches
    # permit training only within the uncached tail.
    effective_start_unfreezed = resolve_start_unfreezed(
        cache_to_layer=cache_to_layer,
        progressive_unfreeze=progressive_unfreeze,
        starting_block=starting_block,
    )
    if cache_to_layer is not None and cache_to_layer == 0:
        for block in blocks:
            for parameter in block.parameters():
                parameter.requires_grad = False
    elif effective_start_unfreezed > 0:
        logger.debug("Unfreezing backbone parameters")
        for block in blocks[-effective_start_unfreezed:]:
            unfreeze(block)

    model.backbone.log_trainable_blocks()

    model.to(device)
    return model
