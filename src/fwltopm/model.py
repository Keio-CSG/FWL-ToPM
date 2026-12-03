from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import trunc_normal_
from timm.models.vision_transformer import Block

FWL_TOPM_MODEL_NAME = "FWL-ToPM"
ORDERED_PRUNING_MODEL_NAMES = {FWL_TOPM_MODEL_NAME.lower()}
SUPPORTED_PRUNING_PATCH_EMBED_MODES = {"sparse"}
SUPPORTED_PRUNING_PATCH_EMBED_OPS = {"conv3d"}
SUPPORTED_GROUP_TOKEN_ORDERS = {"morton"}

# Operation counting and merge tracing were only used by the source repository's
# optional profiling/visualization tools. FWL-ToPM's training and evaluation do not use them.
def add_merge_index_ops(*args: Any, **kwargs: Any) -> None:
    return None


def add_merge_macs(*args: Any, **kwargs: Any) -> None:
    return None


def estimate_sort_index_ops(*args: Any, **kwargs: Any) -> int:
    return 0


def ensure_trace_store(store: dict[str, Any]) -> dict[str, Any]:
    return store


def is_trace_enabled(store: dict[str, Any]) -> bool:
    return False


def append_trace_event(*args: Any, **kwargs: Any) -> None:
    return None


def build_identity_patch_map(
    batch_size: int, patch_count: int, device: torch.device
) -> torch.Tensor:
    return torch.arange(patch_count, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)


def build_patch_to_dst_from_pairs(
    batch_size: int,
    patch_count: int,
    src_patch_idx: torch.Tensor,
    dst_patch_idx: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    patch_to_dst = build_identity_patch_map(batch_size, patch_count, device)
    if src_patch_idx.numel() == 0:
        return patch_to_dst
    if src_patch_idx.dim() == 1:
        src_patch_idx = src_patch_idx.unsqueeze(0)
    if dst_patch_idx.dim() == 1:
        dst_patch_idx = dst_patch_idx.unsqueeze(0)
    patch_to_dst.scatter_(1, src_patch_idx.to(torch.long), dst_patch_idx.to(torch.long))
    return patch_to_dst


def validate_group_token_order(group_token_order: str) -> str:
    normalized = str(group_token_order).lower()
    if normalized != "morton":
        raise ValueError("FWL-ToPM uses Morton token order")
    return normalized

def get_3d_sincos_pos_embed(
    embed_dim: int, grid_dhw: Tuple[int, int, int], cls_token: bool = False
) -> np.ndarray:
    """Create fixed 3D sin-cos positional embeddings."""
    d, h, w = grid_dhw
    grid_d = np.arange(d, dtype=np.float32)
    grid_h = np.arange(h, dtype=np.float32)
    grid_w = np.arange(w, dtype=np.float32)
    grid = np.meshgrid(grid_d, grid_h, grid_w, indexing="ij")
    grid = np.stack(grid, axis=0).reshape(3, -1)

    assert embed_dim % 6 == 0, "embed_dim must be divisible by 6 for 3D sin-cos"
    dim_each = embed_dim // 3
    emb = []
    for axis in grid:
        omega = np.arange(dim_each // 2, dtype=np.float32)
        omega = 1.0 / (10000 ** (omega / (dim_each / 2)))
        out = np.einsum("n,d->nd", axis, omega)
        emb.append(np.concatenate([np.sin(out), np.cos(out)], axis=1))
    pos_embed = np.concatenate(emb, axis=1)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim], dtype=np.float32), pos_embed], axis=0)
    return pos_embed

class PatchEmbed3D(nn.Module):
    """Conv3d patch embed for volumetric inputs."""

    def __init__(
        self,
        input_size: Union[Tuple[int, int, int], int],
        patch_size: Union[Tuple[int, int, int], int],
        in_chans: int = 1,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        if isinstance(input_size, int):
            input_size = (input_size, input_size, input_size)
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size, patch_size)

        self.input_size = input_size
        self.patch_size = patch_size
        self.grid_size = (
            input_size[0] // patch_size[0],
            input_size[1] // patch_size[1],
            input_size[2] // patch_size[2],
        )
        assert all(i % p == 0 for i, p in zip(input_size, patch_size)), (
            "input_size must be divisible by patch_size"
        )
        self.num_patches = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]

        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x

class ViT3D(nn.Module):
    """
    3D ViT for voxel segmentation that outputs class logits for each voxel.

    Follows standard 3D segmentation conventions:
    - Input format: (N, C, D, H, W) where:
      * N: batch size
      * C: input channels (typically 1 for voxel intensity)
      * D: depth dimension (histogram direction in our case)
      * H: height dimension (Y axis in voxel space)
      * W: width dimension (X axis in voxel space)

    - Output format: (N, num_classes, D, H, W)
      * Same spatial dimensions as input
      * num_classes channels for segmentation logits
    """

    def __init__(
        self,
        input_size: Union[Tuple[int, int, int], int] = (700, 512, 400),
        patch_size: Union[Tuple[int, int, int], int] = (700, 1, 1),
        in_chans: int = 1,
        num_classes: int = 4,
        embed_dim: int = 768,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        use_cls_token: bool = False,
        norm_layer: nn.Module = nn.LayerNorm,
        act_layer: nn.Module = nn.GELU,
        qkv_bias: bool = True,
        bilinear: bool = True,
    ) -> None:
        """
        Initialize ViT3D for segmentation

        Args:
            input_size: Input volume size (D, H, W)
            patch_size: Patch size for patch embedding (D, H, W)
            in_chans: Number of input channels (default: 1 for single-channel voxel data)
            num_classes: Number of output classes for segmentation
            embed_dim: Embedding dimension
            depth: Number of transformer blocks
            num_heads: Number of attention heads
            mlp_ratio: MLP expansion ratio
            drop_rate: Dropout rate
            attn_drop_rate: Attention dropout rate
            drop_path_rate: Drop path rate
            use_cls_token: Whether to use class token
            norm_layer: Normalization layer
            act_layer: Activation layer
            qkv_bias: Whether to use bias in QKV projection
        """
        super().__init__()
        self.use_cls_token = use_cls_token
        self.patch_embed = PatchEmbed3D(input_size, patch_size, in_chans, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.grid_size = self.patch_embed.grid_size
        self.num_classes = num_classes

        num_tokens = self.num_patches + (1 if use_cls_token else 0)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim), requires_grad=False)
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        else:
            self.register_parameter("cls_token", None)
        self.pos_drop = nn.Dropout(drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                )
                for i in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)

        # decoder_channels = max(embed_dim // 2, self.num_classes)
        if bilinear:
            self.up = nn.Sequential(
                nn.Upsample(
                    scale_factor=tuple(self.patch_embed.patch_size),
                    mode="trilinear",
                    align_corners=False,
                ),
                # nn.Conv3d(embed_dim, decoder_channels, kernel_size=1),
            )
        else:
            self.up = nn.ConvTranspose3d(
                embed_dim,
                embed_dim,
                kernel_size=self.patch_embed.patch_size,
                stride=self.patch_embed.patch_size,
                bias=False,
            )
        self.decoder = nn.Sequential(
            nn.Conv3d(embed_dim, self.num_classes, kernel_size=1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        pos = get_3d_sincos_pos_embed(self.pos_embed.shape[-1], self.grid_size, self.use_cls_token)
        self.pos_embed.data.copy_(torch.from_numpy(pos).float().unsqueeze(0))
        if self.use_cls_token and self.cls_token is not None:
            trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_module)

    @staticmethod
    def _init_module(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm3d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.unsqueeze(1)
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :] if self.use_cls_token else x + self.pos_embed
        if self.use_cls_token and self.cls_token is not None:
            cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
        x = self.pos_drop(x)

        for i, blk in enumerate(self.blocks):
            x = blk(x)

        x = self.norm(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Input tensor in standard 3D format (N, C, D, H, W)
               where D=depth(histogram), H=height(Y), W=width(X)

        Returns:
            Output tensor (N, num_classes, D, H, W) with segmentation logits
        """
        tokens = self.forward_features(x)
        if self.use_cls_token:
            tokens = tokens[:, 1:, :]
        B, L, C = tokens.shape
        expected = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]

        assert L == expected, (
            f"Token count {L} does not match expected grid {self.grid_size} ({expected})"
        )

        feat = tokens.transpose(1, 2).reshape(B, C, *self.grid_size)
        x = self.up(feat)
        logits = self.decoder(x)
        return logits

class ViT3DLinearDecoderLight(ViT3D):
    """ViT3D variant that projects each patch token directly to voxel logits."""

    def __init__(
        self,
        input_size: Union[Tuple[int, int, int], int] = (700, 512, 400),
        patch_size: Union[Tuple[int, int, int], int] = (700, 1, 1),
        in_chans: int = 1,
        num_classes: int = 4,
        embed_dim: int = 768,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        use_cls_token: bool = False,
        norm_layer: nn.Module = nn.LayerNorm,
        act_layer: nn.Module = nn.GELU,
        qkv_bias: bool = True,
        bilinear: bool = True,
    ) -> None:
        super().__init__(
            input_size=input_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            use_cls_token=use_cls_token,
            norm_layer=norm_layer,
            act_layer=act_layer,
            qkv_bias=qkv_bias,
            bilinear=True,
        )

        if bilinear:
            warnings.warn(
                "'bilinear' is ignored for ViT3DLinearDecoderLight; the decoder is always linear.",
                stacklevel=2,
            )

        patch_voxels = (
            self.patch_embed.patch_size[0]
            * self.patch_embed.patch_size[1]
            * self.patch_embed.patch_size[2]
        )
        self.up = nn.Identity()
        self.decoder = nn.Identity()
        self.patch_classifier = nn.Linear(embed_dim, patch_voxels * num_classes)
        self._init_module(self.patch_classifier)

    def _unpatchify_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Restore token-wise patch logits to a dense 3D logit volume."""
        B, L, _ = x.shape
        p_d, p_h, p_w = self.patch_embed.patch_size
        g_d, g_h, g_w = self.grid_size
        expected_tokens = g_d * g_h * g_w
        assert L == expected_tokens, (
            f"Token count {L} does not match expected grid {self.grid_size}"
        )

        x = x.reshape(B, g_d, g_h, g_w, self.num_classes, p_d, p_h, p_w)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7)
        return x.reshape(B, self.num_classes, g_d * p_d, g_h * p_h, g_w * p_w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_features(x)
        if self.use_cls_token:
            tokens = tokens[:, 1:, :]

        logits = self.patch_classifier(tokens)
        return self._unpatchify_logits(logits)

def calculate_patch_max_intensity(
    data: torch.Tensor,
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    """
    Calculate the maximum intensity in each patch.

    Args:
        data: Input tensor shaped (B, C, D, H, W) or (B, D, H, W)
        patch_size: Patch size as (pd, ph, pw)

    Returns:
        Tensor shaped (B, N) where N is the number of patches.
    """
    if data.dim() == 4:
        data = data.unsqueeze(1)
    if data.dim() != 5:
        raise ValueError(f"Expected 4D or 5D input tensor, got shape {tuple(data.shape)}")

    batch_size, _, depth, height, width = data.shape
    patch_depth, patch_height, patch_width = patch_size

    out_depth = depth // patch_depth
    out_height = height // patch_height
    out_width = width // patch_width

    trimmed = data[
        :,
        :,
        : out_depth * patch_depth,
        : out_height * patch_height,
        : out_width * patch_width,
    ]
    patches = trimmed.reshape(
        batch_size,
        -1,
        out_depth,
        patch_depth,
        out_height,
        patch_height,
        out_width,
        patch_width,
    )
    patch_max = patches.amax(dim=(1, 3, 5, 7))
    return patch_max.reshape(batch_size, -1)

def build_low_intensity_mask_from_patch_max(
    patch_max_intensity: torch.Tensor,
    low_intensity_ratio: float,
) -> torch.Tensor:
    """
    Select the lowest-max patches as the low_intensity group.

    Ties are resolved stably in original token order.
    """
    if not 0.0 <= low_intensity_ratio <= 1.0:
        raise ValueError(f"Expected low_intensity_ratio in [0, 1], got {low_intensity_ratio}")

    batch_size, num_tokens = patch_max_intensity.shape
    num_low = max(0, min(num_tokens, int(num_tokens * low_intensity_ratio)))
    low_mask = torch.zeros(
        batch_size,
        num_tokens,
        device=patch_max_intensity.device,
        dtype=torch.bool,
    )

    if num_low == 0:
        return low_mask
    if num_low == num_tokens:
        return torch.ones_like(low_mask)

    sorted_idx = torch.argsort(patch_max_intensity, dim=1, descending=False, stable=True)
    low_mask.scatter_(1, sorted_idx[:, :num_low], True)
    return low_mask

@dataclass
class SingleGroupMergePlan:
    src_positions: torch.Tensor
    dst_positions: torch.Tensor
    unmerged_src_positions: torch.Tensor
    selected_src_positions: torch.Tensor
    selected_dst_local: torch.Tensor

    @property
    def merge_count(self) -> int:
        return int(self.selected_src_positions.shape[0])

    @property
    def reduced_length(self) -> int:
        return int(self.unmerged_src_positions.shape[0] + self.dst_positions.shape[0])

def build_patch_token_coordinates(grid_size: tuple[int, int, int]) -> torch.Tensor:
    """
    Build patch-token coordinates in the intended (d, w, h) order.
    """
    depth, height, width = grid_size
    d_coords, h_coords, w_coords = torch.meshgrid(
        torch.arange(depth, dtype=torch.long),
        torch.arange(height, dtype=torch.long),
        torch.arange(width, dtype=torch.long),
        indexing="ij",
    )
    return torch.stack(
        (d_coords.reshape(-1), w_coords.reshape(-1), h_coords.reshape(-1)),
        dim=1,
    )

def _morton_code_from_point(point: tuple[int, int, int], bits: int) -> int:
    code = 0
    for bit in range(bits - 1, -1, -1):
        for coordinate in point:
            code = (code << 1) | ((coordinate >> bit) & 1)
    return code

def _centered_interval_sample_positions(
    ordered_positions: torch.Tensor,
    dst_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = int(ordered_positions.shape[0])
    num_dst = int(math.floor(num_tokens * dst_ratio))
    device = ordered_positions.device

    if num_dst <= 0:
        return ordered_positions, torch.empty(0, device=device, dtype=torch.long)
    if num_dst >= num_tokens:
        return torch.empty(0, device=device, dtype=torch.long), ordered_positions

    dst_local = torch.floor(
        ((torch.arange(num_dst, device=device, dtype=torch.float32) + 0.5) * num_tokens) / num_dst
    ).to(torch.long)
    dst_positions = ordered_positions[dst_local]

    src_mask = torch.ones(num_tokens, device=device, dtype=torch.bool)
    src_mask[dst_local] = False
    src_positions = ordered_positions[src_mask]
    return src_positions, dst_positions

def compute_group_merge_plan(
    patch_metric: torch.Tensor,
    src_positions: torch.Tensor,
    dst_positions: torch.Tensor,
    merge_ratio: float,
) -> SingleGroupMergePlan:
    """
    Select the actual src tokens to merge for one group.
    """
    device = patch_metric.device
    empty = torch.empty(0, device=device, dtype=torch.long)

    if merge_ratio <= 0.0 or src_positions.numel() == 0 or dst_positions.numel() == 0:
        return SingleGroupMergePlan(
            src_positions=src_positions,
            dst_positions=dst_positions,
            unmerged_src_positions=src_positions,
            selected_src_positions=empty,
            selected_dst_local=empty,
        )

    normalized_metric = patch_metric / patch_metric.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    src_metric = normalized_metric[src_positions]
    dst_metric = normalized_metric[dst_positions]
    scores = src_metric @ dst_metric.transpose(0, 1)
    add_merge_index_ops(src_metric.numel() + dst_metric.numel())
    add_merge_macs(src_metric.shape[0] * dst_metric.shape[0] * normalized_metric.shape[-1])

    desired_merges = int(
        math.floor((src_positions.shape[0] + dst_positions.shape[0]) * merge_ratio)
    )
    merge_count = min(desired_merges, int(src_positions.shape[0]))
    if merge_count <= 0:
        return SingleGroupMergePlan(
            src_positions=src_positions,
            dst_positions=dst_positions,
            unmerged_src_positions=src_positions,
            selected_src_positions=empty,
            selected_dst_local=empty,
        )

    node_max, node_idx = scores.max(dim=-1)
    selected_src_local = torch.argsort(node_max, descending=True, stable=True)[:merge_count]
    add_merge_index_ops(scores.numel() + estimate_sort_index_ops(node_max.numel()))
    selected_dst_local = node_idx[selected_src_local]
    selected_src_positions = src_positions[selected_src_local]

    unmerged_mask = torch.ones(src_positions.shape[0], device=device, dtype=torch.bool)
    unmerged_mask[selected_src_local] = False
    unmerged_src_positions = src_positions[unmerged_mask]

    return SingleGroupMergePlan(
        src_positions=src_positions,
        dst_positions=dst_positions,
        unmerged_src_positions=unmerged_src_positions,
        selected_src_positions=selected_src_positions,
        selected_dst_local=selected_dst_local,
    )

@dataclass
class OrderedPruningGroupState:
    num_tokens: int
    num_high: int
    num_low: int
    high_positions: torch.Tensor
    low_positions: torch.Tensor
    high_ordered_local_positions: torch.Tensor
    high_src_local_positions: torch.Tensor
    high_dst_local_positions: torch.Tensor
    orig_to_high: torch.Tensor

def validate_pruning_patch_embed_mode(mode: str) -> str:
    normalized = mode.lower()
    if normalized not in SUPPORTED_PRUNING_PATCH_EMBED_MODES:
        supported = ", ".join(sorted(SUPPORTED_PRUNING_PATCH_EMBED_MODES))
        raise ValueError(f"Unsupported pruning_patch_embed_mode: {mode}. Supported: {supported}")
    return normalized

def validate_pruning_patch_embed_op(op: str) -> str:
    normalized = op.lower()
    if normalized not in SUPPORTED_PRUNING_PATCH_EMBED_OPS:
        supported = ", ".join(sorted(SUPPORTED_PRUNING_PATCH_EMBED_OPS))
        raise ValueError(f"Unsupported pruning_patch_embed_op: {op}. Supported: {supported}")
    return normalized

def extract_patch_tensor(
    x: torch.Tensor,
    patch_size: tuple[int, int, int],
    grid_size: tuple[int, int, int],
) -> torch.Tensor:
    """Return non-overlapping patches in ViT token order: (B, N, C, pD, pH, pW)."""
    patch_grid = _extract_patch_grid(x, patch_size, grid_size)
    batch_size, grid_depth, grid_height, grid_width = patch_grid.shape[:4]
    return patch_grid.contiguous().reshape(
        batch_size,
        grid_depth * grid_height * grid_width,
        *patch_grid.shape[4:],
    )

def _extract_patch_grid(
    x: torch.Tensor,
    patch_size: tuple[int, int, int],
    grid_size: tuple[int, int, int],
) -> torch.Tensor:
    """Return non-overlapping patches as (B, gD, gH, gW, C, pD, pH, pW)."""
    if x.dim() == 4:
        x = x.unsqueeze(1)
    if x.dim() != 5:
        raise ValueError(f"Expected 4D or 5D input tensor, got shape {tuple(x.shape)}")

    batch_size, channels, _, _, _ = x.shape
    patch_depth, patch_height, patch_width = patch_size
    grid_depth, grid_height, grid_width = grid_size

    trimmed = x[
        :,
        :,
        : grid_depth * patch_depth,
        : grid_height * patch_height,
        : grid_width * patch_width,
    ]
    patches = trimmed.reshape(
        batch_size,
        channels,
        grid_depth,
        patch_depth,
        grid_height,
        patch_height,
        grid_width,
        patch_width,
    )
    return patches.permute(0, 2, 4, 6, 1, 3, 5, 7)

def extract_selected_patch_tensor(
    x_sample: torch.Tensor,
    positions: torch.Tensor,
    patch_size: tuple[int, int, int],
    grid_size: tuple[int, int, int],
) -> torch.Tensor:
    """Return selected patches from one sample without materializing all token patches."""
    patch_grid = _extract_patch_grid(x_sample, patch_size, grid_size)
    channels = patch_grid.shape[4]
    patch_depth, patch_height, patch_width = patch_grid.shape[5:]
    if positions.numel() == 0:
        return torch.empty(
            0,
            channels,
            patch_depth,
            patch_height,
            patch_width,
            device=x_sample.device,
            dtype=x_sample.dtype,
        )

    _, _, grid_height, grid_width = patch_grid.shape[:4]
    selected_d = positions // (grid_height * grid_width)
    selected_hw = positions % (grid_height * grid_width)
    selected_h = selected_hw // grid_width
    selected_w = selected_hw % grid_width
    return patch_grid[0, selected_d, selected_h, selected_w].contiguous()

def expand_patch_mask_to_voxel_mask(
    patch_mask: torch.Tensor,
    grid_size: tuple[int, int, int],
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    """Expand a patch-level mask shaped (B, N) to a voxel-level mask shaped (B, D, H, W)."""
    batch_size, num_tokens = patch_mask.shape
    grid_depth, grid_height, grid_width = grid_size
    expected = grid_depth * grid_height * grid_width
    if num_tokens != expected:
        raise ValueError(
            f"Patch mask token count {num_tokens} does not match grid {grid_size} ({expected})"
        )

    patch_depth, patch_height, patch_width = patch_size
    return (
        patch_mask.reshape(batch_size, grid_depth, grid_height, grid_width)
        .repeat_interleave(patch_depth, dim=1)
        .repeat_interleave(patch_height, dim=2)
        .repeat_interleave(patch_width, dim=3)
    )

def apply_low_pruning_loss_mask(
    config: object,
    model: nn.Module,
    annotations: torch.Tensor,
) -> torch.Tensor:
    if not bool(getattr(config, "low_pruning_ignore_loss", False)):
        return annotations
    if str(getattr(config, "model_name", "")).lower() not in ORDERED_PRUNING_MODEL_NAMES:
        return annotations

    tome_info = getattr(model, "_tome_info", None)
    if not isinstance(tome_info, dict):
        return annotations
    group_is_low = tome_info.get("group_is_low")
    if group_is_low is None:
        return annotations

    patch_embed = getattr(model, "patch_embed", None)
    grid_size = getattr(model, "grid_size", None)
    if patch_embed is None or grid_size is None:
        return annotations

    low_voxel_mask = expand_patch_mask_to_voxel_mask(
        group_is_low.to(device=annotations.device, dtype=torch.bool),
        tuple(grid_size),
        tuple(patch_embed.patch_size),
    )
    if low_voxel_mask.shape != annotations.shape:
        raise ValueError(
            f"Low pruning mask shape {tuple(low_voxel_mask.shape)} does not match "
            f"annotations shape {tuple(annotations.shape)}"
        )

    masked_annotations = annotations.clone()
    masked_annotations[low_voxel_mask] = int(getattr(config, "low_pruning_ignore_label", 0))
    return masked_annotations

class OrderedPruningToMeMaxViT3DLinearDecoder(nn.Module):
    """
    ViT3D linear decoder wrapper with max-based low/high pruning and ordered high-token merging.
    """

    def __init__(
        self,
        base_model: nn.Module,
        low_intensity_ratio: float = 0.5,
        merge_ratio_high: float = 0.8,
        dst_ratio_high: float | None = None,
        group_token_order: str | None = None,
        pruning_patch_embed_mode: str = "sparse",
        pruning_patch_embed_op: str = "linear",
        low_unknown_logit: float = 20.0,
        low_other_logit: float = -20.0,
        low_pruning_ignore_loss: bool = True,
        low_pruning_ignore_label: int = 0,
        merge_attn: bool = True,
        merge_mlp: bool = False,
        run_attention: bool = True,
        require_ordered_merge_config: bool = True,
    ) -> None:
        super().__init__()
        if not 0.0 <= low_intensity_ratio <= 1.0:
            raise ValueError(f"Expected low_intensity_ratio in [0, 1], got {low_intensity_ratio}")
        if not 0.0 <= merge_ratio_high <= 1.0:
            raise ValueError(f"Expected merge_ratio_high in [0, 1], got {merge_ratio_high}")
        effective_merge_attn = bool(merge_attn) and bool(run_attention)
        effective_merge_mlp = bool(merge_mlp)
        ordered_merge_requested = (effective_merge_attn or effective_merge_mlp) and float(
            merge_ratio_high
        ) > 0.0

        if dst_ratio_high is None:
            if require_ordered_merge_config or ordered_merge_requested:
                raise ValueError(f"Expected dst_ratio_high in [0, 1], got {dst_ratio_high}")
            normalized_dst_ratio_high = 0.0
        elif not 0.0 <= dst_ratio_high <= 1.0:
            raise ValueError(f"Expected dst_ratio_high in [0, 1], got {dst_ratio_high}")
        else:
            normalized_dst_ratio_high = float(dst_ratio_high)

        ordered_merge_enabled = ordered_merge_requested and normalized_dst_ratio_high > 0.0

        if group_token_order is None and (require_ordered_merge_config or ordered_merge_enabled):
            raise ValueError("group_token_order must be specified for ordered pruning.")

        normalized_order = (
            validate_group_token_order(group_token_order)
            if group_token_order is not None
            and (require_ordered_merge_config or ordered_merge_enabled)
            else None
        )
        normalized_embed_mode = validate_pruning_patch_embed_mode(pruning_patch_embed_mode)
        normalized_embed_op = validate_pruning_patch_embed_op(pruning_patch_embed_op)

        self.base_model = base_model
        self.low_intensity_ratio = low_intensity_ratio
        self.pruning_patch_embed_mode = normalized_embed_mode
        self.pruning_patch_embed_op = normalized_embed_op
        self.low_unknown_logit = float(low_unknown_logit)
        self.low_other_logit = float(low_other_logit)
        self.low_pruning_ignore_loss = bool(low_pruning_ignore_loss)
        self.low_pruning_ignore_label = int(low_pruning_ignore_label)
        self.run_attention = bool(run_attention)
        self._uses_ordered_merge = bool(ordered_merge_enabled)
        self._tome_info = {
            "size": base_model.grid_size,
            "group_is_low": None,
            "patch_max_intensity": None,
            "grouping_args": {
                "low_intensity_ratio": low_intensity_ratio,
                "group_token_order": normalized_order,
                "pruning_patch_embed_mode": normalized_embed_mode,
                "pruning_patch_embed_op": normalized_embed_op,
                "low_unknown_logit": self.low_unknown_logit,
                "low_other_logit": self.low_other_logit,
                "low_pruning_ignore_loss": self.low_pruning_ignore_loss,
                "low_pruning_ignore_label": self.low_pruning_ignore_label,
            },
            "args": {
                "merge_attn": effective_merge_attn,
                "merge_mlp": effective_merge_mlp,
                "merge_ratio_high": merge_ratio_high,
                "dst_ratio_high": normalized_dst_ratio_high,
            },
        }
        ensure_trace_store(self._tome_info)
        if require_ordered_merge_config or ordered_merge_enabled:
            self.register_buffer(
                "global_group_token_order",
                build_group_token_order(base_model.grid_size, normalized_order),
                persistent=False,
            )
        patch_depth, patch_height, patch_width = base_model.patch_embed.patch_size
        _, grid_height, grid_width = base_model.grid_size
        dense_height = grid_height * patch_height
        dense_width = grid_width * patch_width
        offset_d, offset_h, offset_w = torch.meshgrid(
            torch.arange(patch_depth, dtype=torch.long),
            torch.arange(patch_height, dtype=torch.long),
            torch.arange(patch_width, dtype=torch.long),
            indexing="ij",
        )
        self.register_buffer(
            "patch_voxel_flat_offsets",
            (offset_d * dense_height * dense_width + offset_h * dense_width + offset_w).reshape(-1),
            persistent=False,
        )

    @property
    def grid_size(self) -> tuple[int, int, int]:
        return self.base_model.grid_size

    @property
    def patch_embed(self) -> nn.Module:
        return self.base_model.patch_embed

    @property
    def use_cls_token(self) -> bool:
        return self.base_model.use_cls_token

    @property
    def num_classes(self) -> int:
        return self.base_model.num_classes

    def _drop_path1(self, block: Block, x: torch.Tensor) -> torch.Tensor:
        return block.drop_path1(x) if hasattr(block, "drop_path1") else block.drop_path(x)

    def _drop_path2(self, block: Block, x: torch.Tensor) -> torch.Tensor:
        return block.drop_path2(x) if hasattr(block, "drop_path2") else block.drop_path(x)

    def _split_sequence(
        self,
        sequence: torch.Tensor,
        high_length: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if self.base_model.use_cls_token:
            return sequence[:1, :], sequence[1 : 1 + high_length, :]
        return None, sequence[:high_length, :]

    def _combine_sequence(
        self,
        cls_token: torch.Tensor | None,
        high_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if cls_token is None:
            return high_tokens
        return torch.cat((cls_token, high_tokens), dim=0)

    def _apply_attention(self, block: Block, tokens: torch.Tensor) -> torch.Tensor:
        return block.attn(tokens.unsqueeze(0)).squeeze(0)

    def _apply_mlp(self, block: Block, tokens: torch.Tensor) -> torch.Tensor:
        return block.mlp(tokens)

    def _build_group_state(self, low_mask: torch.Tensor) -> OrderedPruningGroupState:
        token_index = torch.arange(low_mask.shape[0], device=low_mask.device, dtype=torch.long)
        high_positions = token_index[~low_mask]
        low_positions = token_index[low_mask]
        num_tokens = int(low_mask.shape[0])
        num_high = int(high_positions.shape[0])
        num_low = int(low_positions.shape[0])

        orig_to_high = torch.full((num_tokens,), -1, device=low_mask.device, dtype=torch.long)
        if num_high > 0:
            orig_to_high[high_positions] = torch.arange(
                num_high,
                device=low_mask.device,
                dtype=torch.long,
            )

        empty = torch.empty(0, device=low_mask.device, dtype=torch.long)
        if self._uses_ordered_merge:
            ordered_positions = self.global_group_token_order.to(low_mask.device)
            high_ordered_positions = ordered_positions[~low_mask[ordered_positions]]
            high_ordered_local_positions = orig_to_high[high_ordered_positions]
            args = self._tome_info["args"]
            high_src_local_positions, high_dst_local_positions = (
                _centered_interval_sample_positions(
                    high_ordered_local_positions,
                    float(args["dst_ratio_high"]),
                )
            )
        else:
            high_ordered_local_positions = empty
            high_src_local_positions = empty
            high_dst_local_positions = empty

        return OrderedPruningGroupState(
            num_tokens=num_tokens,
            num_high=num_high,
            num_low=num_low,
            high_positions=high_positions,
            low_positions=low_positions,
            high_ordered_local_positions=high_ordered_local_positions,
            high_src_local_positions=high_src_local_positions,
            high_dst_local_positions=high_dst_local_positions,
            orig_to_high=orig_to_high,
        )

    def _linear_patch_embed(self, patches: torch.Tensor) -> torch.Tensor:
        if patches.shape[0] == 0:
            return torch.empty(
                0,
                self.base_model.patch_embed.proj.out_channels,
                device=patches.device,
                dtype=patches.dtype,
            )
        weight = self.base_model.patch_embed.proj.weight.flatten(1)
        bias = self.base_model.patch_embed.proj.bias
        return F.linear(patches.reshape(patches.shape[0], -1), weight, bias)

    def _conv3d_patch_embed(self, patches: torch.Tensor) -> torch.Tensor:
        if patches.shape[0] == 0:
            return torch.empty(
                0,
                self.base_model.patch_embed.proj.out_channels,
                device=patches.device,
                dtype=patches.dtype,
            )
        return self.base_model.patch_embed.proj(patches).flatten(1)

    def _embed_dense_patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if self.pruning_patch_embed_op == "conv3d":
            return self.base_model.patch_embed(x)

        patches = extract_patch_tensor(
            x,
            tuple(self.base_model.patch_embed.patch_size),
            self.base_model.grid_size,
        )
        batch_size, num_tokens = patches.shape[:2]
        tokens = self._linear_patch_embed(patches.reshape(-1, *patches.shape[2:]))
        return tokens.reshape(batch_size, num_tokens, -1)

    def _embed_sparse_high_tokens(
        self,
        x_sample: torch.Tensor,
        high_positions: torch.Tensor,
    ) -> torch.Tensor:
        patches = extract_selected_patch_tensor(
            x_sample,
            high_positions,
            tuple(self.base_model.patch_embed.patch_size),
            self.base_model.grid_size,
        )
        if self.pruning_patch_embed_op == "conv3d":
            return self._conv3d_patch_embed(patches)
        return self._linear_patch_embed(patches)

    def _add_position_embedding(
        self,
        high_tokens: torch.Tensor,
        high_positions: torch.Tensor,
    ) -> torch.Tensor:
        if self.base_model.use_cls_token:
            patch_pos_embed = self.base_model.pos_embed[0, 1:, :]
        else:
            patch_pos_embed = self.base_model.pos_embed[0]
        if high_tokens.shape[0] == 0:
            return high_tokens
        return high_tokens + patch_pos_embed[high_positions]

    def _build_pruned_sequence(
        self,
        high_tokens: torch.Tensor,
    ) -> torch.Tensor:
        parts = []
        if self.base_model.use_cls_token and self.base_model.cls_token is not None:
            parts.append(self.base_model.cls_token.squeeze(0))
        parts.append(high_tokens)
        sequence = torch.cat(parts, dim=0) if parts else high_tokens
        return self.base_model.pos_drop(sequence)

    def _build_prune_patch_map(
        self,
        group_state: OrderedPruningGroupState,
        device: torch.device,
    ) -> torch.Tensor:
        patch_to_dst = build_identity_patch_map(1, group_state.num_tokens, device)
        if group_state.num_low > 0:
            representative = group_state.low_positions[:1]
            patch_to_dst[:, group_state.low_positions] = representative.expand(
                1,
                group_state.num_low,
            )
        return patch_to_dst

    def _patch_to_dst_from_plan(
        self,
        group_state: OrderedPruningGroupState,
        plan: SingleGroupMergePlan | None,
        device: torch.device,
    ) -> torch.Tensor:
        patch_to_dst = self._build_prune_patch_map(group_state, device)
        if plan is None or plan.merge_count <= 0:
            return patch_to_dst

        src_patch_idx = group_state.high_positions[plan.selected_src_positions].unsqueeze(0)
        dst_patch_idx = group_state.high_positions[
            plan.dst_positions[plan.selected_dst_local]
        ].unsqueeze(0)
        high_patch_map = build_patch_to_dst_from_pairs(
            batch_size=1,
            patch_count=group_state.num_tokens,
            src_patch_idx=src_patch_idx,
            dst_patch_idx=dst_patch_idx,
            device=device,
        )
        patch_to_dst[:, group_state.high_positions] = high_patch_map[:, group_state.high_positions]
        return patch_to_dst

    def _build_high_merge_plan(
        self,
        high_metric: torch.Tensor,
        group_state: OrderedPruningGroupState,
    ) -> SingleGroupMergePlan | None:
        args = self._tome_info["args"]
        if (
            float(args["merge_ratio_high"]) <= 0.0
            or group_state.num_high <= 1
            or group_state.high_src_local_positions.numel() == 0
            or group_state.high_dst_local_positions.numel() == 0
        ):
            return None

        plan = compute_group_merge_plan(
            high_metric,
            group_state.high_src_local_positions,
            group_state.high_dst_local_positions,
            float(args["merge_ratio_high"]),
        )
        if plan.merge_count <= 0:
            return None
        return plan

    def _merge_high_tokens(
        self,
        high_tokens: torch.Tensor,
        plan: SingleGroupMergePlan,
    ) -> torch.Tensor:
        dst_tokens = high_tokens[plan.dst_positions]
        merged_src = high_tokens[plan.selected_src_positions]
        scatter_index = plan.selected_dst_local[:, None].expand(-1, high_tokens.shape[-1])
        dst_tokens = dst_tokens.scatter_reduce(0, scatter_index, merged_src, reduce="mean")
        unmerged_tokens = high_tokens[plan.unmerged_src_positions]
        add_merge_index_ops(high_tokens.numel() + dst_tokens.numel() + unmerged_tokens.numel())
        return torch.cat((unmerged_tokens, dst_tokens), dim=0)

    def _restore_single_high_group(
        self,
        reduced_high_tokens: torch.Tensor,
        plan: SingleGroupMergePlan | None,
        num_high_tokens: int,
    ) -> torch.Tensor:
        if plan is None:
            return reduced_high_tokens

        restored = torch.zeros(
            num_high_tokens,
            reduced_high_tokens.shape[-1],
            device=reduced_high_tokens.device,
            dtype=reduced_high_tokens.dtype,
        )
        unmerged_length = int(plan.unmerged_src_positions.shape[0])
        unmerged_tokens = reduced_high_tokens[:unmerged_length]
        dst_tokens = reduced_high_tokens[unmerged_length:]

        restored[plan.dst_positions] = dst_tokens
        restored[plan.unmerged_src_positions] = unmerged_tokens
        restored[plan.selected_src_positions] = dst_tokens[plan.selected_dst_local]
        add_merge_index_ops(reduced_high_tokens.numel() + restored.numel())
        return restored

    def _run_pruned_sublayer(
        self,
        sequence: torch.Tensor,
        block: Block,
        norm_name: str,
        module_name: str,
        use_merge: bool,
        group_state: OrderedPruningGroupState,
        layer_index: int,
    ) -> torch.Tensor:
        normalized = getattr(block, norm_name)(sequence)
        cls_token, high_tokens = self._split_sequence(normalized, group_state.num_high)

        plan = self._build_high_merge_plan(high_tokens, group_state) if use_merge else None
        high_input = self._merge_high_tokens(high_tokens, plan) if plan is not None else high_tokens

        if use_merge and is_trace_enabled(self._tome_info):
            append_trace_event(
                self._tome_info,
                layer_index=layer_index,
                event_kind=module_name,
                patch_to_dst=self._patch_to_dst_from_plan(group_state, plan, sequence.device),
                token_count_before=group_state.num_tokens,
                token_count_after=int(high_input.shape[0]),
                metadata=self._merge_trace_metadata(plan, group_state),
            )

        reduced_sequence = self._combine_sequence(cls_token, high_input)
        if module_name == "attn":
            reduced_output = self._apply_attention(block, reduced_sequence)
        elif module_name == "mlp":
            reduced_output = self._apply_mlp(block, reduced_sequence)
        else:
            raise ValueError(f"Unsupported module_name: {module_name}")

        cls_out, high_reduced_out = self._split_sequence(reduced_output, int(high_input.shape[0]))
        restored_high = self._restore_single_high_group(
            high_reduced_out,
            plan,
            group_state.num_high,
        )
        residual = self._combine_sequence(cls_out, restored_high)
        if module_name == "attn":
            return sequence + self._drop_path1(block, residual)
        return sequence + self._drop_path2(block, residual)

    def _merge_trace_metadata(
        self,
        plan: SingleGroupMergePlan | None,
        group_state: OrderedPruningGroupState,
    ) -> dict[str, int | bool]:
        return {
            "high_merge_count": int(plan.merge_count) if plan is not None else 0,
            "low_token_count": group_state.num_low,
            "pruned": True,
        }

    def _forward_sample(
        self,
        sequence: torch.Tensor,
        group_state: OrderedPruningGroupState,
    ) -> torch.Tensor:
        if group_state.num_high == 0:
            return torch.empty(
                0,
                self.base_model.pos_embed.shape[-1],
                device=sequence.device,
                dtype=sequence.dtype,
            )

        x = sequence
        args = self._tome_info["args"]
        use_attn_merge = (
            self.run_attention
            and self._uses_ordered_merge
            and bool(args["merge_attn"])
            and float(args["merge_ratio_high"]) > 0.0
        )
        use_mlp_merge = (
            self._uses_ordered_merge
            and bool(args["merge_mlp"])
            and float(args["merge_ratio_high"]) > 0.0
        )
        for layer_index, block in enumerate(self.base_model.blocks):
            if self.run_attention:
                x = self._run_pruned_sublayer(
                    x,
                    block,
                    norm_name="norm1",
                    module_name="attn",
                    use_merge=use_attn_merge,
                    group_state=group_state,
                    layer_index=layer_index,
                )
            x = self._run_pruned_sublayer(
                x,
                block,
                norm_name="norm2",
                module_name="mlp",
                use_merge=use_mlp_merge,
                group_state=group_state,
                layer_index=layer_index,
            )
        x = self.base_model.norm(x)
        _, high_tokens = self._split_sequence(x, group_state.num_high)
        return high_tokens

    def _forward_high_features(
        self,
        x: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[OrderedPruningGroupState]]:
        raw_input = x if x.dim() == 5 else x.unsqueeze(1)
        patch_max_intensity = calculate_patch_max_intensity(
            raw_input,
            tuple(self.base_model.patch_embed.patch_size),
        )
        group_is_low = build_low_intensity_mask_from_patch_max(
            patch_max_intensity,
            self.low_intensity_ratio,
        )
        self._tome_info["patch_max_intensity"] = patch_max_intensity
        self._tome_info["group_is_low"] = group_is_low

        dense_patch_tokens = None
        if self.pruning_patch_embed_mode == "dense":
            dense_patch_tokens = self._embed_dense_patch_tokens(raw_input)

        high_outputs: list[torch.Tensor] = []
        group_states: list[OrderedPruningGroupState] = []
        for batch_index in range(raw_input.shape[0]):
            group_state = self._build_group_state(group_is_low[batch_index])
            group_states.append(group_state)

            if dense_patch_tokens is None:
                high_tokens = self._embed_sparse_high_tokens(
                    raw_input[batch_index : batch_index + 1],
                    group_state.high_positions,
                )
            else:
                high_tokens = dense_patch_tokens[batch_index, group_state.high_positions]
                add_merge_index_ops(high_tokens.numel())

            high_tokens = self._add_position_embedding(high_tokens, group_state.high_positions)
            sequence = self._build_pruned_sequence(high_tokens)
            if is_trace_enabled(self._tome_info):
                append_trace_event(
                    self._tome_info,
                    layer_index=None,
                    event_kind="encoder_prune",
                    patch_to_dst=self._build_prune_patch_map(group_state, raw_input.device),
                    token_count_before=group_state.num_tokens,
                    token_count_after=group_state.num_high,
                    persistent=True,
                    metadata={
                        "low_token_count": group_state.num_low,
                        "patch_embed_mode": self.pruning_patch_embed_mode,
                        "patch_embed_op": self.pruning_patch_embed_op,
                    },
                )
            high_outputs.append(self._forward_sample(sequence, group_state))
        return high_outputs, group_states

    def _build_unknown_logits(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        grid_depth, grid_height, grid_width = self.base_model.grid_size
        patch_depth, patch_height, patch_width = self.base_model.patch_embed.patch_size
        logits = torch.full(
            (
                batch_size,
                self.base_model.num_classes,
                grid_depth * patch_depth,
                grid_height * patch_height,
                grid_width * patch_width,
            ),
            self.low_other_logit,
            device=device,
            dtype=dtype,
        )
        logits[:, 0, :, :, :] = self.low_unknown_logit
        return logits

    def _decode_high_patch_logits(
        self,
        high_tokens: torch.Tensor,
        group_state: OrderedPruningGroupState,
    ) -> torch.Tensor:
        patch_depth, patch_height, patch_width = self.base_model.patch_embed.patch_size

        if hasattr(self.base_model, "patch_classifier"):
            high_logits = self.base_model.patch_classifier(high_tokens)
            return high_logits.reshape(
                group_state.num_high,
                self.base_model.num_classes,
                patch_depth,
                patch_height,
                patch_width,
            )

        patch_voxels = patch_depth * patch_height * patch_width
        patch_features = self.base_model.patch_to_features(high_tokens)
        channels = patch_features.shape[-1] // patch_voxels
        patch_features = patch_features.reshape(
            group_state.num_high,
            channels,
            patch_depth,
            patch_height,
            patch_width,
        )
        voxel_features = patch_features.permute(0, 2, 3, 4, 1).reshape(-1, channels)
        high_logits = self.base_model.voxel_classifier(voxel_features)
        return high_logits.reshape(
            group_state.num_high,
            patch_depth,
            patch_height,
            patch_width,
            self.base_model.num_classes,
        ).permute(0, 4, 1, 2, 3)

    def _scatter_high_logits(
        self,
        output_logits: torch.Tensor,
        batch_index: int,
        high_tokens: torch.Tensor,
        group_state: OrderedPruningGroupState,
    ) -> None:
        if group_state.num_high == 0:
            return

        patch_depth, patch_height, patch_width = self.base_model.patch_embed.patch_size
        _, grid_height, grid_width = self.base_model.grid_size
        _, _, _, height, width = output_logits.shape
        patch_voxels = patch_depth * patch_height * patch_width

        high_logits = self._decode_high_patch_logits(high_tokens, group_state)

        positions = group_state.high_positions
        patch_d = positions // (grid_height * grid_width)
        patch_hw = positions % (grid_height * grid_width)
        patch_h = patch_hw // grid_width
        patch_w = patch_hw % grid_width
        starts = (
            patch_d * patch_depth * height * width
            + patch_h * patch_height * width
            + patch_w * patch_width
        )

        offsets = self.patch_voxel_flat_offsets
        flat_indices = starts[:, None] + offsets[None, :]

        sample_logits = output_logits[batch_index].reshape(self.base_model.num_classes, -1)
        scatter_index = flat_indices.unsqueeze(0).expand(
            self.base_model.num_classes,
            group_state.num_high,
            patch_voxels,
        )
        scatter_values = high_logits.reshape(
            group_state.num_high,
            self.base_model.num_classes,
            patch_voxels,
        ).permute(1, 0, 2)
        sample_logits.scatter_(
            1,
            scatter_index.reshape(self.base_model.num_classes, -1),
            scatter_values.reshape(self.base_model.num_classes, -1),
        )

    def _low_region_prediction_label(
        self,
        use_threshold_prediction: bool,
        prediction_threshold: float,
    ) -> int:
        low_logits = [self.low_unknown_logit] + [self.low_other_logit] * (
            self.base_model.num_classes - 1
        )
        max_index = max(range(len(low_logits)), key=low_logits.__getitem__)
        if not use_threshold_prediction:
            return max_index

        max_logit = low_logits[max_index]
        denominator = sum(math.exp(logit - max_logit) for logit in low_logits)
        max_prob = 1.0 / denominator
        return max_index if max_prob >= prediction_threshold else -1

    def _scatter_high_labels(
        self,
        output_labels: torch.Tensor,
        batch_index: int,
        high_tokens: torch.Tensor,
        group_state: OrderedPruningGroupState,
        use_threshold_prediction: bool,
        prediction_threshold: float,
    ) -> None:
        if group_state.num_high == 0:
            return

        patch_depth, patch_height, patch_width = self.base_model.patch_embed.patch_size
        _, grid_height, grid_width = self.base_model.grid_size
        _, _depth, height, width = output_labels.shape

        high_logits = self._decode_high_patch_logits(high_tokens, group_state)
        high_logits = high_logits.permute(0, 2, 3, 4, 1).reshape(
            -1,
            self.base_model.num_classes,
        )
        if use_threshold_prediction:
            high_probs = torch.softmax(high_logits, dim=-1)
            max_probs, high_labels = torch.max(high_probs, dim=-1)
            high_labels = torch.where(
                max_probs >= prediction_threshold,
                high_labels,
                torch.full_like(high_labels, -1),
            )
        else:
            high_labels = torch.argmax(high_logits, dim=-1)
        high_labels = high_labels.reshape(
            group_state.num_high,
            patch_depth,
            patch_height,
            patch_width,
        )

        positions = group_state.high_positions
        patch_d = positions // (grid_height * grid_width)
        patch_hw = positions % (grid_height * grid_width)
        patch_h = patch_hw // grid_width
        patch_w = patch_hw % grid_width
        starts = (
            patch_d * patch_depth * height * width
            + patch_h * patch_height * width
            + patch_w * patch_width
        )

        flat_indices = starts[:, None] + self.patch_voxel_flat_offsets[None, :]
        sample_labels = output_labels[batch_index].reshape(-1)
        sample_labels.scatter_(0, flat_indices.reshape(-1), high_labels.reshape(-1))

    def predict_labels_fast(
        self,
        x: torch.Tensor,
        use_threshold_prediction: bool = False,
        prediction_threshold: float = 0.5,
    ) -> torch.Tensor:
        high_outputs, group_states = self._forward_high_features(x)
        batch_size = x.shape[0]
        grid_depth, grid_height, grid_width = self.base_model.grid_size
        patch_depth, patch_height, patch_width = self.base_model.patch_embed.patch_size
        low_label = self._low_region_prediction_label(
            use_threshold_prediction,
            prediction_threshold,
        )
        output_labels = torch.full(
            (
                batch_size,
                grid_depth * patch_depth,
                grid_height * patch_height,
                grid_width * patch_width,
            ),
            low_label,
            device=x.device,
            dtype=torch.long,
        )
        for batch_index, (high_tokens, group_state) in enumerate(zip(high_outputs, group_states)):
            self._scatter_high_labels(
                output_labels,
                batch_index,
                high_tokens,
                group_state,
                use_threshold_prediction,
                prediction_threshold,
            )
        return output_labels

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        high_outputs, group_states = self._forward_high_features(x)
        batch_size = x.shape[0]
        output = torch.zeros(
            batch_size,
            self.base_model.grid_size[0]
            * self.base_model.grid_size[1]
            * self.base_model.grid_size[2],
            self.base_model.pos_embed.shape[-1],
            device=x.device,
            dtype=x.dtype,
        )
        for batch_index, (high_tokens, group_state) in enumerate(zip(high_outputs, group_states)):
            if group_state.num_high > 0:
                output[batch_index, group_state.high_positions] = high_tokens
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        high_outputs, group_states = self._forward_high_features(x)
        batch_size = x.shape[0]
        dtype = high_outputs[0].dtype if high_outputs else x.dtype
        output_logits = self._build_unknown_logits(batch_size, x.device, dtype)
        for batch_index, (high_tokens, group_state) in enumerate(zip(high_outputs, group_states)):
            self._scatter_high_logits(output_logits, batch_index, high_tokens, group_state)
        return output_logits

def apply_intensity_group_tome_max_ordered_pruning_patch(
    model: nn.Module,
    low_intensity_ratio: float = 0.5,
    merge_ratio_high: float = 0.8,
    dst_ratio_high: float | None = None,
    group_token_order: str | None = None,
    pruning_patch_embed_mode: str = "sparse",
    pruning_patch_embed_op: str = "linear",
    low_unknown_logit: float = 20.0,
    low_other_logit: float = -20.0,
    low_pruning_ignore_loss: bool = True,
    low_pruning_ignore_label: int = 0,
    merge_attn: bool = True,
    merge_mlp: bool = False,
) -> OrderedPruningToMeMaxViT3DLinearDecoder:
    return OrderedPruningToMeMaxViT3DLinearDecoder(
        base_model=model,
        low_intensity_ratio=low_intensity_ratio,
        merge_ratio_high=merge_ratio_high,
        dst_ratio_high=dst_ratio_high,
        group_token_order=group_token_order,
        pruning_patch_embed_mode=pruning_patch_embed_mode,
        pruning_patch_embed_op=pruning_patch_embed_op,
        low_unknown_logit=low_unknown_logit,
        low_other_logit=low_other_logit,
        low_pruning_ignore_loss=low_pruning_ignore_loss,
        low_pruning_ignore_label=low_pruning_ignore_label,
        merge_attn=merge_attn,
        merge_mlp=merge_mlp,
    )

def build_group_token_order(
    grid_size: tuple[int, int, int],
    group_token_order: str,
) -> torch.Tensor:
    """
    Build a global token order over the patch grid.
    """
    normalized_order = validate_group_token_order(group_token_order)
    coordinates = build_patch_token_coordinates(grid_size)
    max_coordinate = max(grid_size) - 1
    bits = max(1, int(max_coordinate).bit_length())
    codes = [_morton_code_from_point(tuple(point.tolist()), bits) for point in coordinates]

    order = sorted(range(len(codes)), key=lambda index: (codes[index], index))
    return torch.tensor(order, dtype=torch.long)

def build_model(config: Any) -> nn.Module:
    """Build the single supported FWL-ToPM model from a loaded config."""
    base_model = ViT3DLinearDecoderLight(
        input_size=tuple(reversed(tuple(config.target_size))),
        patch_size=tuple(config.patch_size),
        in_chans=int(config.n_channels),
        num_classes=int(config.num_classes),
        embed_dim=int(config.encoder_embed_dim),
        depth=int(config.encoder_depth),
        num_heads=int(config.encoder_num_heads),
        mlp_ratio=float(config.mlp_ratio),
        drop_rate=float(config.drop_rate),
        attn_drop_rate=float(config.attn_drop_rate),
        drop_path_rate=float(config.drop_path_rate),
        bilinear=False,
    )
    return apply_intensity_group_tome_max_ordered_pruning_patch(
        base_model,
        low_intensity_ratio=float(config.low_intensity_ratio),
        merge_ratio_high=float(config.merge_ratio_high),
        dst_ratio_high=float(config.dst_ratio_high),
        group_token_order="morton",
        pruning_patch_embed_mode="sparse",
        pruning_patch_embed_op="conv3d",
        low_unknown_logit=20.0,
        low_other_logit=-20.0,
        low_pruning_ignore_loss=True,
        low_pruning_ignore_label=-1,
        merge_attn=bool(config.merge_attn),
        merge_mlp=bool(config.merge_mlp),
    )
