from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import blosc2
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import resolve_path


@dataclass(frozen=True)
class FramePair:
    key: str
    voxel_path: Path
    annotation_path: Path


def _stem(path: Path, suffix: str) -> str:
    if not path.name.endswith(suffix):
        raise ValueError(f"Unexpected data filename: {path}")
    return path.name[: -len(suffix)]


def collect_frame_pairs(config: Any, voxel_key: str, annotation_key: str) -> list[FramePair]:
    voxel_dirs = getattr(config, voxel_key, None) or []
    annotation_dirs = getattr(config, annotation_key, None) or []
    if not voxel_dirs or not annotation_dirs:
        raise ValueError(f"Both {voxel_key} and {annotation_key} must be populated")
    if len(voxel_dirs) != len(annotation_dirs):
        raise ValueError(
            f"{voxel_key} and {annotation_key} must have the same number of directories"
        )

    pairs: list[FramePair] = []
    for voxel_value, annotation_value in zip(voxel_dirs, annotation_dirs, strict=True):
        voxel_dir = resolve_path(voxel_value, config)
        annotation_dir = resolve_path(annotation_value, config)
        if not voxel_dir.is_dir():
            raise FileNotFoundError(f"Voxel directory not found: {voxel_dir}")
        if not annotation_dir.is_dir():
            raise FileNotFoundError(f"Annotation directory not found: {annotation_dir}")

        voxel_files = {
            _stem(path, "_voxel.b2"): path
            for path in voxel_dir.glob("*_voxel.b2")
            if not path.name.endswith("_annotation_voxel.b2")
        }
        annotation_files = {
            _stem(path, "_annotation_voxel.b2"): path
            for path in annotation_dir.glob("*_annotation_voxel.b2")
        }
        missing_annotation = sorted(set(voxel_files) - set(annotation_files))
        missing_voxel = sorted(set(annotation_files) - set(voxel_files))
        if missing_annotation or missing_voxel:
            raise ValueError(
                f"Unpaired .b2 files for {voxel_dir} and {annotation_dir}: "
                f"missing annotations={missing_annotation[:5]}, "
                f"missing voxels={missing_voxel[:5]}"
            )
        pairs.extend(
            FramePair(key, voxel_files[key], annotation_files[key])
            for key in sorted(voxel_files)
        )

    if not pairs:
        raise FileNotFoundError("No matching *_voxel.b2 / *_annotation_voxel.b2 files found")
    return pairs


def load_b2(path: Path) -> np.ndarray:
    return np.asarray(blosc2.load_array(path)).copy()


def crop_sensor_axes(
    voxel: np.ndarray, annotation: np.ndarray, config: Any
) -> tuple[np.ndarray, np.ndarray]:
    if voxel.shape != annotation.shape:
        raise ValueError(
            f"Voxel and annotation shapes differ: {voxel.shape} != {annotation.shape}"
        )
    if voxel.ndim != 3:
        raise ValueError(f"Expected an (X, Y, Z) voxel array, got shape {voxel.shape}")

    y_start = int(config.y_crop_bottom)
    y_end = voxel.shape[1] - int(config.y_crop_top)
    z_start = int(config.z_crop_front)
    z_end = voxel.shape[2] - int(config.z_crop_back)
    if y_start >= y_end or z_start >= z_end:
        raise ValueError("Configured Y/Z crop removes the complete voxel volume")
    return (
        voxel[:, y_start:y_end, z_start:z_end],
        annotation[:, y_start:y_end, z_start:z_end],
    )


def random_crop_pair(
    voxel: np.ndarray,
    annotation: np.ndarray,
    target_size: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    starts: list[int] = []
    for current, target in zip(voxel.shape, target_size, strict=True):
        if current < target:
            raise ValueError(f"target_size={target_size} exceeds cropped data shape={voxel.shape}")
        max_start = current - target
        starts.append(random.randint(0, max_start) if max_start else 0)
    x, y, z = starts
    sx, sy, sz = target_size
    return voxel[x : x + sx, y : y + sy, z : z + sz], annotation[
        x : x + sx, y : y + sy, z : z + sz
    ]


class TrainingVoxelDataset(Dataset[dict[str, Any]]):
    def __init__(self, config: Any, voxel_key: str, annotation_key: str) -> None:
        self.config = config
        self.pairs = collect_frame_pairs(config, voxel_key, annotation_key)
        divide = int(config.divide)
        if divide < 1:
            raise ValueError("divide must be a positive integer")
        if divide > 1:
            sample_count = len(self.pairs) // divide
            if sample_count == 0:
                raise ValueError(f"divide={divide} leaves no training frames")
            self.pairs = sorted(random.sample(self.pairs, sample_count), key=lambda pair: pair.key)
        self.target_size = tuple(int(value) for value in config.target_size)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        pair = self.pairs[index]
        voxel, annotation = crop_sensor_axes(
            load_b2(pair.voxel_path), load_b2(pair.annotation_path), self.config
        )
        voxel, annotation = random_crop_pair(voxel, annotation, self.target_size)
        return {"frame_id": pair.key, "voxel": voxel, "annotation": annotation}


def voxel_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    voxel = torch.from_numpy(np.stack([item["voxel"] for item in batch])).float()
    annotation = torch.from_numpy(np.stack([item["annotation"] for item in batch])).long()
    return {
        "frame_ids": [item["frame_id"] for item in batch],
        "voxel_grids": voxel.permute(0, 3, 2, 1).unsqueeze(1).contiguous(),
        "annotations": annotation.permute(0, 3, 2, 1).contiguous(),
    }


def select_test_frame_pairs(config: Any) -> list[FramePair]:
    pairs = collect_frame_pairs(config, "test_voxel_dirs", "test_annotation_dirs")
    divide = int(config.divide)
    if divide < 1:
        raise ValueError("divide must be a positive integer")
    if divide > 1:
        sample_count = len(pairs) // divide
        if sample_count == 0:
            raise ValueError(f"divide={divide} leaves no test frames")
        pairs = sorted(random.sample(pairs, sample_count), key=lambda pair: pair.key)
    return pairs


def iter_test_frames(
    config: Any, pairs: list[FramePair] | None = None
) -> Iterator[tuple[FramePair, np.ndarray, np.ndarray]]:
    if pairs is None:
        pairs = select_test_frame_pairs(config)

    for pair in pairs:
        voxel, annotation = crop_sensor_axes(
            load_b2(pair.voxel_path), load_b2(pair.annotation_path), config
        )
        yield pair, voxel, annotation


