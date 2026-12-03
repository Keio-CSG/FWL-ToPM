from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fwltopm.config import load_config, require_directory_lists, resolve_path
from fwltopm.data import load_b2
from fwltopm.model import FWL_TOPM_MODEL_NAME, build_model


WARMUP_ITERATIONS = 5
MEASURE_ITERATIONS = 20


def _load_first_frame(config: Any) -> tuple[np.ndarray, Path]:
    voxel_dirs = getattr(config, "test_voxel_dirs", None) or []
    directories = [resolve_path(value, config) for value in voxel_dirs]
    for voxel_dir in directories:
        if not voxel_dir.is_dir():
            raise FileNotFoundError(f"Test voxel directory not found: {voxel_dir}")

    for voxel_dir in directories:
        voxel_files = sorted(
            path
            for path in voxel_dir.glob("*_voxel.b2")
            if not path.name.endswith("_annotation_voxel.b2")
        )
        if not voxel_files:
            continue

        voxel_path = voxel_files[0]
        frame = load_b2(voxel_path)
        if frame.ndim != 3:
            raise ValueError(f"Expected an (X, Y, Z) voxel array, got shape {frame.shape}")

        y_start = int(config.y_crop_bottom)
        y_end = frame.shape[1] - int(config.y_crop_top)
        z_start = int(config.z_crop_front)
        z_end = frame.shape[2] - int(config.z_crop_back)
        if y_start >= y_end or z_start >= z_end:
            raise ValueError("Configured Y/Z crop removes the complete voxel frame")
        frame = frame[:, y_start:y_end, z_start:z_end]
        if frame.size == 0:
            continue

        target_size = tuple(int(value) for value in config.target_size)
        if frame.shape[2] != target_size[2]:
            raise ValueError(
                f"Cropped frame Z size {frame.shape[2]} must match "
                f"target_size[2] ({target_size[2]})"
            )
        return frame, voxel_path

    raise FileNotFoundError("No *_voxel.b2 frame found in test_voxel_dirs")


def _window_positions(
    frame_shape: tuple[int, int, int], target_size: tuple[int, int, int]
) -> list[tuple[int, int]]:
    frame_x, frame_y, _ = frame_shape
    window_x, window_y, _ = target_size
    count_x = (frame_x + window_x - 1) // window_x
    count_y = (frame_y + window_y - 1) // window_y
    return [
        (
            min(index_x * window_x, frame_x - window_x) if frame_x >= window_x else 0,
            min(index_y * window_y, frame_y - window_y) if frame_y >= window_y else 0,
        )
        for index_x in range(count_x)
        for index_y in range(count_y)
    ]


def _predict_fast_frame_time(
    model: torch.nn.Module,
    frame: np.ndarray,
    target_size: tuple[int, int, int],
    device: torch.device,
    prediction_threshold: float,
) -> float:
    positions = _window_positions(frame.shape, target_size)
    window_x, window_y, _ = target_size

    with torch.no_grad():
        frame_gpu = torch.from_numpy(np.ascontiguousarray(frame)).float().to(device)
        frame_gpu = frame_gpu.permute(2, 1, 0)
        z_size = frame_gpu.shape[0]
        output_gpu = torch.zeros(frame_gpu.shape, dtype=torch.int32, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()

        for start_x, start_y in positions:
            end_x = min(start_x + window_x, frame.shape[0])
            end_y = min(start_y + window_y, frame.shape[1])
            slice_w = end_x - start_x
            slice_h = end_y - start_y
            window = frame_gpu[:, start_y:end_y, start_x:end_x]

            if slice_w < window_x or slice_h < window_y:
                padded = torch.zeros(z_size, window_y, window_x, device=device)
                padded[:, :slice_h, :slice_w] = window
                window = padded

            predictions = model.predict_labels_fast(
                window.unsqueeze(0).unsqueeze(0),
                use_threshold_prediction=True,
                prediction_threshold=prediction_threshold,
            )
            prediction = predictions.squeeze(0).to(torch.int32)
            output_gpu[:, start_y:end_y, start_x:end_x] = prediction[
                :, :slice_h, :slice_w
            ]

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter() - start_time


def measure_fast_fps(
    model: torch.nn.Module,
    frame: np.ndarray,
    target_size: tuple[int, int, int],
    device: torch.device,
    prediction_threshold: float,
) -> float:
    for _ in range(WARMUP_ITERATIONS):
        _predict_fast_frame_time(model, frame, target_size, device, prediction_threshold)

    times = [
        _predict_fast_frame_time(model, frame, target_size, device, prediction_threshold)
        for _ in range(MEASURE_ITERATIONS)
    ]
    average_time = sum(times) / len(times)
    return 1.0 / average_time if average_time > 0 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure full-frame Fast FPS for FWL-ToPM")
    parser.add_argument("--config", required=True, help="Test YAML config")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        if str(getattr(config, "config_name", "test")).lower() != "test":
            raise ValueError("The benchmark requires config_name: test")
        require_directory_lists(config, "test_voxel_dirs")

        seed = int(getattr(config, "seed", 42))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        model = build_model(config).to(device)
        if config.checkpoint_path:
            checkpoint_path = resolve_path(config.checkpoint_path, config)
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
            state = torch.load(checkpoint_path, map_location=device, weights_only=True)
            model.load_state_dict(state, strict=True)
        model.eval()

        frame, _ = _load_first_frame(config)
        fps = measure_fast_fps(
            model=model,
            frame=frame,
            target_size=tuple(int(value) for value in config.target_size),
            device=device,
            prediction_threshold=float(config.prediction_threshold),
        )
        print(f"Full Frame FPS: {fps:.2f}")
        return 0
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
