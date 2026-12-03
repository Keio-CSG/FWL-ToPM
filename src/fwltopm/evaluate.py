from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from scipy.signal import find_peaks, peak_widths
from tqdm import tqdm

from .config import load_config, require_directory_lists, resolve_path
from .data import (
    iter_test_frames,
    random_crop_pair,
    select_test_frame_pairs,
)
from .model import FWL_TOPM_MODEL_NAME, build_model


CLASS_NAMES = ("Noise", "Object", "Glass", "Ghost")


def _predict_crops(
    model: torch.nn.Module,
    crops: list[np.ndarray],
    device: torch.device,
    threshold: float,
) -> list[np.ndarray]:
    inputs = torch.from_numpy(np.stack(crops)).float().permute(0, 3, 2, 1).unsqueeze(1)
    with torch.inference_mode():
        logits = model(inputs.to(device, non_blocking=True))
        probabilities = torch.softmax(logits, dim=1)
        max_probability, predicted = probabilities.max(dim=1)
        predicted[max_probability < threshold] = 0
    return [item.transpose(2, 1, 0).astype(np.uint8) for item in predicted.cpu().numpy()]


def _detect_peaks(voxel: np.ndarray) -> np.ndarray:
    """Find temporal peaks with the same rule used by hist_lidar evaluation."""
    raw_input = voxel.transpose(2, 1, 0)
    peaks: list[tuple[int, int, int]] = []
    _, height, width = raw_input.shape
    for y in range(height):
        for x in range(width):
            waveform = raw_input[:, y, x]
            peak_indices, _ = find_peaks(waveform, height=np.max(waveform) * 0.1)
            if peak_indices.size:
                widths = peak_widths(waveform, peak_indices, rel_height=0.5)[0]
                peak_indices = peak_indices[widths >= 3]
            peaks.extend((int(depth), y, x) for depth in peak_indices)
    return np.asarray(peaks, dtype=np.int64).reshape(-1, 3)


def _peak_confusion_matrix(
    voxel: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    peaks = _detect_peaks(voxel)
    if peaks.size == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)

    raw_truth = truth.transpose(2, 1, 0)
    raw_prediction = prediction.transpose(2, 1, 0)
    depths, ys, xs = peaks.T
    peak_truth = raw_truth[depths, ys, xs]
    peak_prediction = raw_prediction[depths, ys, xs]
    encoded = peak_truth.astype(np.int64) * num_classes + peak_prediction.astype(np.int64)
    return np.bincount(encoded, minlength=num_classes**2).reshape(num_classes, num_classes)


def _report_metrics(confusion: np.ndarray) -> None:
    diagonal = np.diag(confusion).astype(np.float64)
    ground_truth_counts = confusion.sum(axis=1)
    prediction_counts = confusion.sum(axis=0)
    precision = diagonal / np.maximum(prediction_counts, 1)
    recall = diagonal / np.maximum(ground_truth_counts, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    print("Per-class metrics:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"  {class_name}: precision={precision[class_id]:.4f} "
            f"recall={recall[class_id]:.4f} f1={f1[class_id]:.4f}"
        )
    print(f"F1-mean (Object, Glass, Ghost): {float(np.mean(f1[1:])):.4f}")


def evaluate(config_path: str | Path) -> None:
    config = load_config(config_path)
    if str(getattr(config, "config_name", "test")).lower() != "test":
        raise ValueError("The evaluation entry point requires config_name: test")
    require_directory_lists(config, "test_voxel_dirs", "test_annotation_dirs")
    if not config.checkpoint_path:
        raise ValueError("Set checkpoint_path in the test config before evaluation")

    # Match the source test script: crop positions are random but reproducible by seed.
    random.seed(int(getattr(config, "seed", 42)))

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    checkpoint_path = resolve_path(config.checkpoint_path, config)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Model: {FWL_TOPM_MODEL_NAME} | device: {device} | checkpoint: {checkpoint_path}")

    num_classes = int(config.num_classes)
    total_peak_confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    target_size = tuple(int(value) for value in config.target_size)
    batch_size = int(config.batch_size)
    test_pairs = select_test_frame_pairs(config)
    total_batches = (len(test_pairs) + batch_size - 1) // batch_size
    pending: list[tuple[np.ndarray, np.ndarray]] = []

    def evaluate_batch(batch: list[tuple[np.ndarray, np.ndarray]]) -> None:
        nonlocal total_peak_confusion
        crops = [item[0] for item in batch]
        predictions = _predict_crops(
            model, crops, device, float(config.prediction_threshold)
        )
        for (voxel, annotation), prediction in zip(batch, predictions, strict=True):
            total_peak_confusion += _peak_confusion_matrix(
                voxel, annotation, prediction, num_classes
            )

    with tqdm(total=total_batches, leave=False) as progress:
        for _, voxel, annotation in iter_test_frames(config, test_pairs):
            voxel_crop, annotation_crop = random_crop_pair(voxel, annotation, target_size)
            pending.append((voxel_crop, annotation_crop))
            if len(pending) == batch_size:
                evaluate_batch(pending)
                progress.update(1)
                pending = []
        if pending:
            evaluate_batch(pending)
            progress.update(1)
    _report_metrics(total_peak_confusion)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FWL-ToPM")
    parser.add_argument("--config", required=True, help="Test YAML config")
    args = parser.parse_args()
    evaluate(args.config)


if __name__ == "__main__":
    main()
