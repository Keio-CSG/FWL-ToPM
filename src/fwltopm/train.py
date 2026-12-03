from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config, require_directory_lists, resolve_path
from .data import TrainingVoxelDataset, voxel_collate
from .loss import FocalLoss
from .model import FWL_TOPM_MODEL_NAME, apply_low_pruning_loss_mask, build_model


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_seed(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _run_epoch(
    config: Any,
    model: torch.nn.Module,
    loader: DataLoader[Any],
    loss_fn: FocalLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    batch_count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in tqdm(loader, leave=False):
            voxels = batch["voxel_grids"].to(device, non_blocking=True)
            annotations = batch["annotations"].to(device, non_blocking=True)
            logits = model(voxels)
            targets = apply_low_pruning_loss_mask(config, model, annotations)
            loss = loss_fn(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach().item())
            batch_count += 1
    if batch_count == 0:
        raise ValueError("The dataset produced no batches")
    return total_loss / batch_count


def train(config_path: str | Path) -> None:
    config = load_config(config_path)
    if str(getattr(config, "config_name", "train")).lower() != "train":
        raise ValueError("The training entry point requires config_name: train")
    if float(config.lr) <= 0:
        raise ValueError("lr must be positive")
    if int(config.save_model_interval) < 1:
        raise ValueError("save_model_interval must be positive")
    require_directory_lists(
        config,
        "train_voxel_dirs",
        "train_annotation_dirs",
        "valid_voxel_dirs",
        "valid_annotation_dirs",
    )
    _set_seed(int(config.seed))
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"Model: {config.model_name} | device: {device}")

    model = build_model(config).to(device)
    loss_fn = FocalLoss(config.focal_alpha, gamma=config.focal_gamma, ignore_index=-1).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.lr),
        betas=tuple(float(value) for value in config.betas),
        eps=float(config.eps),
        weight_decay=float(config.weight_decay),
    )
    scheduler = CosineLRScheduler(
        optimizer,
        t_initial=int(config.epochs),
        lr_min=float(config.eta_min),
        warmup_t=int(config.warmup_epochs),
        warmup_lr_init=float(config.lr) * 0.1,
    )

    train_dataset = TrainingVoxelDataset(config, "train_voxel_dirs", "train_annotation_dirs")
    valid_dataset = TrainingVoxelDataset(config, "valid_voxel_dirs", "valid_annotation_dirs")
    train_generator = torch.Generator().manual_seed(int(config.seed))
    valid_generator = torch.Generator().manual_seed(int(config.seed) + 1)
    loader_options = {
        "batch_size": int(config.batch_size),
        "num_workers": int(config.num_workers),
        "collate_fn": voxel_collate,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": _worker_seed,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=train_generator,
        **loader_options,
    )
    valid_loader = DataLoader(
        valid_dataset,
        shuffle=False,
        generator=valid_generator,
        **loader_options,
    )

    output_dir = resolve_path(config.save_model_dir, config)
    output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(int(config.epochs)):
        train_loss = _run_epoch(config, model, train_loader, loss_fn, device, optimizer)
        valid_loss = _run_epoch(config, model, valid_loader, loss_fn, device, None)
        scheduler.step(epoch + 1)
        learning_rate = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch + 1:03d}/{int(config.epochs)} "
            f"train_loss={train_loss:.6f} valid_loss={valid_loss:.6f} lr={learning_rate:.3g}"
        )
        if (epoch + 1) % int(config.save_model_interval) == 0:
            checkpoint = output_dir / f"{FWL_TOPM_MODEL_NAME}_epoch_{epoch + 1:03d}.pth"
            torch.save(model.state_dict(), checkpoint)
            print(f"Saved checkpoint: {checkpoint}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FWL-ToPM")
    parser.add_argument("--config", required=True, help="Training YAML config")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
