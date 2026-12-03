from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from .model import FWL_TOPM_MODEL_NAME


FIXED_SETTINGS: dict[str, Any] = {
    "speed_check": False,
    "speed_check_use_fast_label_path": True,
    "bilinear": False,
    "group_token_order": "morton",
    "pruning_patch_embed_mode": "sparse",
    "pruning_patch_embed_op": "conv3d",
    "low_unknown_logit": 20.0,
    "low_other_logit": -20.0,
    "low_pruning_ignore_loss": True,
    "low_pruning_ignore_label": -1,
}


def load_config(path: str | Path) -> SimpleNamespace:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must contain a YAML mapping: {config_path}")

    model_name = str(raw.get("model_name", ""))
    if model_name.casefold() != FWL_TOPM_MODEL_NAME.casefold():
        raise ValueError(f"model_name must be {FWL_TOPM_MODEL_NAME!r}, got {model_name!r}")

    if int(raw.get("num_classes", 0)) != 4 or int(raw.get("n_channels", 0)) != 1:
        raise ValueError("FWL-ToPM expects num_classes: 4 and n_channels: 1")
    target_size = raw.get("target_size")
    patch_size = raw.get("patch_size")
    if not isinstance(target_size, (list, tuple)) or len(target_size) != 3:
        raise ValueError("target_size must contain three positive integers in (X, Y, Z) order")
    if not isinstance(patch_size, (list, tuple)) or len(patch_size) != 3:
        raise ValueError("patch_size must contain three positive integers in (D, H, W) order")
    target_dhw = tuple(int(value) for value in reversed(target_size))
    patch_dhw = tuple(int(value) for value in patch_size)
    if any(value <= 0 for value in (*target_dhw, *patch_dhw)):
        raise ValueError("target_size and patch_size entries must be positive")
    if any(size % patch for size, patch in zip(target_dhw, patch_dhw, strict=True)):
        raise ValueError(
            f"Model input shape {target_dhw} must be divisible by patch_size {patch_dhw}"
        )

    for name in ("batch_size", "num_workers", "divide"):
        if int(raw.get(name, 0)) < (0 if name == "num_workers" else 1):
            raise ValueError(f"{name} has an invalid value: {raw.get(name)!r}")
    if "epochs" in raw and int(raw["epochs"]) < 1:
        raise ValueError("epochs must be positive")
    if "prediction_threshold" in raw and not 0.0 <= float(raw["prediction_threshold"]) <= 1.0:
        raise ValueError("prediction_threshold must be between 0 and 1")

    for name, value in FIXED_SETTINGS.items():
        if name in raw:
            raise ValueError(f"{name} is fixed by FWL-ToPM and must not be set in the config")
        raw[name] = value

    project_root = config_path.parent.parent
    raw["_project_root"] = project_root
    raw["_config_path"] = config_path
    return SimpleNamespace(**raw)


def resolve_path(value: str | Path, config: SimpleNamespace) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(config._project_root) / path
    return path.resolve()


def require_directory_lists(config: SimpleNamespace, *names: str) -> None:
    missing = [name for name in names if not getattr(config, name, None)]
    if missing:
        raise ValueError(
            "Fill these dataset path lists in the config before running: " + ", ".join(missing)
        )
