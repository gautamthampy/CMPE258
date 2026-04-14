#!/usr/bin/env python3
"""Train and validate an object detector from a YAML experiment config."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover - import guard for clean failure
    raise SystemExit(
        "Ultralytics is not installed. Run `pip install -r hw2_object_detection/requirements-colab.txt` first."
    ) from exc

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REQUIRED_KEYS = {
    "experiment_name",
    "data",
    "model",
    "seed",
    "epochs",
    "imgsz",
    "batch",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to an experiment YAML file.")
    parser.add_argument("--data", help="Override the dataset YAML or built-in dataset alias.")
    parser.add_argument("--device", help="Override the device, for example `0` or `cpu`.")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training and only run validation plus summary generation.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Path to an existing checkpoint to validate, typically best.pt from an earlier or partial run.",
    )
    return parser.parse_args()


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    missing = sorted(REQUIRED_KEYS.difference(config))
    if missing:
        raise ValueError(f"Config {path} is missing required keys: {', '.join(missing)}")
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: Any) -> str | int:
    if requested not in (None, "", "auto"):
        return requested
    return 0 if torch.cuda.is_available() else "cpu"


def build_train_kwargs(config: Dict[str, Any], project_dir: Path, device: str | int) -> Dict[str, Any]:
    kwargs = {
        "data": config["data"],
        "epochs": int(config["epochs"]),
        "imgsz": int(config["imgsz"]),
        "batch": config["batch"],
        "device": device,
        "project": str(project_dir),
        "name": "train",
        "exist_ok": True,
        "seed": int(config["seed"]),
        "pretrained": config.get("pretrained", True),
        "optimizer": config.get("optimizer"),
        "lr0": config.get("lr0"),
        "lrf": config.get("lrf"),
        "weight_decay": config.get("weight_decay"),
        "patience": config.get("patience", 20),
        "workers": config.get("workers", 2),
        "cache": config.get("cache", False),
        "amp": config.get("amp", True),
        "cos_lr": config.get("cos_lr", False),
        "close_mosaic": config.get("close_mosaic", 10),
        "freeze": config.get("freeze"),
        "plots": True,
    }
    kwargs.update(config.get("augmentation", {}))
    return {key: value for key, value in kwargs.items() if value is not None}


def build_val_kwargs(config: Dict[str, Any], project_dir: Path, device: str | int) -> Dict[str, Any]:
    kwargs = {
        "data": config["data"],
        "imgsz": int(config["imgsz"]),
        "batch": config.get("val_batch", config["batch"]),
        "device": device,
        "project": str(project_dir),
        "name": "val",
        "exist_ok": True,
        "workers": config.get("workers", 2),
        "split": config.get("val_split", "val"),
        "plots": True,
    }
    return {key: value for key, value in kwargs.items() if value is not None}


def to_float(value: Any) -> float | None:
    return None if value is None else float(value)


def collect_metrics(metrics: Any) -> Dict[str, Any]:
    box = getattr(metrics, "box", None)
    speed = getattr(metrics, "speed", {})
    return {
        "precision": to_float(getattr(box, "mp", None)),
        "recall": to_float(getattr(box, "mr", None)),
        "map50": to_float(getattr(box, "map50", None)),
        "map75": to_float(getattr(box, "map75", None)),
        "map50_95": to_float(getattr(box, "map", None)),
        "fitness": to_float(getattr(metrics, "fitness", None)),
        "speed_ms": {key: to_float(value) for key, value in speed.items()} if isinstance(speed, dict) else {},
    }


def find_best_weights(project_dir: Path) -> Path:
    best_weights = project_dir / "train" / "weights" / "best.pt"
    last_weights = project_dir / "train" / "weights" / "last.pt"
    if best_weights.exists():
        return best_weights
    if last_weights.exists():
        return last_weights
    raise FileNotFoundError(f"No checkpoint was produced under {project_dir / 'train' / 'weights'}")


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT_DIR))
    except ValueError:
        return str(path.resolve())


def write_summary(
    config: Dict[str, Any],
    config_path: Path,
    project_dir: Path,
    best_weights: Path,
    metrics: Dict[str, Any],
    elapsed_seconds: float,
) -> Path:
    summary = {
        "experiment_name": config["experiment_name"],
        "config_path": display_path(config_path),
        "data": config["data"],
        "model": config["model"],
        "best_weights": display_path(best_weights),
        "run_dir": display_path(project_dir),
        "notes": config.get("notes", ""),
        "epochs": int(config["epochs"]),
        "imgsz": int(config["imgsz"]),
        "batch": config["batch"],
        "seed": int(config["seed"]),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_clock_seconds": elapsed_seconds,
        "metrics": metrics,
    }
    summary_path = project_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary_path


def validate_checkpoint(
    config: Dict[str, Any],
    config_path: Path,
    project_dir: Path,
    device: str | int,
    weights_path: Path,
) -> Path:
    start_time = time.perf_counter()
    eval_model = YOLO(str(weights_path))
    val_kwargs = build_val_kwargs(config, project_dir, device)
    metrics = collect_metrics(eval_model.val(**val_kwargs))
    elapsed_seconds = time.perf_counter() - start_time

    summary_path = write_summary(
        config=config,
        config_path=config_path,
        project_dir=project_dir,
        best_weights=weights_path,
        metrics=metrics,
        elapsed_seconds=elapsed_seconds,
    )

    print(json.dumps(metrics, indent=2))
    print(f"Summary saved to {summary_path}")
    return summary_path


def run_experiment(
    config_path: Path,
    data_override: str | None,
    device_override: str | None,
    skip_train: bool,
    weights_override: Path | None,
) -> Path:
    config = load_config(config_path)
    if data_override:
        config["data"] = data_override
    if device_override:
        config["device"] = device_override

    set_seed(int(config["seed"]))
    device = resolve_device(config.get("device"))
    project_dir = ARTIFACTS_DIR / config["experiment_name"]
    project_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, project_dir / "config_used.yaml")

    if skip_train:
        weights_path = weights_override.resolve() if weights_override is not None else find_best_weights(project_dir)
        return validate_checkpoint(
            config=config,
            config_path=config_path,
            project_dir=project_dir,
            device=device,
            weights_path=weights_path,
        )

    model = YOLO(config["model"])
    train_kwargs = build_train_kwargs(config, project_dir, device)

    start_time = time.perf_counter()
    model.train(**train_kwargs)
    best_weights = find_best_weights(project_dir)

    eval_model = YOLO(str(best_weights))
    val_kwargs = build_val_kwargs(config, project_dir, device)
    metrics = collect_metrics(eval_model.val(**val_kwargs))
    elapsed_seconds = time.perf_counter() - start_time

    summary_path = write_summary(
        config=config,
        config_path=config_path,
        project_dir=project_dir,
        best_weights=best_weights,
        metrics=metrics,
        elapsed_seconds=elapsed_seconds,
    )

    print(json.dumps(metrics, indent=2))
    print(f"Summary saved to {summary_path}")
    return summary_path


def main() -> None:
    args = parse_args()
    run_experiment(
        config_path=args.config.resolve(),
        data_override=args.data,
        device_override=args.device,
        skip_train=args.skip_train,
        weights_override=args.weights,
    )


if __name__ == "__main__":
    main()