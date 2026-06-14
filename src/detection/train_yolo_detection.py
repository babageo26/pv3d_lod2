from __future__ import annotations

from pathlib import Path
from typing import Any

from src.detection.utils import require_ultralytics
from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _disable_polars_results_readback() -> None:
    try:
        from ultralytics.engine.trainer import BaseTrainer  # type: ignore
    except Exception:
        return

    def _empty_results_csv(self: Any) -> dict[str, Any]:
        return {}

    def _skip_plot_metrics(self: Any) -> None:
        return None

    BaseTrainer.read_results_csv = _empty_results_csv  # type: ignore[attr-defined]
    BaseTrainer.plot_metrics = _skip_plot_metrics  # type: ignore[attr-defined]


def run_train_yolo_detection_stage(config: PipelineConfig, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    yolo_cfg = get_required_mapping(config.values, "yolo")
    data_yaml = resolve_project_path(config, str(yolo_cfg["data_yaml"]))
    if not data_yaml.exists():
        raise FileNotFoundError(f"YOLO dataset YAML not found: {data_yaml}")

    project_root = resolve_project_path(config, str(yolo_cfg["project"]))
    project_name = str(yolo_cfg["name"])
    output_dir = project_root / project_name
    report_path = resolve_project_path(config, str(paths["yolo_train_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))

    if report_path.exists():
        refuse_overwrite(report_path, overwrite)
    ensure_directory(output_dir)
    ensure_directory(report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("train-yolo-detection", log_dir)

    YOLO = require_ultralytics()
    _disable_polars_results_readback()
    model = YOLO(str(yolo_cfg["model"]))
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "imgsz": int(yolo_cfg["imgsz"]),
        "epochs": int(yolo_cfg["epochs"]),
        "batch": int(yolo_cfg["batch"]),
        "patience": int(yolo_cfg["patience"]),
        "workers": int(yolo_cfg["workers"]),
        "project": str(project_root),
        "name": project_name,
        "exist_ok": True,
        "device": str(yolo_cfg["device"]),
        "optimizer": str(yolo_cfg.get("optimizer", "auto")),
        "lr0": float(yolo_cfg.get("lr0", 0.01)),
        "lrf": float(yolo_cfg.get("lrf", 0.01)),
        "cos_lr": bool(yolo_cfg.get("cos_lr", False)),
        "warmup_epochs": float(yolo_cfg.get("warmup_epochs", 3.0)),
        "warmup_momentum": float(yolo_cfg.get("warmup_momentum", 0.8)),
        "warmup_bias_lr": float(yolo_cfg.get("warmup_bias_lr", 0.1)),
        "momentum": float(yolo_cfg.get("momentum", 0.937)),
        "weight_decay": float(yolo_cfg.get("weight_decay", 0.0005)),
        "nbs": int(yolo_cfg.get("nbs", 64)),
        "dropout": float(yolo_cfg.get("dropout", 0.0)),
        "mosaic": float(yolo_cfg.get("mosaic", 1.0)),
        "close_mosaic": int(yolo_cfg.get("close_mosaic", 10)),
        "mixup": float(yolo_cfg.get("mixup", 0.0)),
        "copy_paste": float(yolo_cfg.get("copy_paste", 0.0)),
        "hsv_h": float(yolo_cfg.get("hsv_h", 0.015)),
        "hsv_s": float(yolo_cfg.get("hsv_s", 0.7)),
        "hsv_v": float(yolo_cfg.get("hsv_v", 0.4)),
        "degrees": float(yolo_cfg.get("degrees", 0.0)),
        "translate": float(yolo_cfg.get("translate", 0.1)),
        "scale": float(yolo_cfg.get("scale", 0.5)),
        "shear": float(yolo_cfg.get("shear", 0.0)),
        "perspective": float(yolo_cfg.get("perspective", 0.0)),
        "flipud": float(yolo_cfg.get("flipud", 0.0)),
        "fliplr": float(yolo_cfg.get("fliplr", 0.5)),
        "erasing": float(yolo_cfg.get("erasing", 0.4)),
        "auto_augment": str(yolo_cfg.get("auto_augment", "randaugment")),
        "cache": bool(yolo_cfg.get("cache", False)),
        "save_period": int(yolo_cfg.get("save_period", -1)),
        "seed": int(yolo_cfg.get("seed", 0)),
        "deterministic": bool(yolo_cfg.get("deterministic", True)),
        "amp": bool(yolo_cfg.get("amp", True)),
        "rect": bool(yolo_cfg.get("rect", False)),
        "multi_scale": float(yolo_cfg.get("multi_scale", 0.0)),
        "single_cls": bool(yolo_cfg.get("single_cls", False)),
        "plots": bool(yolo_cfg.get("plots", True)),
    }
    freeze_value = yolo_cfg.get("freeze")
    if freeze_value is not None:
        train_kwargs["freeze"] = int(freeze_value)
    logger.info("Training YOLO", extra={"training_config": {key: str(value) for key, value in train_kwargs.items() if key not in {"data", "project", "name"}}})
    model.train(**train_kwargs)

    best_weights = output_dir / "weights" / "best.pt"
    last_weights = output_dir / "weights" / "last.pt"
    results_csv = output_dir / "results.csv"
    training_config = {key: value for key, value in train_kwargs.items() if key not in {"data", "project", "name", "exist_ok"}}
    training_config["model"] = str(yolo_cfg["model"])
    report = {
        "status": "success",
        "data_yaml": str(data_yaml),
        "project_dir": str(output_dir),
        "best_weights": str(best_weights),
        "last_weights": str(last_weights),
        "results_csv": str(results_csv),
        "report": str(report_path),
        "training_config": training_config,
    }
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "train-yolo-detection",
        [str(data_yaml)],
        [str(report_path), str(best_weights), str(last_weights), str(results_csv)],
        training_config,
        [],
    )
    logger.info("YOLO training completed", extra={"project_dir": str(output_dir)})
    return report
