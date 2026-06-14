from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, read_json, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _settings(config: PipelineConfig) -> dict[str, Any]:
    raw_settings = config.values.get("roof_segmentation", {})
    if not isinstance(raw_settings, dict):
        raw_settings = {}
    class_labels = raw_settings.get("class_labels", ["background", "roof_area"])
    if not isinstance(class_labels, list) or not class_labels:
        raise ValueError("roof_segmentation.class_labels must be a non-empty list.")
    default_experiments = raw_settings.get("default_experiments", ["unet_efficientnet_b3", "segformer_b1"])
    if not isinstance(default_experiments, list) or not default_experiments:
        raise ValueError("roof_segmentation.default_experiments must be a non-empty list.")
    unet_cfg = raw_settings.get("unet", {})
    segformer_cfg = raw_settings.get("segformer", {})
    if not isinstance(unet_cfg, dict) or not isinstance(segformer_cfg, dict):
        raise ValueError("roof_segmentation.unet and roof_segmentation.segformer must be mappings.")
    return {
        "default_experiments": [str(item) for item in default_experiments],
        "unet_experiment_name": str(raw_settings.get("unet_experiment_name", "unet_efficientnet_b3")),
        "segformer_experiment_name": str(raw_settings.get("segformer_experiment_name", "segformer_b1")),
        "input_channels": int(raw_settings.get("input_channels", 4)),
        "num_classes": int(raw_settings.get("num_classes", 2)),
        "class_labels": [str(item) for item in class_labels],
        "class_weights": dict(raw_settings.get("class_weights", {})),
        "unet": dict(unet_cfg),
        "segformer": dict(segformer_cfg),
    }


def _experiment_config(
    experiment_name: str,
    settings: dict[str, Any],
    dataset_manifest: dict[str, Any],
    config: PipelineConfig,
    dataset_root: Path,
) -> dict[str, Any]:
    experiment_name_lower = experiment_name.strip().lower()
    base: dict[str, Any]
    if experiment_name_lower == settings["unet_experiment_name"].lower():
        base = dict(settings["unet"])
        baseline = "unet_efficientnet_b3"
    elif experiment_name_lower == settings["segformer_experiment_name"].lower():
        base = dict(settings["segformer"])
        baseline = "segformer_b1"
    else:
        raise ValueError(f"Unknown roof segmentation experiment: {experiment_name}")
    splits = dataset_manifest.get("split_counts", {})
    samples = dataset_manifest.get("samples", [])
    if not isinstance(samples, list):
        raise ValueError("Dataset manifest samples must be a list.")
    split_files: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Each dataset sample must be a JSON object.")
        split = str(sample.get("split", "train")).lower()
        if split not in split_files:
            continue
        image_path = Path(str(sample["image_path"]))
        mask_path = Path(str(sample["mask_path"]))
        ndsm_path = Path(str(sample["ndsm_path"]))
        split_files[split].append(str(image_path))
        if not ndsm_path.exists():
            raise FileNotFoundError(f"Missing nDSM crop for experiment planning: {ndsm_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing roof mask crop for experiment planning: {mask_path}")
    plan = {
        "experiment_name": baseline,
        "source_dataset_root": str(dataset_root),
        "input_channels": int(settings["input_channels"]),
        "num_classes": int(settings["num_classes"]),
        "class_labels": settings["class_labels"],
        "class_weights": settings["class_weights"],
        "dataset_split_counts": splits,
        "train_files": split_files["train"],
        "val_files": split_files["val"],
        "test_files": split_files["test"],
        "model": {
            "architecture": base.get("architecture", baseline),
            "backbone": base.get("backbone", ""),
            "encoder_weights": base.get("encoder_weights", "imagenet"),
            "input_mode": base.get("input_mode", "rgb_ndsm"),
        },
        "training": {
            "optimizer": base.get("optimizer", "adamw"),
            "learning_rate": base.get("learning_rate", 0.0001),
            "weight_decay": base.get("weight_decay", 0.0001),
            "batch_size": base.get("batch_size", 4),
            "epochs": base.get("epochs", 150),
            "loss": base.get("loss", "weighted_ce+dice"),
            "augmentation": base.get("augmentation", {}),
        },
        "notes": [
            "Use RGB + nDSM as the primary input.",
            "Train the main model only on background and roof_area.",
            "Treat roofline or ridge extraction as a separate later task.",
            "Use SegFormer only as the comparison baseline.",
        ],
    }
    return plan


def run_prepare_roof_segmentation_experiments_stage(
    config: PipelineConfig,
    experiment_names: list[str] | None,
    overwrite: bool,
) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    settings = _settings(config)
    dataset_root = resolve_project_path(config, str(paths["roof_segmentation"]))
    manifest_path = resolve_project_path(config, str(paths["roof_segmentation_manifest"]))
    report_path = resolve_project_path(config, str(paths["roof_segmentation_experiment_report"]))
    plan_path = resolve_project_path(config, str(paths["roof_segmentation_experiment_plan"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    for candidate in (report_path, plan_path):
        if candidate.exists():
            refuse_overwrite(candidate, overwrite)
    ensure_directory(report_path.parent)
    ensure_directory(plan_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("prepare-roof-segmentation-experiments", log_dir)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Roof segmentation dataset manifest not found: {manifest_path}")
    dataset_manifest = read_json(manifest_path)
    if not isinstance(dataset_manifest, dict):
        raise ValueError(f"Dataset manifest must be a JSON object: {manifest_path}")
    samples = dataset_manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Roof segmentation dataset is empty. Run prepare-roof-segmentation-dataset first.")

    experiment_list = experiment_names if experiment_names else settings["default_experiments"]
    plans: list[dict[str, Any]] = []
    for experiment_name in experiment_list:
        plan = _experiment_config(experiment_name, settings, dataset_manifest, config, dataset_root)
        plans.append(plan)
        logger.info("Roof segmentation experiment prepared", extra={"experiment_name": plan["experiment_name"]})

    baseline_count = len(plans)
    report = {
        "status": "success",
        "roof_segmentation_experiment_report": str(report_path),
        "roof_segmentation_experiment_plan": str(plan_path),
        "dataset_manifest": str(manifest_path),
        "dataset_root": str(dataset_root),
        "experiment_count": len(plans),
        "baseline_count": baseline_count,
        "experiments": plans,
    }
    write_json(plan_path, {"experiments": plans, "dataset_manifest": str(manifest_path), "dataset_root": str(dataset_root)})
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "prepare-roof-segmentation-experiments",
        [str(manifest_path)],
        [str(plan_path), str(report_path)],
        {"experiment_count": len(plans)},
        [],
    )
    return report
