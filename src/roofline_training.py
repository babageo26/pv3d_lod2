from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import rasterize
from rasterio.windows import Window
from shapely.geometry import LineString, MultiLineString, Polygon, box, mapping

from src.roof_segmentation.prepare_dataset import (
    _normalized_polygon,
    _read_ndsm_window,
    _read_rgb_window,
    _window_for_geometry,
    _write_ndsm_crop,
)
from src.roof_segmentation.train import (
    RoofSegmentationDataset,
    _selected_experiments,
    _train_experiment,
)
from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, read_json, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _settings(config: PipelineConfig) -> dict[str, Any]:
    raw_settings = config.values.get("roofline_training", {})
    if not isinstance(raw_settings, dict):
        raw_settings = {}
    class_labels = raw_settings.get("class_labels", ["background", "roofline"])
    default_experiments = raw_settings.get("default_experiments", ["unet_efficientnet_b3", "segformer_b1"])
    unet_cfg = raw_settings.get("unet", {})
    segformer_cfg = raw_settings.get("segformer", {})
    if not isinstance(class_labels, list) or not class_labels:
        raise ValueError("roofline_training.class_labels must be a non-empty list.")
    if not isinstance(default_experiments, list) or not default_experiments:
        raise ValueError("roofline_training.default_experiments must be a non-empty list.")
    if not isinstance(unet_cfg, dict) or not isinstance(segformer_cfg, dict):
        raise ValueError("roofline_training.unet and roofline_training.segformer must be mappings.")
    return {
        "crop_buffer_m": float(raw_settings.get("crop_buffer_m", 3.0)),
        "max_buildings": int(raw_settings.get("max_buildings", 0)),
        "process_all_validated_outlines": bool(raw_settings.get("process_all_validated_outlines", True)),
        "min_building_area_m2": float(raw_settings.get("min_building_area_m2", 20.0)),
        "train_ratio": float(raw_settings.get("train_ratio", 0.7)),
        "val_ratio": float(raw_settings.get("val_ratio", 0.15)),
        "test_ratio": float(raw_settings.get("test_ratio", 0.15)),
        "use_roofline_candidates": bool(raw_settings.get("use_roofline_candidates", True)),
        "preview_max_size_px": int(raw_settings.get("preview_max_size_px", 4096)),
        "max_preview_samples": int(raw_settings.get("max_preview_samples", 12)),
        "image_size_px": int(raw_settings.get("image_size_px", 256)),
        "num_workers": int(raw_settings.get("num_workers", 0)),
        "device": str(raw_settings.get("device", "auto")),
        "default_experiments": [str(item) for item in default_experiments],
        "unet_experiment_name": str(raw_settings.get("unet_experiment_name", "unet_efficientnet_b3")),
        "segformer_experiment_name": str(raw_settings.get("segformer_experiment_name", "segformer_b1")),
        "input_channels": int(raw_settings.get("input_channels", 4)),
        "num_classes": int(raw_settings.get("num_classes", 2)),
        "class_labels": [str(item) for item in class_labels],
        "class_weights": dict(raw_settings.get("class_weights", {})),
        "line_buffer_px": int(raw_settings.get("line_buffer_px", 3)),
        "unet": dict(unet_cfg),
        "segformer": dict(segformer_cfg),
    }


def _normalised_line(geometry: Any) -> LineString | MultiLineString:
    if geometry is None or getattr(geometry, "is_empty", True):
        raise ValueError("Roofline geometry is empty.")
    if isinstance(geometry, (LineString, MultiLineString)):
        return geometry
    raise TypeError(f"Unsupported roofline geometry type: {getattr(geometry, 'geom_type', type(geometry).__name__)}")


def _clip_lines_to_polygon(frame: gpd.GeoDataFrame, object_id: str, crop_polygon: Polygon) -> list[Any]:
    if "object_id" not in frame.columns:
        return []
    candidates = frame[frame["object_id"].astype(str) == object_id].copy()
    clipped: list[Any] = []
    for geometry in candidates.geometry:
        if geometry is None or geometry.is_empty:
            continue
        valid = geometry if geometry.is_valid else geometry.buffer(0)
        if valid.is_empty:
            continue
        inter = valid.intersection(crop_polygon)
        if inter.is_empty:
            continue
        if inter.geom_type in {"LineString", "MultiLineString"}:
            clipped.append(inter)
            continue
        if inter.geom_type == "GeometryCollection":
            for part in inter.geoms:
                if part.geom_type in {"LineString", "MultiLineString"} and not part.is_empty:
                    clipped.append(part)
    return clipped


def _line_mask(lines: list[Any], shape: tuple[int, int], transform: rasterio.Affine, line_buffer_px: int) -> np.ndarray:
    if not lines:
        return np.zeros(shape, dtype=np.uint8)
    pixel_size = float((abs(transform.a) + abs(transform.e)) / 2.0)
    if not math.isfinite(pixel_size) or pixel_size <= 0.0:
        pixel_size = 1.0
    buffer_m = max(pixel_size * float(line_buffer_px), pixel_size)
    buffered: list[Any] = []
    for geometry in lines:
        line = _normalised_line(geometry)
        if line.geom_type == "LineString":
            buffered.append(line.buffer(buffer_m, cap_style=2, join_style=2))
            continue
        for part in line.geoms:
            buffered.append(part.buffer(buffer_m, cap_style=2, join_style=2))
    if not buffered:
        return np.zeros(shape, dtype=np.uint8)
    mask = rasterize(
        [(mapping(geometry), 1) for geometry in buffered],
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    )
    return mask.astype(np.uint8)


def _split_samples(samples: list[dict[str, Any]], train_ratio: float, val_ratio: float, test_ratio: float) -> list[dict[str, Any]]:
    total = len(samples)
    if total == 0:
        return []
    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    if float(ratios.sum()) <= 0.0:
        ratios = np.array([0.7, 0.15, 0.15], dtype=np.float64)
    ratios = ratios / ratios.sum()
    train_count = int(round(total * float(ratios[0])))
    val_count = int(round(total * float(ratios[1])))
    if train_count <= 0:
        train_count = 1
    if train_count + val_count >= total and total >= 3:
        val_count = max(1, total - train_count - 1)
    test_count = total - train_count - val_count
    if test_count < 0:
        test_count = 0
    remainder = total - (train_count + val_count + test_count)
    train_count += remainder
    boundaries = [train_count, train_count + val_count]
    for index, sample in enumerate(samples):
        if index < boundaries[0]:
            sample["split"] = "train"
        elif index < boundaries[1]:
            sample["split"] = "val"
        else:
            sample["split"] = "test"
    return samples


def _overlay_preview(image: np.ndarray, mask: np.ndarray, object_id: str, split: str) -> Image.Image:
    canvas = Image.fromarray(image.astype(np.uint8), mode="RGB").convert("RGBA")
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    overlay[mask == 1] = np.array([255, 60, 60, 130], dtype=np.uint8)
    composite = Image.alpha_composite(canvas, Image.fromarray(overlay, mode="RGBA"))
    draw = ImageDraw.Draw(composite)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.rectangle((0, 0, composite.width, 28), fill=(0, 0, 0, 160))
    draw.text((8, 6), f"{object_id} | {split}", fill=(255, 255, 255, 255), font=font)
    return composite.convert("RGB")


def _prepare_reference(config: PipelineConfig) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    paths = get_required_mapping(config.values, "paths")
    validated_path = resolve_project_path(config, str(paths["validated_building_outline"]))
    candidates_path = resolve_project_path(config, str(paths["roofline_candidates_all"]))
    if not validated_path.exists():
        raise FileNotFoundError(f"Validated building outlines not found: {validated_path}")
    if not candidates_path.exists():
        raise FileNotFoundError(f"Roofline candidates not found: {candidates_path}")
    validated = gpd.read_file(validated_path)
    candidates = gpd.read_file(candidates_path)
    if validated.empty:
        raise ValueError(f"Validated building outline file is empty: {validated_path}")
    if candidates.empty:
        raise ValueError(f"Roofline candidate file is empty: {candidates_path}")
    return validated, candidates


def _source_path(config: PipelineConfig, relative_path: str) -> Path:
    return resolve_project_path(config, relative_path)


def _first_existing_path(paths: list[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("None of the expected source files exist: " + ", ".join(str(path) for path in paths))


def _roofline_training_config(
    settings: dict[str, Any],
    dataset_manifest: dict[str, Any],
    config: PipelineConfig,
    dataset_root: Path,
) -> dict[str, Any]:
    splits = dataset_manifest.get("split_counts", {})
    samples = dataset_manifest.get("samples", [])
    if not isinstance(samples, list):
        raise ValueError("Roofline dataset manifest samples must be a list.")
    train_files: list[str] = []
    val_files: list[str] = []
    test_files: list[str] = []
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Each roofline dataset sample must be a JSON object.")
        split = str(sample.get("split", "train")).lower()
        image_path = Path(str(sample["image_path"]))
        ndsm_path = Path(str(sample["ndsm_path"]))
        mask_path = Path(str(sample["mask_path"]))
        if split == "train":
            train_files.append(str(image_path))
        elif split == "val":
            val_files.append(str(image_path))
        elif split == "test":
            test_files.append(str(image_path))
        if not ndsm_path.exists():
            raise FileNotFoundError(f"Missing nDSM crop for roofline planning: {ndsm_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing roofline mask crop for roofline planning: {mask_path}")
    return {
        "experiment_name": settings["unet_experiment_name"],
        "source_dataset_root": str(dataset_root),
        "input_channels": int(settings["input_channels"]),
        "num_classes": int(settings["num_classes"]),
        "class_labels": settings["class_labels"],
        "class_weights": settings["class_weights"],
        "dataset_split_counts": splits,
        "train_files": train_files,
        "val_files": val_files,
        "test_files": test_files,
        "model": {
            "architecture": "unet",
            "backbone": "efficientnet_b3",
            "encoder_weights": "imagenet",
            "input_mode": "rgb_ndsm",
        },
        "training": {
            "optimizer": "adamw",
            "learning_rate": 0.0001,
            "weight_decay": 0.0001,
            "batch_size": 4,
            "epochs": 150,
            "loss": "weighted_ce+dice",
            "augmentation": {},
        },
        "notes": [
            "Use RGB + nDSM as the primary input.",
            "Train the roofline detector on reviewed line masks only.",
            "Treat SegFormer as the comparison baseline.",
        ],
    }


def _alias_training_paths(paths: dict[str, Any]) -> dict[str, Any]:
    aliased = dict(paths)
    aliased["roof_segmentation_training"] = paths["roofline_training"]
    aliased["roof_segmentation_manifest"] = paths["roofline_training_manifest"]
    aliased["roof_segmentation_experiment_plan"] = paths["roofline_training_experiment_plan"]
    aliased["roof_segmentation_training_report"] = paths["roofline_training_report"]
    aliased["roof_segmentation_training_preview"] = paths["roofline_training_preview"]
    aliased["roof_segmentation_best_checkpoint"] = paths["roofline_training_best_checkpoint"]
    aliased["roof_segmentation_last_checkpoint"] = paths["roofline_training_last_checkpoint"]
    return aliased


def run_prepare_roofline_training_dataset_stage(
    config: PipelineConfig,
    object_ids: list[str] | None,
    overwrite: bool,
) -> dict[str, Any]:
    settings = _settings(config)
    paths = get_required_mapping(config.values, "paths")
    output_root = resolve_project_path(config, str(paths["roofline_training"]))
    manifest_path = resolve_project_path(config, str(paths["roofline_training_manifest"]))
    report_path = resolve_project_path(config, str(paths["roofline_training_report"]))
    preview_path = resolve_project_path(config, str(paths["roofline_training_preview"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    for candidate in (manifest_path, report_path, preview_path):
        if candidate.exists():
            refuse_overwrite(candidate, overwrite)
    ensure_directory(output_root)
    ensure_directory(manifest_path.parent)
    ensure_directory(report_path.parent)
    ensure_directory(preview_path.parent)
    ensure_directory(log_dir)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("prepare-roofline-training-dataset", log_dir)

    orthophoto_path = _first_existing_path(
        [
            resolve_project_path(config, str(paths["orthophoto_aoi"])),
            _source_path(config, "../data/raw/orthophoto/orthophoto_ft_ugm.tif"),
        ]
    )
    ndsm_path = _first_existing_path(
        [
            resolve_project_path(config, str(paths["ndsm"])),
            _source_path(config, "data/runs/yolo_train_v1/processed/ndsm.tif"),
        ]
    )

    validated, candidates = _prepare_reference(config)
    if "selected" not in candidates.columns:
        raise ValueError("Roofline candidate file must contain a selected column.")
    candidates = candidates[candidates["selected"].astype(bool)].copy()
    if candidates.empty:
        raise ValueError("No selected roofline candidates found for training.")
    if object_ids:
        object_id_set = {str(item) for item in object_ids}
        candidates = candidates[candidates["object_id"].astype(str).isin(object_id_set)].copy()
        validated = validated[validated["object_id"].astype(str).isin(object_id_set)].copy()
    if not settings["process_all_validated_outlines"] and "roof_type" in validated.columns:
        target_roof_types = {"gable", "hip", "shed", "complex"}
        validated = validated[validated["roof_type"].astype(str).str.lower().isin(target_roof_types)].copy()
    validated = validated.sort_values(by=["object_id"]).reset_index(drop=True)
    if settings["max_buildings"] > 0:
        validated = validated.head(int(settings["max_buildings"])).copy()

    candidate_grouped = {
        str(object_id): frame.copy()
        for object_id, frame in candidates.groupby(candidates["object_id"].astype(str), dropna=False)
    }

    samples: list[dict[str, Any]] = []
    skipped_no_lines = 0
    skipped_small = 0
    with rasterio.open(orthophoto_path) as orthophoto_dataset, rasterio.open(ndsm_path) as ndsm_dataset:
        for row in validated.itertuples(index=False):
            object_id = str(getattr(row, "object_id"))
            geometry = getattr(row, "geometry")
            polygon = _normalized_polygon(geometry)
            if float(polygon.area) < settings["min_building_area_m2"]:
                skipped_small += 1
                continue
            frame = candidate_grouped.get(object_id)
            if frame is None or frame.empty:
                skipped_no_lines += 1
                continue
            window = _window_for_geometry(orthophoto_dataset, polygon, settings["crop_buffer_m"])
            if window.width <= 0 or window.height <= 0:
                raise ValueError(f"Crop window is empty for object {object_id}.")
            transform = orthophoto_dataset.window_transform(window)
            rgb = _read_rgb_window(orthophoto_dataset, window)
            if not np.isfinite(rgb).any():
                raise ValueError(f"Orthophoto crop is blank for object {object_id}.")
            ndsm = _read_ndsm_window(ndsm_dataset, window)
            crop_shape = (int(rgb.shape[0]), int(rgb.shape[1]))
            crop_polygon = box(*rasterio.windows.bounds(window, orthophoto_dataset.transform))
            clipped_lines = _clip_lines_to_polygon(frame, object_id, crop_polygon.intersection(polygon.buffer(settings["crop_buffer_m"])))
            line_mask = _line_mask(clipped_lines, crop_shape, transform, settings["line_buffer_px"])
            line_pixel_count = int(np.count_nonzero(line_mask == 1))
            line_length_m = float(sum(float(geom.length) for geom in clipped_lines if geom is not None and not geom.is_empty))
            if line_pixel_count <= 0:
                skipped_no_lines += 1
                continue

            split_index = len(samples)
            samples.append(
                {
                    "object_id": object_id,
                    "split": "train",
                    "image_path": "",
                    "ndsm_path": "",
                    "mask_path": "",
                    "sample_metadata_path": "",
                    "crop_buffer_m": float(settings["crop_buffer_m"]),
                    "window_width_px": int(window.width),
                    "window_height_px": int(window.height),
                    "roofline_pixel_count": line_pixel_count,
                    "roofline_length_m": line_length_m,
                    "selected_roofline_count": int(len(frame)),
                    "roofline_source": "roofline_candidates_all",
                    "roof_type": str(getattr(row, "roof_type", "unknown")),
                    "_rgb": rgb,
                    "_ndsm": ndsm,
                    "_mask": line_mask,
                    "_window": window,
                    "_split_index": split_index,
                }
            )

    samples = _split_samples(samples, settings["train_ratio"], settings["val_ratio"], settings["test_ratio"])
    split_counts: Counter[str] = Counter()
    preview_items: list[dict[str, Any]] = []
    image_dir = output_root / "images"
    ndsm_dir = output_root / "ndsm"
    mask_dir = output_root / "masks"
    metadata_dir_root = output_root / "metadata"
    for directory in (image_dir, ndsm_dir, mask_dir, metadata_dir_root):
        ensure_directory(directory)
    for sample in samples:
        split = str(sample["split"])
        split_counts[split] += 1
        sample_image_dir = image_dir / split
        sample_ndsm_dir = ndsm_dir / split
        sample_mask_dir = mask_dir / split
        sample_metadata_dir = metadata_dir_root / split
        for directory in (sample_image_dir, sample_ndsm_dir, sample_mask_dir, sample_metadata_dir):
            ensure_directory(directory)
        object_id = str(sample["object_id"])
        image_path = sample_image_dir / f"{object_id}.png"
        ndsm_output_path = sample_ndsm_dir / f"{object_id}.tif"
        mask_path = sample_mask_dir / f"{object_id}.png"
        metadata_path = sample_metadata_dir / f"{object_id}.json"
        _write_ndsm_crop(ndsm_output_path, ndsm_dataset, sample["_window"], sample["_ndsm"])
        Image.fromarray(sample["_rgb"].astype(np.uint8), mode="RGB").save(image_path)
        Image.fromarray(sample["_mask"], mode="L").save(mask_path)
        sample_metadata = {
            "object_id": object_id,
            "split": split,
            "image_path": str(image_path),
            "ndsm_path": str(ndsm_output_path),
            "mask_path": str(mask_path),
            "crop_buffer_m": float(sample["crop_buffer_m"]),
            "window_width_px": int(sample["window_width_px"]),
            "window_height_px": int(sample["window_height_px"]),
            "roofline_pixel_count": int(sample["roofline_pixel_count"]),
            "roofline_length_m": float(sample["roofline_length_m"]),
            "selected_roofline_count": int(sample["selected_roofline_count"]),
            "roofline_source": str(sample["roofline_source"]),
            "roof_type": str(sample["roof_type"]),
        }
        write_json(metadata_path, sample_metadata)
        sample["image_path"] = str(image_path)
        sample["ndsm_path"] = str(ndsm_output_path)
        sample["mask_path"] = str(mask_path)
        sample["sample_metadata_path"] = str(metadata_path)
        preview_items.append(
            {
                "object_id": object_id,
                "split": split,
                "image": sample["_rgb"],
                "mask": sample["_mask"],
            }
        )

    preview_samples = preview_items[: max(1, int(settings["max_preview_samples"]))]
    if preview_samples:
        max_width = max(int(item["image"].shape[1]) for item in preview_samples)
        max_height = max(int(item["image"].shape[0]) for item in preview_samples)
        max_width = min(max_width, int(settings["preview_max_size_px"]))
        max_height = min(max_height, int(settings["preview_max_size_px"]))
        columns = min(3, len(preview_samples))
        rows = int(math.ceil(len(preview_samples) / columns))
        canvas = Image.new("RGB", (columns * max_width, rows * max_height), color=(18, 18, 18))
        for index, item in enumerate(preview_samples):
            preview = _overlay_preview(item["image"], item["mask"], item["object_id"], item["split"])
            preview.thumbnail((max_width, max_height))
            x = (index % columns) * max_width
            y = (index // columns) * max_height
            canvas.paste(preview, (x, y))
        canvas.save(preview_path)
    else:
        Image.new("RGB", (64, 64), color=(0, 0, 0)).save(preview_path)

    serialized_samples = [
        {key: value for key, value in sample.items() if not str(key).startswith("_")}
        for sample in samples
    ]
    manifest = {
        "status": "success",
        "roofline_training_manifest": str(manifest_path),
        "roofline_training_preview": str(preview_path),
        "dataset_root": str(output_root),
        "sample_count": len(serialized_samples),
        "split_counts": dict(sorted(split_counts.items())),
        "object_count": len(validated),
        "candidate_line_count": int(len(candidates)),
        "selected_roofline_count": int(sum(int(sample["selected_roofline_count"]) for sample in serialized_samples)),
        "settings": {
            "crop_buffer_m": float(settings["crop_buffer_m"]),
            "line_buffer_px": int(settings["line_buffer_px"]),
            "image_size_px": int(settings["image_size_px"]),
            "class_labels": settings["class_labels"],
            "input_channels": int(settings["input_channels"]),
            "num_classes": int(settings["num_classes"]),
        },
        "samples": serialized_samples,
    }
    report = {
        "status": "success",
        "roofline_training_report": str(report_path),
        "roofline_training_manifest": str(manifest_path),
        "roofline_training_preview": str(preview_path),
        "dataset_root": str(output_root),
        "sample_count": len(serialized_samples),
        "split_counts": dict(sorted(split_counts.items())),
        "object_count": int(len(validated)),
        "candidate_line_count": int(len(candidates)),
        "selected_roofline_count": int(sum(int(sample["selected_roofline_count"]) for sample in serialized_samples)),
        "skipped_small_building_count": int(skipped_small),
        "skipped_no_roofline_count": int(skipped_no_lines),
    }
    write_json(manifest_path, manifest)
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "prepare-roofline-training-dataset",
        [str(orthophoto_path), str(ndsm_path)],
        [str(manifest_path), str(report_path), str(preview_path)],
        {"sample_count": len(serialized_samples), "split_counts": dict(sorted(split_counts.items()))},
        [],
    )
    return report


def run_prepare_roofline_training_experiments_stage(
    config: PipelineConfig,
    experiment_names: list[str] | None,
    overwrite: bool,
) -> dict[str, Any]:
    settings = _settings(config)
    paths = get_required_mapping(config.values, "paths")
    dataset_root = resolve_project_path(config, str(paths["roofline_training"]))
    manifest_path = resolve_project_path(config, str(paths["roofline_training_manifest"]))
    report_path = resolve_project_path(config, str(paths["roofline_training_experiment_report"]))
    plan_path = resolve_project_path(config, str(paths["roofline_training_experiment_plan"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    for candidate in (report_path, plan_path):
        if candidate.exists():
            refuse_overwrite(candidate, overwrite)
    ensure_directory(report_path.parent)
    ensure_directory(plan_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("prepare-roofline-training-experiments", log_dir)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Roofline dataset manifest not found: {manifest_path}")
    dataset_manifest = read_json(manifest_path)
    if not isinstance(dataset_manifest, dict):
        raise ValueError(f"Roofline manifest must be a JSON object: {manifest_path}")
    samples = dataset_manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Roofline dataset is empty. Run prepare-roofline-training-dataset first.")

    experiment_list = experiment_names if experiment_names else settings["default_experiments"]
    plans: list[dict[str, Any]] = []
    for experiment_name in experiment_list:
        experiment_name_lower = experiment_name.strip().lower()
        if experiment_name_lower == settings["unet_experiment_name"].lower():
            base = dict(settings["unet"])
            baseline = settings["unet_experiment_name"]
        elif experiment_name_lower == settings["segformer_experiment_name"].lower():
            base = dict(settings["segformer"])
            baseline = settings["segformer_experiment_name"]
        else:
            raise ValueError(f"Unknown roofline training experiment: {experiment_name}")
        plan = {
            "experiment_name": baseline,
            "source_dataset_root": str(dataset_root),
            "input_channels": int(settings["input_channels"]),
            "num_classes": int(settings["num_classes"]),
            "class_labels": settings["class_labels"],
            "class_weights": settings["class_weights"],
            "dataset_split_counts": dataset_manifest.get("split_counts", {}),
            "train_files": [str(sample["image_path"]) for sample in samples if str(sample.get("split", "")).lower() == "train"],
            "val_files": [str(sample["image_path"]) for sample in samples if str(sample.get("split", "")).lower() == "val"],
            "test_files": [str(sample["image_path"]) for sample in samples if str(sample.get("split", "")).lower() == "test"],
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
                "Train on reviewed roofline masks only.",
                "Use SegFormer only as the comparison baseline.",
            ],
        }
        plans.append(plan)
        logger.info("Roofline training experiment prepared", extra={"experiment_name": plan["experiment_name"]})

    report = {
        "status": "success",
        "roofline_training_experiment_report": str(report_path),
        "roofline_training_experiment_plan": str(plan_path),
        "dataset_manifest": str(manifest_path),
        "dataset_root": str(dataset_root),
        "experiment_count": len(plans),
        "baseline_count": len(plans),
        "experiments": plans,
    }
    write_json(plan_path, {"experiments": plans, "dataset_manifest": str(manifest_path), "dataset_root": str(dataset_root)})
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "prepare-roofline-training-experiments",
        [str(manifest_path)],
        [str(plan_path), str(report_path)],
        {"experiment_count": len(plans)},
        [],
    )
    return report


def run_train_roofline_model_stage(
    config: PipelineConfig,
    run_id: str,
    experiment_names: list[str] | None,
    overwrite: bool,
    epochs_override: int | None,
    image_size_override: int | None,
) -> dict[str, Any]:
    settings = _settings(config)
    paths = get_required_mapping(config.values, "paths")
    dataset_root = resolve_project_path(config, str(paths["roofline_training"]))
    manifest_path = resolve_project_path(config, str(paths["roofline_training_manifest"]))
    plan_path = resolve_project_path(config, str(paths["roofline_training_experiment_plan"]))
    report_path = resolve_project_path(config, str(paths["roofline_training_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    if report_path.exists():
        refuse_overwrite(report_path, overwrite)
    ensure_directory(report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("train-roofline-model", log_dir)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Roofline dataset manifest not found: {manifest_path}")
    if not plan_path.exists():
        raise FileNotFoundError(f"Roofline experiment plan not found: {plan_path}")
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict):
        raise ValueError(f"Roofline dataset manifest must be a JSON object: {manifest_path}")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Roofline dataset is empty. Run prepare-roofline-training-dataset first.")
    plan = read_json(plan_path)
    if not isinstance(plan, dict):
        raise ValueError(f"Roofline experiment plan must be a JSON object: {plan_path}")

    selected = _selected_experiments(plan, experiment_names)
    alias_paths = _alias_training_paths(paths)
    aliased_config = PipelineConfig(project_root=config.project_root, values={**config.values, "roof_segmentation": config.values.get("roofline_training", {}), "paths": alias_paths})
    trained: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for experiment in selected:
        experiment_name = str(experiment.get("experiment_name", "")).strip()
        try:
            result = _train_experiment(
                aliased_config,
                run_id,
                experiment,
                samples,
                settings,
                alias_paths,
                logger,
                overwrite,
                epochs_override,
                image_size_override,
            )
        except Exception as exc:
            skipped.append({"experiment_name": experiment_name, "error": str(exc)})
            continue
        trained.append(result)

    report = {
        "status": "success" if not skipped else "partial",
        "roofline_training_report": str(report_path),
        "experiment_plan": str(plan_path),
        "dataset_manifest": str(manifest_path),
        "dataset_root": str(dataset_root),
        "trained_experiments": trained,
        "skipped_experiments": skipped,
        "trained_count": len(trained),
        "skipped_count": len(skipped),
    }
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "train-roofline-model",
        [str(manifest_path), str(plan_path)],
        [str(report_path)],
        {"trained_count": len(trained), "skipped_count": len(skipped)},
        [item.get("experiment_name", "") for item in skipped],
    )
    return report
