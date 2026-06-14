from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import geometry_mask, rasterize
from rasterio.windows import Window, from_bounds
from shapely.geometry import LineString, MultiLineString, Polygon, box, mapping
from shapely.validation import make_valid

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.geometry_utils import as_polygon
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _settings(config: PipelineConfig) -> dict[str, Any]:
    raw_settings = config.values.get("roof_segmentation", {})
    if not isinstance(raw_settings, dict):
        raw_settings = {}
    train_ratio = float(raw_settings.get("train_ratio", 0.7))
    val_ratio = float(raw_settings.get("val_ratio", 0.15))
    test_ratio = float(raw_settings.get("test_ratio", 0.15))
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-6):
        raise ValueError("roof_segmentation split ratios must sum to 1.0.")
    return {
        "crop_buffer_m": float(raw_settings.get("crop_buffer_m", 5.0)),
        "max_buildings": int(raw_settings.get("max_buildings", 0)),
        "process_all_validated_outlines": bool(raw_settings.get("process_all_validated_outlines", True)),
        "min_building_area_m2": float(raw_settings.get("min_building_area_m2", 20.0)),
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "use_roofline_candidates": bool(raw_settings.get("use_roofline_candidates", True)),
        "include_roof_structure_prior": bool(raw_settings.get("include_roof_structure_prior", True)),
        "preview_max_size_px": int(raw_settings.get("preview_max_size_px", 4096)),
        "max_preview_samples": int(raw_settings.get("max_preview_samples", 12)),
    }


def _source_path(config: PipelineConfig, paths: dict[str, Any]) -> Path:
    validated_path = resolve_project_path(config, str(paths["validated_building_outline"]))
    if validated_path.exists():
        return validated_path
    return resolve_project_path(config, str(paths["final_building_outline"]))


def _roofline_source_path(config: PipelineConfig, paths: dict[str, Any]) -> Path | None:
    candidates = [
        resolve_project_path(config, str(paths["roofline_candidates"])),
        resolve_project_path(config, str(paths["roofline_candidates_all"])),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _roofline_review_path(config: PipelineConfig, paths: dict[str, Any]) -> Path | None:
    review_path = resolve_project_path(config, str(paths["roofline_review"]))
    if review_path.exists():
        return review_path
    return None


def _with_roof_prior_attributes(config: PipelineConfig, outlines: gpd.GeoDataFrame, paths: dict[str, Any]) -> gpd.GeoDataFrame:
    roof_prior_path = resolve_project_path(config, str(paths["roof_structure_prior"]))
    if not roof_prior_path.exists() or "object_id" not in outlines.columns:
        return outlines
    roof_prior = gpd.read_file(roof_prior_path)
    if "object_id" not in roof_prior.columns:
        return outlines
    columns = [
        column
        for column in ["object_id", "roof_type", "roof_type_confidence", "roof_complexity", "ridge_direction", "roof_sections_count"]
        if column in roof_prior.columns
    ]
    if len(columns) <= 1:
        return outlines
    merged = outlines.merge(roof_prior[columns], on="object_id", how="left", suffixes=("", "_prior"))
    if "roof_type_prior" in merged.columns:
        existing = merged["roof_type"].astype(str).str.lower() if "roof_type" in merged.columns else None
        if existing is None:
            merged["roof_type"] = merged["roof_type_prior"]
        else:
            replace_mask = (~merged["roof_type_prior"].isna()) & (existing.isin(["", "nan", "none", "unknown", "building"]))
            merged.loc[replace_mask, "roof_type"] = merged.loc[replace_mask, "roof_type_prior"]
        merged = merged.drop(columns=["roof_type_prior"])
    review_path = _roofline_review_path(config, paths)
    if review_path is not None:
        review_frame = gpd.read_file(review_path)
        if "object_id" in review_frame.columns and "roof_type" in review_frame.columns:
            review_columns = review_frame[["object_id", "roof_type"]].rename(columns={"roof_type": "roof_type_reviewed"})
            merged = merged.merge(review_columns, on="object_id", how="left")
            if "roof_type_reviewed" in merged.columns:
                replace_mask = ~merged["roof_type_reviewed"].isna()
                merged.loc[replace_mask, "roof_type"] = merged.loc[replace_mask, "roof_type_reviewed"]
                merged["roof_type_source"] = np.where(replace_mask, "roofline_review", merged.get("roof_type_source", "roof_structure_prior"))
                merged = merged.drop(columns=["roof_type_reviewed"])
    elif "roof_type_source" not in merged.columns:
        merged["roof_type_source"] = "roof_structure_prior"
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=outlines.crs)


def _normalized_polygon(geometry: Any) -> Polygon:
    polygon = as_polygon(make_valid(geometry))
    if polygon.is_empty or polygon.area <= 0.0:
        raise ValueError("Geometry is empty after validation.")
    return polygon


def _split_for_object(object_id: str, train_ratio: float, val_ratio: float) -> str:
    digest = hashlib.sha1(object_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / float(0xFFFFFFFF)
    if bucket < train_ratio:
        return "train"
    if bucket < (train_ratio + val_ratio):
        return "val"
    return "test"


def _window_for_geometry(dataset: rasterio.io.DatasetReader, polygon: Polygon, buffer_m: float) -> Window:
    min_x, min_y, max_x, max_y = polygon.buffer(buffer_m).bounds
    window = from_bounds(min_x, min_y, max_x, max_y, transform=dataset.transform)
    return window.round_offsets().round_lengths()


def _read_rgb_window(dataset: rasterio.io.DatasetReader, window: Window) -> np.ndarray:
    band_count = min(3, int(dataset.count))
    array = dataset.read(indexes=list(range(1, band_count + 1)), window=window, boundless=True, fill_value=0)
    if array.size == 0:
        raise ValueError("Orthophoto crop is empty.")
    if array.shape[0] == 1:
        array = np.repeat(array, 3, axis=0)
    elif array.shape[0] == 2:
        array = np.concatenate([array, array[1:2, :, :]], axis=0)
    image = np.transpose(array[:3, :, :], (1, 2, 0))
    return np.clip(image, 0, 255).astype(np.uint8)


def _read_ndsm_window(dataset: rasterio.io.DatasetReader, window: Window) -> np.ndarray:
    array = dataset.read(1, window=window, boundless=True, fill_value=dataset.nodata if dataset.nodata is not None else -9999.0)
    if array.size == 0:
        raise ValueError("nDSM crop is empty.")
    return np.asarray(array, dtype=np.float32)


def _clip_lines_to_polygon(frame: gpd.GeoDataFrame, object_id: str, crop_polygon: Polygon) -> list[Any]:
    if frame.empty or "object_id" not in frame.columns:
        return []
    subset = frame[frame["object_id"].astype(str) == object_id]
    if subset.empty:
        return []
    geometries: list[Any] = []
    for geometry in subset.geometry:
        valid = make_valid(geometry)
        clipped = valid.intersection(crop_polygon)
        if clipped.is_empty:
            continue
        if clipped.geom_type in {"LineString", "MultiLineString"}:
            geometries.append(clipped)
        elif hasattr(clipped, "geoms"):
            for item in clipped.geoms:
                if item.geom_type in {"LineString", "MultiLineString"} and not item.is_empty:
                    geometries.append(item)
    return geometries


def _roof_mask(polygon: Polygon, shape: tuple[int, int], transform: rasterio.Affine) -> np.ndarray:
    mask = geometry_mask([mapping(polygon)], out_shape=shape, transform=transform, invert=True, all_touched=True)
    return mask.astype(np.uint8)


def _write_ndsm_crop(path: Path, dataset: rasterio.io.DatasetReader, window: Window, array: np.ndarray) -> None:
    ensure_directory(path.parent)
    profile = dataset.profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        height=int(array.shape[0]),
        width=int(array.shape[1]),
        transform=dataset.window_transform(window),
        compress="lzw",
    )
    if dataset.crs is not None:
        profile["crs"] = dataset.crs
    nodata_value = float(dataset.nodata) if dataset.nodata is not None else -9999.0
    profile["nodata"] = nodata_value
    export = np.asarray(array, dtype=np.float32)
    invalid_mask = ~np.isfinite(export)
    export[invalid_mask] = nodata_value
    with rasterio.open(path, "w", **profile) as sink:
        sink.write(export, 1)


def _overlay_preview(image: np.ndarray, mask: np.ndarray, object_id: str, split: str) -> Image.Image:
    base = Image.fromarray(image, mode="RGB").convert("RGBA")
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    overlay[mask == 1] = np.array([255, 220, 0, 110], dtype=np.uint8)
    preview = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))
    draw = ImageDraw.Draw(preview, "RGBA")
    draw.rectangle((8, 8, 440, 44), fill=(0, 0, 0, 150))
    draw.text((16, 16), f"{object_id} / {split}", fill=(255, 255, 255), font=ImageFont.load_default())
    return preview


def _preview_contact_sheet(samples: list[dict[str, Any]], preview_path: Path, max_samples: int, max_size_px: int) -> None:
    if not samples:
        return
    selected = samples[:max_samples]
    tile_width = max(256, min(1024, max_size_px // 2))
    tile_height = tile_width
    columns = 2
    rows = int(math.ceil(len(selected) / float(columns)))
    canvas = Image.new("RGB", (columns * tile_width, rows * (tile_height + 30)), color=(255, 255, 255))
    font = ImageFont.load_default()
    for index, sample in enumerate(selected):
        image = Image.open(Path(str(sample["image_path"]))).convert("RGB")
        mask = np.asarray(Image.open(Path(str(sample["mask_path"]))).convert("L"))
        preview = _overlay_preview(np.asarray(image), mask, str(sample["object_id"]), str(sample["split"]))
        preview.thumbnail((tile_width, tile_height))
        x = (index % columns) * tile_width
        y = (index // columns) * (tile_height + 30)
        canvas.paste(preview.convert("RGB"), (x, y))
        draw = ImageDraw.Draw(canvas)
        label = f"{sample['object_id']}  {sample['split']}  roof={sample['roof_pixel_count']} sep={sample['separator_pixel_count']}"
        draw.rectangle((x, y + tile_height, x + tile_width, y + tile_height + 30), fill=(245, 245, 245))
        draw.text((x + 8, y + tile_height + 8), label[:72], fill=(0, 0, 0), font=font)
    ensure_directory(preview_path.parent)
    canvas.save(preview_path, quality=92)


def run_prepare_roof_segmentation_dataset_stage(config: PipelineConfig, object_ids: list[str] | None, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    inputs = get_required_mapping(config.values, "inputs")
    settings = _settings(config)
    source_path = _source_path(config, paths)
    orthophoto_aoi_path = resolve_project_path(config, str(paths["orthophoto_aoi"]))
    orthophoto_path = None
    fallback_orthophoto_candidates = [
        resolve_project_path(config, str(inputs["orthophoto"])),
        orthophoto_aoi_path,
        config.project_root / "data" / "runs" / "yolo_train_v1" / "preprocessed" / "orthophoto_aoi.tif",
    ]
    for fallback_orthophoto_path in fallback_orthophoto_candidates:
        if fallback_orthophoto_path.exists():
            orthophoto_path = fallback_orthophoto_path
            break
    if orthophoto_path is None:
        raise FileNotFoundError("Unable to locate an orthophoto for roof segmentation.")
    ndsm_path = resolve_project_path(config, str(paths["ndsm"]))
    if not ndsm_path.exists():
        fallback_candidates = [
            config.project_root / "data" / "processed" / "ndsm.tif",
            config.project_root / "data" / "runs" / "yolo_train_v1" / "processed" / "ndsm.tif",
        ]
        for fallback_ndsm_path in fallback_candidates:
            if fallback_ndsm_path.exists():
                ndsm_path = fallback_ndsm_path
                break
    roofline_path = _roofline_source_path(config, paths) if bool(settings["use_roofline_candidates"]) else None
    roofline_review_path = _roofline_review_path(config, paths)
    output_root = resolve_project_path(config, str(paths["roof_segmentation"]))
    report_path = resolve_project_path(config, str(paths["roof_segmentation_report"]))
    manifest_path = resolve_project_path(config, str(paths["roof_segmentation_manifest"]))
    preview_path = resolve_project_path(config, str(paths["roof_segmentation_preview"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    for candidate in (report_path, manifest_path, preview_path):
        if candidate.exists():
            refuse_overwrite(candidate, overwrite)
    ensure_directory(output_root)
    ensure_directory(report_path.parent)
    ensure_directory(manifest_path.parent)
    ensure_directory(preview_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("prepare-roof-segmentation-dataset", log_dir)

    outlines = gpd.read_file(source_path)
    if outlines.empty:
        raise ValueError(f"Validated outline file is empty: {source_path}")
    if bool(settings["include_roof_structure_prior"]):
        outlines = _with_roof_prior_attributes(config, outlines, paths)
    if object_ids is not None:
        selected_ids = {str(item) for item in object_ids}
        outlines = outlines[outlines["object_id"].astype(str).isin(selected_ids)].copy()
    else:
        if not bool(settings["process_all_validated_outlines"]) and "roof_type" in outlines.columns:
            outlines = outlines[outlines["roof_type"].astype(str).str.lower().isin({"gable", "hip", "shed", "complex"})].copy()
        outlines = outlines.sort_values(by="area_m2", ascending=False) if "area_m2" in outlines.columns else outlines
        max_buildings = int(settings["max_buildings"])
        if max_buildings > 0:
            outlines = outlines.head(max_buildings).copy()
    if outlines.empty:
        raise ValueError("No building outlines selected for roof segmentation dataset preparation.")

    samples: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    split_counts = {"train": 0, "val": 0, "test": 0}
    roof_pixel_total = 0
    with rasterio.open(orthophoto_path) as orthophoto_dataset, rasterio.open(ndsm_path) as ndsm_dataset:
        if outlines.crs is not None and orthophoto_dataset.crs is not None and outlines.crs != orthophoto_dataset.crs:
            outlines = outlines.to_crs(orthophoto_dataset.crs)
        if roofline_path is not None and roofline_path.exists():
            roofline_frame = gpd.read_file(roofline_path)
            if roofline_frame.crs != outlines.crs:
                roofline_frame = roofline_frame.to_crs(outlines.crs)
        else:
            roofline_frame = gpd.GeoDataFrame(columns=["object_id", "geometry"], geometry=[], crs=outlines.crs)

        for raw_row in outlines.itertuples():
            object_id = str(getattr(raw_row, "object_id", getattr(raw_row, "building_id", "")))
            if not object_id:
                failed.append({"object_id": "", "error": "Missing object_id."})
                continue
            try:
                polygon = _normalized_polygon(raw_row.geometry)
                if float(polygon.area) < float(settings["min_building_area_m2"]):
                    continue
                window = _window_for_geometry(orthophoto_dataset, polygon, float(settings["crop_buffer_m"]))
                if window.width <= 0 or window.height <= 0:
                    raise ValueError("Crop window is empty.")
                transform = orthophoto_dataset.window_transform(window)
                rgb = _read_rgb_window(orthophoto_dataset, window)
                if not np.any(rgb):
                    raise ValueError("Orthophoto crop is blank.")
                ndsm = _read_ndsm_window(ndsm_dataset, window)
                crop_shape = (int(rgb.shape[0]), int(rgb.shape[1]))
                roof_mask = _roof_mask(polygon, crop_shape, transform)
                combined_mask = np.zeros(crop_shape, dtype=np.uint8)
                combined_mask[roof_mask > 0] = 1

                split = _split_for_object(object_id, float(settings["train_ratio"]), float(settings["val_ratio"]))
                split_counts[split] += 1
                roof_pixel_count = int(np.count_nonzero(combined_mask == 1))
                roof_pixel_total += roof_pixel_count

                image_dir = output_root / "images" / split
                ndsm_dir = output_root / "ndsm" / split
                mask_dir = output_root / "masks" / split
                metadata_dir_split = output_root / "metadata" / split
                image_path = image_dir / f"{object_id}.png"
                ndsm_output_path = ndsm_dir / f"{object_id}.tif"
                mask_path = mask_dir / f"{object_id}.png"
                sample_metadata_path = metadata_dir_split / f"{object_id}.json"

                for path in (image_path, ndsm_output_path, mask_path, sample_metadata_path):
                    if path.exists():
                        refuse_overwrite(path, overwrite)
                for directory in (image_dir, ndsm_dir, mask_dir, metadata_dir_split):
                    ensure_directory(directory)

                Image.fromarray(rgb, mode="RGB").save(image_path)
                _write_ndsm_crop(ndsm_output_path, ndsm_dataset, window, ndsm)
                Image.fromarray(combined_mask, mode="L").save(mask_path)

                sample_record = {
                    "object_id": object_id,
                    "tile_id": str(getattr(raw_row, "tile_id", "")),
                    "split": split,
                    "source_outline_path": str(source_path),
                    "image_path": str(image_path),
                    "ndsm_path": str(ndsm_output_path),
                    "mask_path": str(mask_path),
                    "metadata_path": str(sample_metadata_path),
                    "roof_type": str(getattr(raw_row, "roof_type", "unknown")),
                    "roof_type_confidence": float(getattr(raw_row, "roof_type_confidence", 0.0)),
                    "roof_complexity": str(getattr(raw_row, "roof_complexity", "unknown")),
                    "crop_buffer_m": float(settings["crop_buffer_m"]),
                    "window_width_px": int(window.width),
                    "window_height_px": int(window.height),
                    "roof_pixel_count": roof_pixel_count,
                    "separator_pixel_count": 0,
                    "roofline_source": str(roofline_path) if roofline_path is not None else "",
                    "roofline_review_source": str(roofline_review_path) if roofline_review_path is not None else "",
                }
                write_json(sample_metadata_path, sample_record)
                samples.append(sample_record)
                logger.info("Roof sample written", extra={"object_id": object_id, "split": split, "roof_pixels": roof_pixel_count})
            except (ValueError, OSError, AttributeError, TypeError) as error:
                failed.append({"object_id": object_id, "error": str(error)})

    if not samples:
        raise ValueError("No roof segmentation samples were generated.")

    manifest = {
        "status": "success" if not failed else "partial",
        "source_outline_path": str(source_path),
        "orthophoto": str(orthophoto_path),
        "ndsm": str(ndsm_path),
        "roofline_source": str(roofline_path) if roofline_path is not None else "",
        "roofline_review_source": str(roofline_review_path) if roofline_review_path is not None else "",
        "dataset_root": str(output_root),
        "sample_count": len(samples),
        "split_counts": split_counts,
        "roof_pixel_count": roof_pixel_total,
        "separator_pixel_count": 0,
        "failed_count": len(failed),
        "failed_objects": failed,
        "samples": samples,
    }
    write_json(manifest_path, manifest)
    _preview_contact_sheet(samples, preview_path, int(settings["max_preview_samples"]), int(settings["preview_max_size_px"]))
    report = {
        "status": "success" if not failed else "partial",
        "roof_segmentation_report": str(report_path),
        "roof_segmentation_manifest": str(manifest_path),
        "roof_segmentation_preview": str(preview_path),
        "dataset_root": str(output_root),
        "source_outline_path": str(source_path),
        "orthophoto": str(orthophoto_path),
        "ndsm": str(ndsm_path),
        "roofline_source": str(roofline_path) if roofline_path is not None else "",
        "sample_count": len(samples),
        "split_counts": split_counts,
        "roof_pixel_count": roof_pixel_total,
        "separator_pixel_count": 0,
        "failed_count": len(failed),
        "failed_objects": failed,
    }
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "prepare-roof-segmentation-dataset",
        [str(source_path), str(orthophoto_path), str(ndsm_path)] + ([str(roofline_path)] if roofline_path is not None else []),
        [str(manifest_path), str(report_path), str(preview_path)],
        {"crop_buffer_m": float(settings["crop_buffer_m"])},
        [],
    )
    return report
