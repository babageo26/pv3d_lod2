from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.ops import unary_union

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.geometry_utils import mask_transform
from src.utils.io_utils import ensure_directory, read_json, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _object_metadata_from_item(item: Any, tiles_dir: Path) -> dict[str, Any]:
    metadata_path = getattr(item, "metadata_path", None)
    if metadata_path:
        return read_json(Path(str(metadata_path)))
    return read_json(tiles_dir / f"{item.tile_id}.json")


def _object_metadata_from_dict(item: dict[str, Any], tiles_dir: Path) -> dict[str, Any]:
    metadata_path = item.get("metadata_path")
    if metadata_path:
        return read_json(Path(str(metadata_path)))
    return read_json(tiles_dir / f"{item['tile_id']}.json")


def _polygon_from_mask(mask_path: Path, transform: Affine) -> Any:
    mask = np.asarray(Image.open(mask_path).convert("L"))
    binary = (mask > 0).astype(np.uint8)
    geometries = [shape(geometry) for geometry, value in shapes(binary, mask=binary.astype(bool), transform=transform) if int(value) == 1]
    if not geometries:
        raise ValueError(f"No positive mask pixels found: {mask_path}")
    merged = unary_union(geometries)
    if merged.geom_type == "Polygon":
        polygon = merged
    else:
        polygon = max(list(merged.geoms), key=lambda item: item.area)
    if polygon.is_empty or polygon.area <= 0.0:
        raise ValueError(f"Mask polygon is empty or invalid area: {mask_path}")
    return polygon


def run_polygonize_outline_stage(config: PipelineConfig, object_ids: list[str] | None, overwrite: bool, qc_passed_masks_only: bool, from_sam_report: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    report_path = resolve_project_path(config, str(paths["sam_segmentation_report"]))
    qc_passed_path = resolve_project_path(config, str(paths["sam_mask_qc_passed"]))
    qc_review_path = resolve_project_path(config, str(paths["sam_mask_qc_review"]))
    tiles_dir = resolve_project_path(config, str(paths["tiles"]))
    output_path = resolve_project_path(config, str(paths["raw_building_polygon"]))
    polygonize_report_path = resolve_project_path(config, str(paths["polygonize_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    if output_path.exists():
        refuse_overwrite(output_path, overwrite)
    if polygonize_report_path.exists():
        refuse_overwrite(polygonize_report_path, overwrite)
    ensure_directory(output_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("polygonize-outline", log_dir)

    use_qc_outputs = (qc_passed_path.exists() or qc_review_path.exists()) and not from_sam_report
    rows: list[dict[str, Any]] = []
    geometries: list[Any] = []
    crs = None
    failed: list[dict[str, str]] = []

    if use_qc_outputs:
        qc_frames: list[gpd.GeoDataFrame] = []
        qc_paths = (qc_passed_path,) if qc_passed_masks_only else (qc_passed_path, qc_review_path)
        for path in qc_paths:
            if path.exists():
                frame = gpd.read_file(path)
                if not frame.empty:
                    qc_frames.append(frame)
        if not qc_frames:
            raise ValueError("QC mask outputs exist but contain no rows.")
        qc_frame = gpd.GeoDataFrame(pd.concat(qc_frames, ignore_index=True), geometry="geometry", crs=qc_frames[0].crs)
        crs = qc_frames[0].crs
        selected_ids = set(object_ids) if object_ids else {str(item.object_id) for item in qc_frame.itertuples()}
        source_mode = "sam_mask_qc"
        for item in qc_frame.itertuples():
            object_id = str(item.object_id)
            if object_id not in selected_ids:
                continue
            polygon = _polygon_from_mask(Path(str(item.sam_mask)), mask_transform(_object_metadata_from_item(item, tiles_dir)))
            geometries.append(polygon)
            rows.append({"object_id": object_id, "tile_id": str(item.tile_id), "roof_type": str(getattr(item, "roof_type", "building")), "sam_score": float(item.sam_score), "mask_area_px": int(getattr(item, "mask_area_px", 0)), "qc_status": str(getattr(item, "qc_status", "unknown")), "polygonize_action": str(getattr(item, "polygonize_action", "polygonize")), "raw_area_m2": float(polygon.area), "raw_perimeter_m": float(polygon.length), "valid_raw": bool(polygon.is_valid)})
            logger.info("Polygonized QC mask", extra={"object_id": object_id, "area_m2": float(polygon.area)})
    else:
        sam_report = read_json(report_path)
        processed_objects = sam_report.get("processed_objects")
        if not isinstance(processed_objects, list):
            raise ValueError("SAM report must contain processed_objects list.")
        selected_ids = set(object_ids) if object_ids else {str(item["object_id"]) for item in processed_objects}
        source_mode = "sam_segmentation"
        for item in processed_objects:
            if not isinstance(item, dict):
                raise ValueError("Each SAM processed object must be a JSON object.")
            object_id = str(item["object_id"])
            if object_id not in selected_ids:
                continue
            try:
                tile_metadata = _object_metadata_from_dict(item, tiles_dir)
                crs = str(tile_metadata["crs"])
                polygon = _polygon_from_mask(Path(str(item["sam_mask"])), mask_transform(tile_metadata))
                geometries.append(polygon)
                rows.append({"object_id": object_id, "tile_id": str(item["tile_id"]), "roof_type": str(item.get("roof_type", "building")), "sam_score": float(item["sam_score"]), "mask_area_px": int(item["mask_area_px"]), "raw_area_m2": float(polygon.area), "raw_perimeter_m": float(polygon.length), "valid_raw": bool(polygon.is_valid)})
                logger.info("Polygonized SAM mask", extra={"object_id": object_id, "area_m2": float(polygon.area)})
            except (FileNotFoundError, KeyError, ValueError, OSError) as error:
                failed.append({"object_id": object_id, "error": str(error)})

    if not rows:
        raise ValueError("No SAM masks were polygonized.")

    frame = gpd.GeoDataFrame(rows, geometry=geometries, crs=crs)
    frame.to_file(output_path, driver="GeoJSON")

    report: dict[str, Any] = {
        "status": "success" if not failed else "partial",
        "raw_building_polygon": str(output_path),
        "polygonize_report": str(polygonize_report_path),
        "object_count_requested": len(selected_ids),
        "polygon_success_count": len(rows),
        "polygon_failed_count": len(failed),
        "failed_objects": failed,
        "source_mode": source_mode,
        "qc_passed_masks_only": qc_passed_masks_only,
        "from_sam_report": from_sam_report,
    }
    write_json(polygonize_report_path, report)
    write_stage_metadata(metadata_dir, "polygonize-outline", [str(report_path)], [str(output_path), str(polygonize_report_path)], {"object_ids": sorted(selected_ids)}, [])
    return report
