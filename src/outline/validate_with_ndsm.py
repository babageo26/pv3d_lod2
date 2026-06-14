from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from shapely.validation import make_valid

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.geometry_utils import compactness, rectangularity
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _valid_geometry(geometry: Any) -> Any:
    valid = make_valid(geometry)
    if valid.is_empty:
        raise ValueError("Geometry is empty after validation.")
    if hasattr(valid, "geoms") and valid.geom_type != "Polygon":
        polygons = [item for item in valid.geoms if item.geom_type == "Polygon" and not item.is_empty]
        if not polygons:
            raise ValueError(f"Geometry has no polygon component: {valid.geom_type}")
        return max(polygons, key=lambda item: item.area)
    return valid


def _ndsm_values_for_geometry(dataset: rasterio.io.DatasetReader, geometry: Any) -> np.ndarray | None:
    mask = geometry_mask([geometry], out_shape=(dataset.height, dataset.width), transform=dataset.transform, invert=True, all_touched=True)
    array = dataset.read(1, masked=False)
    values = array[mask]
    valid = np.isfinite(values)
    if dataset.nodata is not None:
        valid &= values != dataset.nodata
    values = values[valid]
    if values.size == 0:
        return None
    return values.astype(np.float32)


def _building_score(mean_ndsm: float, max_ndsm: float, area_m2: float, compactness_value: float, rectangularity_value: float) -> float:
    return float(max(0.0, min(1.0, 0.30 * min(1.0, mean_ndsm / 5.0) + 0.20 * min(1.0, max_ndsm / 10.0) + 0.15 * min(1.0, area_m2 / 50.0) + 0.15 * compactness_value + 0.20 * rectangularity_value)))


def _status_and_flag(score: float) -> tuple[str, str]:
    if score >= 0.70:
        return "accepted", "A"
    if score >= 0.45:
        return "uncertain", "B"
    return "rejected", "D"


def run_validate_outline_stage(config: PipelineConfig, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    final_outline_path = resolve_project_path(config, str(paths["final_building_outline"]))
    ndsm_path = resolve_project_path(config, str(paths["ndsm"]))
    if not ndsm_path.exists():
        fallback_candidates = [
            config.project_root / "data" / "runs" / "yolo_train_v1" / "processed" / "ndsm.tif",
            config.project_root / "data" / "processed" / "ndsm.tif",
        ]
        for fallback_ndsm_path in fallback_candidates:
            if fallback_ndsm_path.exists():
                ndsm_path = fallback_ndsm_path
                break
    validated_path = resolve_project_path(config, str(paths["validated_building_outline"]))
    report_path = resolve_project_path(config, str(paths["outline_validation_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    for output_path in (validated_path, report_path):
        if output_path.exists():
            refuse_overwrite(output_path, overwrite)
    ensure_directory(validated_path.parent)
    ensure_directory(report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("validate-outline", log_dir)

    outlines = gpd.read_file(final_outline_path)
    if outlines.empty:
        raise ValueError(f"Final building outline file is empty: {final_outline_path}")

    rows: list[dict[str, Any]] = []
    geometries: list[Any] = []
    failed: list[dict[str, str]] = []

    with rasterio.open(ndsm_path) as dataset:
        if outlines.crs != dataset.crs:
            outlines = outlines.to_crs(dataset.crs)
        for raw_row in outlines.itertuples():
            object_id = str(raw_row.object_id)
            try:
                geometry = _valid_geometry(raw_row.geometry)
                area_m2 = float(geometry.area)
                perimeter_m = float(geometry.length)
                rectangle_area = float(geometry.minimum_rotated_rectangle.area)
                compactness_value = compactness(area_m2, perimeter_m)
                rectangularity_value = rectangularity(area_m2, rectangle_area)
                values = _ndsm_values_for_geometry(dataset, geometry)
                ndsm_available = values is not None
                mean_ndsm = float(np.mean(values)) if values is not None else 0.0
                max_ndsm = float(np.max(values)) if values is not None else 0.0
                p95_ndsm = float(np.percentile(values, 95)) if values is not None else 0.0
                score = _building_score(mean_ndsm, max_ndsm, area_m2, compactness_value, rectangularity_value)
                status, quality_flag = _status_and_flag(score)
                area_change_ratio = float(getattr(raw_row, "area_change_ratio", 0.0))
                manual_review = status != "accepted" or area_change_ratio > 0.30
                row = {
                    "building_id": object_id,
                    "object_id": object_id,
                    "tile_id": str(raw_row.tile_id),
                    "roof_type": str(raw_row.roof_type),
                    "mean_nDSM": mean_ndsm,
                    "max_nDSM": max_ndsm,
                    "p95_nDSM": p95_ndsm,
                    "area_m2": area_m2,
                    "perimeter_m": perimeter_m,
                    "compactness": compactness_value,
                    "rectangularity": rectangularity_value,
                    "building_score": score,
                    "status": status,
                    "quality_flag": quality_flag,
                    "requires_manual_review": manual_review,
                    "area_change_ratio": area_change_ratio,
                    "valid_geometry": bool(geometry.is_valid),
                    "ndsm_available": ndsm_available,
                }
                rows.append(row)
                geometries.append(geometry)
                logger.info("Validated outline", extra={"object_id": object_id, "building_score": score})
            except (ValueError, OSError, AttributeError) as error:
                failed.append({"object_id": object_id, "error": str(error)})

    if not rows:
        raise ValueError("No building outlines were validated.")

    validated_frame = gpd.GeoDataFrame(rows, geometry=geometries, crs=outlines.crs)
    validated_frame.to_file(validated_path, driver="GPKG")
    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    report: dict[str, Any] = {
        "status": "success" if not failed else "partial",
        "outline_validation_report": str(report_path),
        "validated_building_outline": str(validated_path),
        "final_building_outline": str(final_outline_path),
        "ndsm": str(ndsm_path),
        "object_count": len(rows),
        "valid_polygon_count": int(sum(1 for row in rows if row["valid_geometry"])),
        "invalid_polygon_count": int(sum(1 for row in rows if not row["valid_geometry"])),
        "manual_review_count": int(sum(1 for row in rows if row["requires_manual_review"])),
        "status_counts": status_counts,
        "failed_objects": failed,
        "objects": rows,
    }
    write_json(report_path, report)
    write_stage_metadata(metadata_dir, "validate-outline", [str(final_outline_path), str(ndsm_path)], [str(validated_path), str(report_path)], {}, [])
    return report
