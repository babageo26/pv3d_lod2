from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely.validation import make_valid

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def run_simplify_outline_stage(config: PipelineConfig, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    settings = get_required_mapping(config.values, "outline_simplification")
    raw_path = resolve_project_path(config, str(paths["raw_building_polygon"]))
    output_path = resolve_project_path(config, str(paths["simplified_building_outline"]))
    report_path = resolve_project_path(config, str(paths["simplification_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    for path in (output_path, report_path):
        if path.exists():
            refuse_overwrite(path, overwrite)
    ensure_directory(output_path.parent)
    ensure_directory(report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("simplify-outline", log_dir)

    raw_frame = gpd.read_file(raw_path)
    if raw_frame.empty:
        raise ValueError(f"Raw building polygon file is empty: {raw_path}")

    tolerance_m = float(settings["tolerance_m"])
    manual_review_threshold = float(settings["manual_review_area_change_ratio"])
    rows: list[dict[str, Any]] = []
    geometries: list[Any] = []

    for raw_row in raw_frame.itertuples():
        raw_geometry = make_valid(raw_row.geometry)
        simplified = make_valid(raw_geometry.simplify(tolerance_m, preserve_topology=True))
        area_change = abs(float(simplified.area) - float(raw_geometry.area)) / float(raw_geometry.area) if raw_geometry.area else 1.0
        row = dict(raw_row._asdict())
        row.pop("Index", None)
        row.pop("geometry", None)
        row["raw_area_m2"] = float(raw_geometry.area)
        row["simplified_area_m2"] = float(simplified.area)
        row["area_change_ratio"] = float(area_change)
        row["requires_manual_review"] = bool(area_change > manual_review_threshold)
        rows.append(row)
        geometries.append(simplified)
        logger.info("Simplified outline", extra={"object_id": str(raw_row.object_id), "area_change_ratio": float(area_change)})

    output_frame = gpd.GeoDataFrame(rows, geometry=geometries, crs=raw_frame.crs)
    output_frame.to_file(output_path, driver="GPKG")
    report = {
        "status": "success",
        "raw_building_polygon": str(raw_path),
        "simplified_building_outline": str(output_path),
        "simplification_report": str(report_path),
        "polygon_count": len(rows),
        "manual_review_count": int(sum(1 for row in rows if row["requires_manual_review"])),
        "method": str(settings["method"]),
        "tolerance_m": tolerance_m,
        "objects": rows,
    }
    write_json(report_path, report)
    write_stage_metadata(metadata_dir, "simplify-outline", [str(raw_path)], [str(output_path), str(report_path)], {"tolerance_m": tolerance_m}, [])
    return report
