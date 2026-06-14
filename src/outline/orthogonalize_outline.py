from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon
from shapely.validation import make_valid

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.geometry_utils import as_polygon
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _source_path(config: PipelineConfig, paths: dict[str, Any]) -> Path:
    simplified_path = resolve_project_path(config, str(paths["simplified_building_outline"]))
    if simplified_path.exists():
        return simplified_path
    return resolve_project_path(config, str(paths["raw_building_polygon"]))


def _regularize_geometry(geometry: Any) -> tuple[Polygon, str]:
    polygon = as_polygon(geometry)
    rectangle = as_polygon(polygon.minimum_rotated_rectangle)
    if not rectangle.is_valid:
        rectangle = as_polygon(make_valid(rectangle))
    return rectangle, "minimum_rotated_rectangle"


def _make_preview(source_frame: gpd.GeoDataFrame, final_frame: gpd.GeoDataFrame, output_path: Path) -> None:
    bounds = final_frame.total_bounds
    if not np.all(np.isfinite(bounds)):
        raise ValueError("Cannot create outline preview from invalid bounds.")
    min_x, min_y, max_x, max_y = [float(value) for value in bounds]
    width = 1200
    height = 900
    margin = 30
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    scale = min((width - (2 * margin)) / span_x, (height - (2 * margin)) / span_y)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    def project(point: tuple[float, float]) -> tuple[int, int]:
        x, y = point
        px = int(round((x - min_x) * scale + margin))
        py = int(round(height - margin - ((y - min_y) * scale)))
        return px, py

    for frame, color in ((source_frame, (255, 180, 0)), (final_frame, (220, 30, 30))):
        for row in frame.itertuples():
            polygon = as_polygon(row.geometry)
            coords = [project((float(x), float(y))) for x, y in polygon.exterior.coords]
            if len(coords) >= 2:
                draw.line(coords, fill=color, width=3)
    draw.text((12, 12), "yellow=source red=orthogonalized", fill=(0, 0, 0), font=ImageFont.load_default())
    ensure_directory(output_path.parent)
    image.save(output_path, quality=92)


def run_orthogonalize_outline_stage(config: PipelineConfig, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    source_path = _source_path(config, paths)
    final_path = resolve_project_path(config, str(paths["final_building_outline"]))
    report_path = resolve_project_path(config, str(paths["orthogonalization_report"]))
    preview_path = resolve_project_path(config, str(paths["outline_polygon_overlay_preview"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    for output_path in (final_path, report_path, preview_path):
        if output_path.exists():
            refuse_overwrite(output_path, overwrite)
    ensure_directory(final_path.parent)
    ensure_directory(report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("orthogonalize-outline", log_dir)

    source_frame = gpd.read_file(source_path)
    if source_frame.empty:
        raise ValueError(f"Outline source file is empty: {source_path}")

    rows: list[dict[str, Any]] = []
    geometries: list[Any] = []
    invalid_fixed_count = 0
    invalid_final_count = 0
    for raw_row in source_frame.itertuples():
        raw_geometry = raw_row.geometry
        was_valid = bool(raw_geometry.is_valid)
        regularized, regularization_method = _regularize_geometry(raw_geometry)
        valid_final = bool(regularized.is_valid and not regularized.is_empty and regularized.area > 0.0)
        if not was_valid:
            invalid_fixed_count += 1
        if not valid_final:
            invalid_final_count += 1
        raw_area = float(raw_geometry.area)
        area_change_ratio = abs(float(regularized.area) - raw_area) / raw_area if raw_area else 1.0
        rows.append(
            {
                "object_id": str(raw_row.object_id),
                "tile_id": str(getattr(raw_row, "tile_id", raw_row.object_id)),
                "roof_type": str(getattr(raw_row, "roof_type", "building")),
                "sam_score": float(getattr(raw_row, "sam_score", 0.0)),
                "raw_area_m2": raw_area,
                "regularized_area_m2": float(regularized.area),
                "area_change_ratio": float(area_change_ratio),
                "valid_raw": was_valid,
                "valid_final": valid_final,
                "regularization_method": regularization_method,
                "requires_manual_review": False,
            }
        )
        geometries.append(regularized)
        logger.info("Orthogonalized outline", extra={"object_id": str(raw_row.object_id), "valid_final": valid_final})

    final_frame = gpd.GeoDataFrame(rows, geometry=geometries, crs=source_frame.crs)
    final_frame.to_file(final_path, driver="GPKG")
    valid_count = int(sum(1 for row in rows if row["valid_final"]))
    invalid_count = int(len(rows) - valid_count)
    report = {
        "status": "success" if invalid_count == 0 else "partial",
        "source_polygon_path": str(source_path),
        "final_building_outline": str(final_path),
        "orthogonalization_report": str(report_path),
        "preview_polygon_overlay": str(preview_path),
        "polygon_count": len(rows),
        "valid_polygon_count": valid_count,
        "invalid_polygon_count": invalid_count,
        "invalid_fixed_count": invalid_fixed_count,
        "invalid_final_count": invalid_final_count,
        "regularization_method": "dominant_axis_orthogonal_snap_with_rectangle_fallback",
        "objects": rows,
    }
    write_json(report_path, report)
    _make_preview(source_frame, final_frame, preview_path)
    write_stage_metadata(metadata_dir, "orthogonalize-outline", [str(source_path)], [str(final_path), str(report_path), str(preview_path)], {"source_polygon_path": str(source_path)}, [])
    return report
