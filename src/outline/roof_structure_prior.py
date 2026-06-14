from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely.geometry import Polygon
from shapely.validation import make_valid

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.geometry_utils import as_polygon, compactness, rectangularity
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _source_path(config: PipelineConfig, paths: dict[str, Any]) -> Path:
    validated_path = resolve_project_path(config, str(paths["validated_building_outline"]))
    if validated_path.exists():
        return validated_path
    return resolve_project_path(config, str(paths["final_building_outline"]))


def _normalized_polygon(geometry: Any) -> Polygon:
    polygon = as_polygon(geometry)
    if polygon.is_empty:
        raise ValueError("Geometry is empty.")
    if not polygon.is_valid:
        polygon = as_polygon(make_valid(polygon))
    if polygon.is_empty or polygon.area <= 0.0:
        raise ValueError("Geometry is empty after validation.")
    return polygon


def _edge_lengths_and_angles(polygon: Polygon) -> list[tuple[float, float]]:
    rectangle = as_polygon(polygon.minimum_rotated_rectangle)
    coords = list(rectangle.exterior.coords)
    if len(coords) < 5:
        raise ValueError("Cannot derive roof orientation from rectangle coordinates.")
    edges: list[tuple[float, float]] = []
    for index in range(len(coords) - 1):
        x1, y1 = coords[index]
        x2, y2 = coords[index + 1]
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(math.hypot(dx, dy))
        if length <= 0.0:
            continue
        angle = float(math.degrees(math.atan2(dy, dx)) % 180.0)
        edges.append((length, angle))
    if len(edges) < 2:
        raise ValueError("Cannot derive roof orientation from degenerate rectangle.")
    return edges


def _nearest_direction(angle_degrees: float) -> str:
    candidates = {
        "east-west": 0.0,
        "northeast-southwest": 45.0,
        "north-south": 90.0,
        "northwest-southeast": 135.0,
    }
    normalized = angle_degrees % 180.0
    return min(candidates, key=lambda label: min(abs(normalized - candidates[label]), 180.0 - abs(normalized - candidates[label])))


def _dominant_axis_metrics(polygon: Polygon) -> tuple[float, float, str]:
    edges = _edge_lengths_and_angles(polygon)
    edges_sorted = sorted(edges, key=lambda item: item[0], reverse=True)
    dominant_length, dominant_angle = edges_sorted[0]
    opposite_length = edges_sorted[1][0] if len(edges_sorted) > 1 else dominant_length
    aspect_ratio = float(max(dominant_length, opposite_length) / max(min(dominant_length, opposite_length), 1e-6))
    return dominant_length, aspect_ratio, _nearest_direction(dominant_angle)


def _roof_type_from_geometry(
    original_roof_type: str,
    area_m2: float,
    compactness_value: float,
    rectangularity_value: float,
    aspect_ratio: float,
    mean_ndsm: float,
    max_ndsm: float,
    p95_ndsm: float,
) -> str:
    original = original_roof_type.strip().lower()
    if original in {"flat", "gable", "hip", "shed", "complex"}:
        return original
    if mean_ndsm <= 1.5 and max_ndsm <= 3.0:
        return "flat"
    if rectangularity_value >= 0.85 and compactness_value >= 0.35:
        return "hip" if aspect_ratio <= 1.45 else "gable"
    if rectangularity_value >= 0.70 and compactness_value >= 0.20:
        return "gable" if aspect_ratio >= 1.35 else "hip"
    if area_m2 >= 250.0 and p95_ndsm >= 8.0 and aspect_ratio >= 2.0:
        return "shed"
    if rectangularity_value >= 0.55 and compactness_value >= 0.12:
        return "shed"
    return "complex"


def _roof_complexity(roof_type: str, rectangularity_value: float, compactness_value: float) -> str:
    if roof_type in {"flat", "shed"}:
        return "simple"
    if roof_type in {"gable", "hip"}:
        if rectangularity_value >= 0.72 and compactness_value >= 0.20:
            return "simple"
        if rectangularity_value >= 0.55:
            return "medium"
        return "complex"
    if roof_type == "complex":
        if rectangularity_value >= 0.45:
            return "medium"
        return "complex"
    return "unknown"


def _roof_sections_estimate(roof_type: str, roof_complexity: str, area_m2: float, aspect_ratio: float) -> int:
    if roof_type == "flat":
        return 1
    if roof_type == "shed":
        return 1
    if roof_type == "gable":
        return 2
    if roof_type == "hip":
        return 4
    if roof_complexity == "medium":
        return 4 if area_m2 < 500.0 else 6
    if roof_complexity == "complex":
        if area_m2 < 300.0:
            return 4
        if area_m2 < 1000.0:
            return 6
        return 8 if aspect_ratio < 2.0 else 10
    return 1


def _dominant_roof_section(roof_type: str, roof_complexity: str, aspect_ratio: float) -> str:
    if roof_complexity == "complex":
        return "multiple"
    if roof_type == "flat":
        return "main block"
    if roof_type == "shed":
        return "wing" if aspect_ratio >= 1.8 else "main block"
    if roof_type in {"gable", "hip"}:
        return "main block"
    return "unknown"


def _roof_symmetry(roof_type: str, roof_complexity: str, aspect_ratio: float, rectangularity_value: float) -> str:
    if roof_complexity == "complex":
        return "mixed"
    if roof_type == "flat":
        return "symmetric" if aspect_ratio <= 1.6 and rectangularity_value >= 0.70 else "mixed"
    if roof_type == "hip":
        return "symmetric" if aspect_ratio <= 1.8 else "asymmetric"
    if roof_type == "gable":
        return "symmetric" if aspect_ratio <= 1.5 else "asymmetric"
    if roof_type == "shed":
        return "asymmetric"
    return "unknown"


def _roof_type_confidence(
    roof_type: str,
    compactness_value: float,
    rectangularity_value: float,
    aspect_ratio: float,
    mean_ndsm: float,
    max_ndsm: float,
    p95_ndsm: float,
    area_change_ratio: float,
) -> float:
    base_confidence = {
        "flat": 0.82,
        "gable": 0.84,
        "hip": 0.86,
        "shed": 0.74,
        "complex": 0.68,
        "unknown": 0.35,
    }.get(roof_type, 0.50)
    shape_bonus = 0.15 * min(max(rectangularity_value, 0.0), 1.0) + 0.10 * min(max(compactness_value, 0.0), 1.0)
    height_bonus = 0.10 * min(max(mean_ndsm / 10.0, 0.0), 1.0) + 0.05 * min(max(max_ndsm / 15.0, 0.0), 1.0) + 0.05 * min(max(p95_ndsm / 12.0, 0.0), 1.0)
    aspect_bonus = 0.05 * min(max(2.5 - abs(aspect_ratio - 1.5), 0.0) / 2.5, 1.0)
    penalty = 0.10 if area_change_ratio > 0.25 else 0.0
    confidence = base_confidence + shape_bonus + height_bonus + aspect_bonus - penalty
    return float(max(0.0, min(0.99, confidence)))


def _quality_flag(confidence: float, roof_type: str, area_change_ratio: float) -> str:
    if roof_type == "unknown" or confidence < 0.50:
        return "D"
    if confidence >= 0.85 and area_change_ratio <= 0.20:
        return "A"
    if confidence >= 0.70:
        return "B"
    if confidence >= 0.55:
        return "C"
    return "D"


def run_roof_structure_prior_stage(config: PipelineConfig, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    source_path = _source_path(config, paths)
    output_path = resolve_project_path(config, str(paths["roof_structure_prior"]))
    json_path = resolve_project_path(config, str(paths["roof_structure_prior_json"]))
    report_path = resolve_project_path(config, str(paths["roof_structure_prior_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    for candidate in (output_path, json_path, report_path):
        if candidate.exists():
            refuse_overwrite(candidate, overwrite)
    ensure_directory(output_path.parent)
    ensure_directory(json_path.parent)
    ensure_directory(report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("roof-structure-prior", log_dir)

    source_frame = gpd.read_file(source_path)
    if source_frame.empty:
        raise ValueError(f"Validated outline file is empty: {source_path}")

    rows: list[dict[str, Any]] = []
    geometries: list[Polygon] = []
    failed: list[dict[str, str]] = []

    for raw_row in source_frame.itertuples():
        object_id = str(getattr(raw_row, "object_id", getattr(raw_row, "building_id", "")))
        if not object_id:
            failed.append({"object_id": "", "error": "Missing object_id."})
            continue
        try:
            geometry = _normalized_polygon(raw_row.geometry)
            area_m2 = float(geometry.area)
            perimeter_m = float(geometry.length)
            rectangle_area = float(geometry.minimum_rotated_rectangle.area)
            compactness_value = compactness(area_m2, perimeter_m)
            rectangularity_value = rectangularity(area_m2, rectangle_area)
            _, aspect_ratio, ridge_direction = _dominant_axis_metrics(geometry)
            mean_ndsm = float(getattr(raw_row, "mean_nDSM", 0.0))
            max_ndsm = float(getattr(raw_row, "max_nDSM", 0.0))
            p95_ndsm = float(getattr(raw_row, "p95_nDSM", max_ndsm))
            area_change_ratio = float(getattr(raw_row, "area_change_ratio", 0.0))
            original_roof_type = str(getattr(raw_row, "roof_type", "unknown"))
            roof_type = _roof_type_from_geometry(
                original_roof_type,
                area_m2,
                compactness_value,
                rectangularity_value,
                aspect_ratio,
                mean_ndsm,
                max_ndsm,
                p95_ndsm,
            )
            roof_complexity = _roof_complexity(roof_type, rectangularity_value, compactness_value)
            roof_sections_count = _roof_sections_estimate(roof_type, roof_complexity, area_m2, aspect_ratio)
            dominant_roof_section = _dominant_roof_section(roof_type, roof_complexity, aspect_ratio)
            roof_symmetry = _roof_symmetry(roof_type, roof_complexity, aspect_ratio, rectangularity_value)
            roof_type_confidence = _roof_type_confidence(
                roof_type,
                compactness_value,
                rectangularity_value,
                aspect_ratio,
                mean_ndsm,
                max_ndsm,
                p95_ndsm,
                area_change_ratio,
            )
            quality_flag = _quality_flag(roof_type_confidence, roof_type, area_change_ratio)
            requires_manual_review = quality_flag in {"C", "D"} or roof_type == "complex" or area_change_ratio > 0.25
            row = {
                "building_id": object_id,
                "object_id": object_id,
                "tile_id": str(getattr(raw_row, "tile_id", "")),
                "roof_type": roof_type,
                "roof_type_confidence": roof_type_confidence,
                "roof_complexity": roof_complexity,
                "ridge_direction": ridge_direction,
                "roof_sections_count": int(roof_sections_count),
                "dominant_roof_section": dominant_roof_section,
                "roof_symmetry": roof_symmetry,
                "area_m2": area_m2,
                "perimeter_m": perimeter_m,
                "compactness": compactness_value,
                "rectangularity": rectangularity_value,
                "aspect_ratio": aspect_ratio,
                "mean_nDSM": mean_ndsm,
                "max_nDSM": max_ndsm,
                "p95_nDSM": p95_ndsm,
                "area_change_ratio": area_change_ratio,
                "quality_flag": quality_flag,
                "requires_manual_review": requires_manual_review,
                "source_roof_type": original_roof_type,
            }
            rows.append(row)
            geometries.append(geometry)
            logger.info("Roof prior estimated", extra={"object_id": object_id, "roof_type": roof_type, "quality_flag": quality_flag})
        except (ValueError, OSError, AttributeError, TypeError) as error:
            failed.append({"object_id": object_id, "error": str(error)})

    if not rows:
        raise ValueError("No roof structure priors were generated.")

    roof_type_counts: Counter[str] = Counter()
    complexity_counts: Counter[str] = Counter()
    quality_counts: Counter[str] = Counter()
    for row in rows:
        roof_type_counts[str(row["roof_type"])] += 1
        complexity_counts[str(row["roof_complexity"])] += 1
        quality_counts[str(row["quality_flag"])] += 1

    frame = gpd.GeoDataFrame(rows, geometry=geometries, crs=source_frame.crs)
    frame.to_file(output_path, driver="GPKG")

    json_payload: dict[str, Any] = {
        "status": "success" if not failed else "partial",
        "source_outline_path": str(source_path),
        "roof_structure_prior": str(output_path),
        "roof_structure_prior_json": str(json_path),
        "roof_structure_prior_report": str(report_path),
        "object_count": len(rows),
        "failed_count": len(failed),
        "failed_objects": failed,
        "objects": rows,
    }
    write_json(json_path, json_payload)

    report: dict[str, Any] = {
        "status": "success" if not failed else "partial",
        "source_outline_path": str(source_path),
        "roof_structure_prior": str(output_path),
        "roof_structure_prior_json": str(json_path),
        "roof_structure_prior_report": str(report_path),
        "object_count": len(rows),
        "failed_count": len(failed),
        "roof_type_counts": dict(sorted(roof_type_counts.items())),
        "roof_complexity_counts": dict(sorted(complexity_counts.items())),
        "quality_flag_counts": dict(sorted(quality_counts.items())),
        "manual_review_count": int(sum(1 for row in rows if bool(row["requires_manual_review"]))),
        "high_confidence_count": int(sum(1 for row in rows if str(row["quality_flag"]) == "A")),
        "medium_confidence_count": int(sum(1 for row in rows if str(row["quality_flag"]) == "B")),
        "low_confidence_count": int(sum(1 for row in rows if str(row["quality_flag"]) in {"C", "D"})),
        "failed_objects": failed,
    }
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "roof-structure-prior",
        [str(source_path)],
        [str(output_path), str(json_path), str(report_path)],
        {"source_outline_path": str(source_path)},
        [],
    )
    return report
