from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.features import geometry_mask
from rasterio.transform import rowcol
from rasterio.windows import from_bounds
from scipy.ndimage import binary_erosion
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon, mapping
from shapely.validation import make_valid
from sklearn.linear_model import LinearRegression, RANSACRegressor

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.geometry_utils import as_polygon
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _settings(config: PipelineConfig) -> dict[str, float | int | bool]:
    raw_settings = config.values.get("roof_aspect_prior", {})
    if not isinstance(raw_settings, dict):
        raw_settings = {}
    return {
        "min_valid_pixels": int(raw_settings.get("min_valid_pixels", 25)),
        "min_height_range_m": float(raw_settings.get("min_height_range_m", 0.75)),
        "allow_geometry_fallback": bool(raw_settings.get("allow_geometry_fallback", True)),
        "slope_min_deg": float(raw_settings.get("slope_min_deg", 3.0)),
        "slope_strong_deg": float(raw_settings.get("slope_strong_deg", 12.0)),
        "aspect_bin_degrees": float(raw_settings.get("aspect_bin_degrees", 15.0)),
        "preview_max_size_px": int(raw_settings.get("preview_max_size_px", 4096)),
        "preview_line_length_m": float(raw_settings.get("preview_line_length_m", 12.0)),
        "flat_slope_threshold_deg": float(raw_settings.get("flat_slope_threshold_deg", 4.0)),
        "low_confidence_pixel_count": int(raw_settings.get("low_confidence_pixel_count", 80)),
        "low_confidence_height_range_m": float(raw_settings.get("low_confidence_height_range_m", 1.5)),
    }


def _first_existing_path(candidates: list[Path], label: str) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{label} not found. Checked: " + ", ".join(str(item) for item in candidates))


def _source_outline_path(config: PipelineConfig, paths: dict[str, Any]) -> Path:
    return _first_existing_path(
        [
            resolve_project_path(config, str(paths["validated_building_outline"])),
            resolve_project_path(config, str(paths["final_building_outline"])),
        ],
        "Building outline",
    )


def _ndsm_path(config: PipelineConfig, paths: dict[str, Any]) -> Path:
    return _first_existing_path(
        [
            resolve_project_path(config, str(paths["ndsm"])),
            resolve_project_path(config, "data/runs/yolo_train_v1/processed/ndsm.tif"),
        ],
        "nDSM raster",
    )


def _orthophoto_path(config: PipelineConfig, paths: dict[str, Any]) -> Path | None:
    raw_candidates = [
        str(paths.get("orthophoto_aoi", "")),
        str(paths.get("raw_orthophoto", "")),
        "../data/raw/orthophoto/orthophoto_ft_ugm.tif",
    ]
    candidates = [resolve_project_path(config, item) for item in raw_candidates if item.strip()]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _normalized_polygon(geometry: Any) -> Polygon:
    polygon = as_polygon(geometry)
    if not polygon.is_valid:
        polygon = as_polygon(make_valid(polygon))
    if polygon.is_empty or polygon.area <= 0.0:
        raise ValueError("Building polygon is empty.")
    return polygon


def _angle_label(angle_degrees: float) -> str:
    candidates = {
        "east-west": 0.0,
        "northeast-southwest": 45.0,
        "north-south": 90.0,
        "northwest-southeast": 135.0,
    }
    normalized = angle_degrees % 180.0
    return min(candidates, key=lambda label: min(abs(normalized - candidates[label]), 180.0 - abs(normalized - candidates[label])))


def _fit_plane_ransac(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    threshold: float = 0.3,
    min_samples: int = 10,
) -> tuple[float, float, float, np.ndarray] | None:
    n = len(xs)
    if n < min_samples:
        return None
    try:
        ransac = RANSACRegressor(
            estimator=LinearRegression(),
            min_samples=max(min_samples, int(0.3 * n)),
            residual_threshold=threshold,
            max_trials=300,
            random_state=42,
        )
        ransac.fit(np.column_stack([xs, ys]), zs)
        inlier_mask: np.ndarray = ransac.inlier_mask_
        if int(np.sum(inlier_mask)) < min_samples:
            return None
        a = float(ransac.estimator_.coef_[0])
        b = float(ransac.estimator_.coef_[1])
        c = float(ransac.estimator_.intercept_)
        return a, b, c, inlier_mask
    except Exception:
        return None


def _extract_roof_planes(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    max_planes: int = 4,
    threshold: float = 0.3,
    min_inliers: int = 10,
) -> list[dict[str, Any]]:
    planes: list[dict[str, Any]] = []
    remaining = np.ones(len(xs), dtype=bool)
    for _ in range(max_planes):
        n_rem = int(np.sum(remaining))
        if n_rem < min_inliers * 2:
            break
        result = _fit_plane_ransac(xs[remaining], ys[remaining], zs[remaining], threshold, min_inliers)
        if result is None:
            break
        a, b, c, local_inliers = result
        global_idx = np.where(remaining)[0][local_inliers]
        inlier_count = int(np.sum(local_inliers))
        # Compute convex hull of this face in XY
        face_xy: list[list[float]] = []
        face_heights: list[float] = []
        try:
            pts_2d = np.column_stack([xs[global_idx], ys[global_idx]])
            if len(pts_2d) >= 3:
                hull = ConvexHull(pts_2d)
                for vi in hull.vertices:
                    fx, fy = float(pts_2d[vi, 0]), float(pts_2d[vi, 1])
                    face_xy.append([fx, fy])
                    face_heights.append(float(a * fx + b * fy + c))
        except Exception:
            pass
        planes.append({
            "a": a,
            "b": b,
            "c": c,
            "inlier_count": inlier_count,
            "inlier_indices": global_idx.tolist(),
            "face_coords_local": face_xy,
            "face_heights": face_heights,
        })
        remaining[global_idx] = False
    return planes


def _ridge_from_planes(planes: list[dict[str, Any]], total_pixels: int) -> tuple[float, float, float, int]:
    """Return (ridge_deg, confidence, dominant_aspect_deg, plane_count)."""
    if not planes:
        return 0.0, 0.0, 0.0, 0
    sorted_planes = sorted(planes, key=lambda p: p["inlier_count"], reverse=True)
    p1 = sorted_planes[0]
    a1, b1 = p1["a"], p1["b"]
    inlier_coverage = p1["inlier_count"] / max(total_pixels, 1)
    slope1 = math.degrees(math.atan(math.hypot(a1, b1)))
    if len(sorted_planes) >= 2:
        p2 = sorted_planes[1]
        a2, b2 = p2["a"], p2["b"]
        # Ridge direction from cross product of the two plane normals
        cross_x = b2 - b1
        cross_y = a1 - a2
        magnitude = math.hypot(cross_x, cross_y)
        if magnitude > 1e-6:
            ridge_deg = float(math.degrees(math.atan2(cross_y, cross_x)) % 180.0)
        else:
            ridge_deg = float(math.degrees(math.atan2(-a1, b1)) % 180.0)
        top2_coverage = (p1["inlier_count"] + p2["inlier_count"]) / max(total_pixels, 1)
        slope2 = math.degrees(math.atan(math.hypot(a2, b2)))
        slope_factor = min((slope1 + slope2) / 2.0 / 15.0, 1.0)
        confidence = float(min(0.95, 0.55 + 0.25 * top2_coverage + 0.15 * slope_factor))
    else:
        ridge_deg = float(math.degrees(math.atan2(-a1, b1)) % 180.0)
        slope_factor = min(slope1 / 15.0, 1.0)
        confidence = float(min(0.80, 0.35 + 0.25 * inlier_coverage + 0.20 * slope_factor))
    dominant_aspect = float((ridge_deg + 90.0) % 180.0)
    return ridge_deg, confidence, dominant_aspect, len(planes)


def _quality_flag(confidence: float, valid_pixels: int, height_range: float, settings: dict[str, float | int | bool]) -> str:
    if valid_pixels < int(settings["min_valid_pixels"]) or height_range < float(settings["min_height_range_m"]):
        return "D"
    if confidence >= 0.75:
        return "A"
    if confidence >= 0.55:
        return "B"
    if confidence >= 0.35:
        return "C"
    return "D"


def _analyze_polygon(
    dataset: rasterio.io.DatasetReader,
    polygon: Polygon,
    settings: dict[str, float | int | bool],
) -> dict[str, Any]:
    window = from_bounds(*polygon.bounds, transform=dataset.transform).round_offsets().round_lengths()
    if window.width <= 0 or window.height <= 0:
        raise ValueError("nDSM crop window is empty.")
    array = dataset.read(1, window=window, boundless=True, fill_value=dataset.nodata if dataset.nodata is not None else np.nan).astype(np.float32)
    transform = dataset.window_transform(window)
    # all_touched=True to capture all pixels touched by the polygon boundary
    mask = geometry_mask([mapping(polygon)], out_shape=array.shape, transform=transform, invert=True, all_touched=True)
    finite = np.isfinite(array) & mask
    if dataset.nodata is not None:
        finite &= array != float(dataset.nodata)
    values = array[finite]
    valid_pixels = int(values.size)
    if valid_pixels < int(settings["min_valid_pixels"]):
        raise ValueError(f"Too few valid nDSM pixels: {valid_pixels}")

    height_p10 = float(np.percentile(values, 10.0))
    height_p50 = float(np.percentile(values, 50.0))
    height_p95 = float(np.percentile(values, 95.0))
    height_range = float(height_p95 - height_p10)
    flat_roof_likelihood = float(max(0.0, min(1.0, 1.0 - (height_range / max(float(settings["flat_slope_threshold_deg"]) * 2.0, 1.0)))))

    # Adaptive erosion: remove boundary artifact zone (nDSM drops sharply at polygon edges
    # creating artificial slopes of 50-80° that corrupt gradient-based analysis).
    # Use fewer erosion iterations for small buildings.
    min_interior = max(int(settings["min_valid_pixels"]), 10)
    interior = finite
    for erode_iters in (3, 2, 1):
        candidate = binary_erosion(finite, iterations=erode_iters)
        if int(np.sum(candidate)) >= min_interior:
            interior = candidate
            break

    row_idx, col_idx = np.where(interior)
    n_interior = len(row_idx)
    if n_interior < min_interior:
        raise ValueError(f"Too few interior pixels after erosion: {n_interior}")

    # Convert pixel indices to projected coordinates
    xs = float(transform.c) + (col_idx.astype(np.float64) + 0.5) * float(transform.a)
    ys = float(transform.f) + (row_idx.astype(np.float64) + 0.5) * float(transform.e)
    zs = array[row_idx, col_idx].astype(np.float64)

    ransac_threshold = 0.3
    min_inliers = max(10, int(settings["min_valid_pixels"]))
    planes = _extract_roof_planes(xs, ys, zs, max_planes=4, threshold=ransac_threshold, min_inliers=min_inliers)

    if not planes:
        raise ValueError("RANSAC plane fitting found no valid planes.")

    ridge_angle, confidence, dominant_aspect, plane_count = _ridge_from_planes(planes, n_interior)

    # Estimate mean slope from dominant plane
    p1 = sorted(planes, key=lambda p: p["inlier_count"], reverse=True)[0]
    mean_slope = float(math.degrees(math.atan(math.hypot(p1["a"], p1["b"]))))
    p75_slope = mean_slope  # conservative estimate; gradient-based p75 not meaningful for RANSAC

    total_explained = sum(p["inlier_count"] for p in planes)
    aspect_concentration = float(total_explained / max(n_interior, 1))
    aspect_pixel_count = int(planes[0]["inlier_count"]) if planes else 0

    return {
        "dominant_aspect_deg": dominant_aspect,
        "ridge_direction_deg": ridge_angle,
        "ridge_direction": _angle_label(ridge_angle),
        "mean_slope_deg": mean_slope,
        "p75_slope_deg": p75_slope,
        "height_p10": height_p10,
        "height_p50": height_p50,
        "height_p95": height_p95,
        "height_range_m": height_range,
        "roof_plane_count_estimate": plane_count,
        "aspect_confidence": confidence,
        "aspect_concentration": aspect_concentration,
        "aspect_pixel_count": aspect_pixel_count,
        "valid_pixel_count": valid_pixels,
        "flat_roof_likelihood": flat_roof_likelihood,
        "planes": planes,
    }


def _geometry_fallback_metrics(polygon: Polygon) -> dict[str, Any]:
    rectangle = _normalized_polygon(polygon.minimum_rotated_rectangle)
    coords = list(rectangle.exterior.coords)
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
    if not edges:
        raise ValueError("Cannot derive geometry fallback direction.")
    ridge_angle = float(max(edges, key=lambda item: item[0])[1] % 180.0)
    dominant_aspect = float((ridge_angle + 90.0) % 180.0)
    return {
        "dominant_aspect_deg": dominant_aspect,
        "ridge_direction_deg": ridge_angle,
        "ridge_direction": _angle_label(ridge_angle),
        "mean_slope_deg": 0.0,
        "p75_slope_deg": 0.0,
        "height_p10": 0.0,
        "height_p50": 0.0,
        "height_p95": 0.0,
        "height_range_m": 0.0,
        "roof_plane_count_estimate": 1,
        "aspect_confidence": 0.32,
        "aspect_concentration": 0.0,
        "aspect_pixel_count": 0,
        "valid_pixel_count": 0,
        "flat_roof_likelihood": 0.0,
        "source": "geometry_fallback",
    }


def _draw_polygon(draw: ImageDraw.ImageDraw, polygon: Polygon, transform: rasterio.Affine, color: tuple[int, int, int], width: int) -> None:
    coords = [rowcol(transform, x, y) for x, y in polygon.exterior.coords]
    points = [(int(col), int(row)) for row, col in coords]
    if len(points) >= 2:
        draw.line(points + [points[0]], fill=color, width=width)


def _draw_direction(
    draw: ImageDraw.ImageDraw,
    polygon: Polygon,
    transform: rasterio.Affine,
    angle_degrees: float,
    length_m: float,
    color: tuple[int, int, int],
    width: int,
) -> None:
    centroid = polygon.centroid
    angle = math.radians(angle_degrees)
    dx = math.cos(angle) * length_m / 2.0
    dy = math.sin(angle) * length_m / 2.0
    row1, col1 = rowcol(transform, centroid.x - dx, centroid.y - dy)
    row2, col2 = rowcol(transform, centroid.x + dx, centroid.y + dy)
    draw.line([(int(col1), int(row1)), (int(col2), int(row2))], fill=color, width=width)


def _write_preview(
    preview_path: Path,
    orthophoto_path: Path | None,
    rows: list[dict[str, Any]],
    geometries: list[Polygon],
    crs: Any,
    settings: dict[str, float | int | bool],
) -> None:
    ensure_directory(preview_path.parent)
    if orthophoto_path is None:
        Image.new("RGB", (512, 512), color=(20, 20, 20)).save(preview_path)
        return
    frame = gpd.GeoDataFrame(rows, geometry=geometries, crs=crs)
    with rasterio.open(orthophoto_path) as dataset:
        if frame.crs is not None and dataset.crs is not None and frame.crs != dataset.crs:
            frame = frame.to_crs(dataset.crs)
        min_x, min_y, max_x, max_y = frame.total_bounds
        window = from_bounds(min_x, min_y, max_x, max_y, transform=dataset.transform).round_offsets().round_lengths()
        if window.width <= 0 or window.height <= 0:
            Image.new("RGB", (512, 512), color=(20, 20, 20)).save(preview_path)
            return
        max_size = int(settings["preview_max_size_px"])
        scale = min(max_size / max(float(window.width), 1.0), max_size / max(float(window.height), 1.0), 1.0)
        out_width = max(1, int(round(window.width * scale)))
        out_height = max(1, int(round(window.height * scale)))
        band_count = min(dataset.count, 3)
        array = dataset.read(indexes=list(range(1, band_count + 1)), window=window, out_shape=(band_count, out_height, out_width), boundless=True, fill_value=0)
        if band_count == 1:
            rgb = np.repeat(array, 3, axis=0)
        else:
            rgb = array
        image = np.transpose(rgb[:3], (1, 2, 0))
        if image.dtype != np.uint8:
            p2 = float(np.percentile(image, 2.0))
            p98 = float(np.percentile(image, 98.0))
            image = np.clip((image - p2) / max(p98 - p2, 1.0) * 255.0, 0.0, 255.0).astype(np.uint8)
        preview_transform = dataset.window_transform(window) * rasterio.Affine.scale(float(window.width) / out_width, float(window.height) / out_height)
    canvas = Image.fromarray(image, mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(canvas)
    for row, geometry in zip(rows, frame.geometry):
        polygon = _normalized_polygon(geometry)
        quality = str(row["quality_flag"])
        outline_color = (255, 220, 0, 230) if quality in {"A", "B"} else (255, 120, 0, 230)
        _draw_polygon(draw, polygon, preview_transform, outline_color, 2)
        _draw_direction(draw, polygon, preview_transform, float(row["ridge_direction_deg"]), float(settings["preview_line_length_m"]), (255, 40, 40, 240), 3)
    canvas.convert("RGB").save(preview_path)


def run_roof_aspect_prior_stage(config: PipelineConfig, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    settings = _settings(config)
    source_path = _source_outline_path(config, paths)
    ndsm_path = _ndsm_path(config, paths)
    orthophoto_path = _orthophoto_path(config, paths)
    output_path = resolve_project_path(config, str(paths["roof_aspect_prior"]))
    json_path = resolve_project_path(config, str(paths["roof_aspect_prior_json"]))
    report_path = resolve_project_path(config, str(paths["roof_aspect_prior_report"]))
    preview_path = resolve_project_path(config, str(paths["roof_aspect_preview"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    for candidate in (output_path, json_path, report_path, preview_path):
        if candidate.exists():
            refuse_overwrite(candidate, overwrite)
    ensure_directory(output_path.parent)
    ensure_directory(json_path.parent)
    ensure_directory(report_path.parent)
    ensure_directory(preview_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("roof-aspect-prior", log_dir)

    source_frame = gpd.read_file(source_path)
    if source_frame.empty:
        raise ValueError(f"Building outline file is empty: {source_path}")
    rows: list[dict[str, Any]] = []
    geometries: list[Polygon] = []
    failed: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    with rasterio.open(ndsm_path) as ndsm_dataset:
        analysis_frame = source_frame
        if analysis_frame.crs is not None and ndsm_dataset.crs is not None and analysis_frame.crs != ndsm_dataset.crs:
            analysis_frame = analysis_frame.to_crs(ndsm_dataset.crs)
        for raw_row in analysis_frame.itertuples():
            object_id = str(getattr(raw_row, "object_id", getattr(raw_row, "building_id", "")))
            if not object_id:
                failed.append({"object_id": "", "error": "Missing object_id."})
                continue
            try:
                polygon = _normalized_polygon(raw_row.geometry)
                try:
                    metrics = _analyze_polygon(ndsm_dataset, polygon, settings)
                    source = "ndsm_aspect"
                except ValueError as analysis_error:
                    if not bool(settings["allow_geometry_fallback"]):
                        skipped.append({"object_id": object_id, "reason": str(analysis_error)})
                        continue
                    metrics = _geometry_fallback_metrics(polygon)
                    source = "geometry_fallback"
                quality_flag = _quality_flag(float(metrics["aspect_confidence"]), int(metrics["valid_pixel_count"]), float(metrics["height_range_m"]), settings)
                if source == "geometry_fallback":
                    quality_flag = "C"
                requires_manual_review = quality_flag in {"C", "D"} or float(metrics["flat_roof_likelihood"]) > 0.65 or source == "geometry_fallback"
                row = {
                    "building_id": object_id,
                    "object_id": object_id,
                    "dominant_aspect_deg": float(metrics["dominant_aspect_deg"]),
                    "ridge_direction_deg": float(metrics["ridge_direction_deg"]),
                    "ridge_direction": str(metrics["ridge_direction"]),
                    "mean_slope_deg": float(metrics["mean_slope_deg"]),
                    "p75_slope_deg": float(metrics["p75_slope_deg"]),
                    "height_p10": float(metrics["height_p10"]),
                    "height_p50": float(metrics["height_p50"]),
                    "height_p95": float(metrics["height_p95"]),
                    "height_range_m": float(metrics["height_range_m"]),
                    "roof_plane_count_estimate": int(metrics["roof_plane_count_estimate"]),
                    "aspect_confidence": float(metrics["aspect_confidence"]),
                    "aspect_concentration": float(metrics["aspect_concentration"]),
                    "aspect_pixel_count": int(metrics["aspect_pixel_count"]),
                    "valid_pixel_count": int(metrics["valid_pixel_count"]),
                    "flat_roof_likelihood": float(metrics["flat_roof_likelihood"]),
                    "quality_flag": quality_flag,
                    "requires_manual_review": bool(requires_manual_review),
                    "source": source,
                    "planes": metrics.get("planes", []),
                }
                rows.append(row)
                geometries.append(polygon)
                logger.info("Roof aspect prior estimated", extra={"object_id": object_id, "quality_flag": quality_flag})
            except (ValueError, OSError, AttributeError, TypeError) as error:
                failed.append({"object_id": object_id, "error": str(error)})

    if not rows:
        raise ValueError("No roof aspect priors were generated.")
    output_frame = gpd.GeoDataFrame(rows, geometry=geometries, crs=analysis_frame.crs)
    output_frame.to_file(output_path, driver="GPKG")
    _write_preview(preview_path, orthophoto_path, rows, geometries, output_frame.crs, settings)

    quality_counts = Counter(str(row["quality_flag"]) for row in rows)
    direction_counts = Counter(str(row["ridge_direction"]) for row in rows)
    source_counts = Counter(str(row["source"]) for row in rows)
    report = {
        "status": "success" if not failed else "partial",
        "source_outline_path": str(source_path),
        "ndsm_path": str(ndsm_path),
        "orthophoto_path": str(orthophoto_path) if orthophoto_path is not None else "",
        "roof_aspect_prior": str(output_path),
        "roof_aspect_prior_json": str(json_path),
        "roof_aspect_prior_report": str(report_path),
        "roof_aspect_preview": str(preview_path),
        "object_count": len(rows),
        "failed_count": len(failed),
        "skipped_outside_ndsm_count": len(skipped),
        "quality_flag_counts": dict(sorted(quality_counts.items())),
        "ridge_direction_counts": dict(sorted(direction_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "manual_review_count": int(sum(1 for row in rows if bool(row["requires_manual_review"]))),
        "skipped_outside_ndsm": skipped,
        "failed_objects": failed,
    }
    payload = {**report, "objects": rows}
    write_json(json_path, payload)
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "roof-aspect-prior",
        [str(source_path), str(ndsm_path)],
        [str(output_path), str(json_path), str(report_path), str(preview_path)],
        {"object_count": len(rows), "failed_count": len(failed)},
        [item["object_id"] for item in failed],
    )
    return report
