from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from shapely.geometry import LineString, Polygon, mapping
from shapely.validation import make_valid

try:
    import cv2
except Exception:
    cv2 = None

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.geometry_utils import as_polygon
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _settings(config: PipelineConfig) -> dict[str, Any]:
    raw_settings = config.values.get("roofline_extraction", {})
    if not isinstance(raw_settings, dict):
        raw_settings = {}
    target_roof_types = raw_settings.get("target_roof_types", ["gable", "hip", "shed", "complex"])
    if not isinstance(target_roof_types, list):
        raise ValueError("roofline_extraction.target_roof_types must be a list.")
    return {
        "crop_buffer_m": float(raw_settings.get("crop_buffer_m", 3.0)),
        "max_buildings": int(raw_settings.get("max_buildings", 0)),
        "process_all_validated_outlines": bool(raw_settings.get("process_all_validated_outlines", True)),
        "target_roof_types": {str(item).lower() for item in target_roof_types},
        "footprint_inner_buffer_px": int(raw_settings.get("footprint_inner_buffer_px", 50)),
        "min_line_length_m": float(raw_settings.get("min_line_length_m", 6.0)),
        "boundary_exclusion_px": int(raw_settings.get("boundary_exclusion_px", 50)),
        "angle_snap_degrees": float(raw_settings.get("angle_snap_degrees", 12.0)),
        "merge_angle_degrees": float(raw_settings.get("merge_angle_degrees", 8.0)),
        "merge_distance_m": float(raw_settings.get("merge_distance_m", 1.5)),
        "max_lines_per_building": int(raw_settings.get("max_lines_per_building", 6)),
        "min_confidence": float(raw_settings.get("min_confidence", 0.20)),
        "strong_confidence": float(raw_settings.get("strong_confidence", 0.65)),
        "weak_confidence": float(raw_settings.get("weak_confidence", 0.35)),
        "ndsm_support_buffer_px": int(raw_settings.get("ndsm_support_buffer_px", 5)),
        "ndsm_side_offset_px": int(raw_settings.get("ndsm_side_offset_px", 8)),
        "ndsm_prominence_m": float(raw_settings.get("ndsm_prominence_m", 0.7)),
        "ndsm_support_min_mean_m": float(raw_settings.get("ndsm_support_min_mean_m", 2.0)),
        "max_debug_previews": int(raw_settings.get("max_debug_previews", 147)),
        "canny_low": int(raw_settings.get("canny_low", 50)),
        "canny_high": int(raw_settings.get("canny_high", 150)),
        "hough_threshold": int(raw_settings.get("hough_threshold", 35)),
        "hough_min_line_length_px": int(raw_settings.get("hough_min_line_length_px", 35)),
        "hough_max_line_gap_px": int(raw_settings.get("hough_max_line_gap_px", 12)),
        "preview_max_size_px": int(raw_settings.get("preview_max_size_px", 4096)),
    }


def _source_path(config: PipelineConfig, paths: dict[str, Any]) -> Path:
    validated_path = resolve_project_path(config, str(paths["validated_building_outline"]))
    if validated_path.exists():
        return validated_path
    roof_prior_path = resolve_project_path(config, str(paths["roof_structure_prior"]))
    if roof_prior_path.exists():
        return roof_prior_path
    return resolve_project_path(config, str(paths["final_building_outline"]))


def _with_roof_prior_attributes(config: PipelineConfig, outlines: gpd.GeoDataFrame, paths: dict[str, Any]) -> gpd.GeoDataFrame:
    roof_prior_path = resolve_project_path(config, str(paths["roof_structure_prior"]))
    if not roof_prior_path.exists() or "object_id" not in outlines.columns:
        return outlines
    roof_prior = gpd.read_file(roof_prior_path)
    if "object_id" not in roof_prior.columns:
        return outlines
    columns = [column for column in ["object_id", "roof_type", "roof_type_confidence", "roof_complexity", "ridge_direction"] if column in roof_prior.columns]
    if len(columns) <= 1:
        return outlines
    merged = outlines.merge(roof_prior[columns], on="object_id", how="left", suffixes=("", "_prior"))
    if "roof_type_prior" in merged.columns:
        existing = merged["roof_type"].astype(str).str.lower() if "roof_type" in merged.columns else ""
        should_replace = (~merged["roof_type_prior"].isna()) & (existing.isin(["", "nan", "none", "unknown", "building"]) if hasattr(existing, "isin") else True)
        if "roof_type" not in merged.columns:
            merged["roof_type"] = merged["roof_type_prior"]
        else:
            merged.loc[should_replace, "roof_type"] = merged.loc[should_replace, "roof_type_prior"]
        merged = merged.drop(columns=["roof_type_prior"])
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=outlines.crs)


def _normalized_polygon(geometry: Any) -> Polygon:
    polygon = as_polygon(make_valid(geometry))
    if polygon.is_empty or polygon.area <= 0.0:
        raise ValueError("Building geometry is empty.")
    return polygon


def _window_for_polygon(dataset: rasterio.io.DatasetReader, polygon: Polygon, buffer_m: float) -> Window:
    min_x, min_y, max_x, max_y = polygon.buffer(buffer_m).bounds
    window = from_bounds(min_x, min_y, max_x, max_y, transform=dataset.transform)
    window = window.round_offsets().round_lengths()
    full_window = Window(0, 0, dataset.width, dataset.height)
    return window.intersection(full_window)


def _pixel_size_m(dataset: rasterio.io.DatasetReader) -> float:
    return float((abs(dataset.transform.a) + abs(dataset.transform.e)) / 2.0)


def _read_rgb_window(dataset: rasterio.io.DatasetReader, window: Window) -> np.ndarray:
    band_count = min(3, int(dataset.count))
    array = dataset.read(indexes=list(range(1, band_count + 1)), window=window, boundless=False)
    if array.size == 0:
        raise ValueError("Orthophoto crop is empty.")
    if array.shape[0] == 1:
        array = np.repeat(array, 3, axis=0)
    elif array.shape[0] == 2:
        array = np.concatenate([array, array[1:2, :, :]], axis=0)
    image = np.transpose(array[:3, :, :], (1, 2, 0))
    return np.clip(image, 0, 255).astype(np.uint8)


def _read_raster_window(dataset: rasterio.io.DatasetReader, window: Window) -> np.ndarray:
    array = dataset.read(1, window=window, boundless=False)
    if array.size == 0:
        raise ValueError("Raster crop is empty.")
    return np.asarray(array, dtype=np.float32)


def _line_angle(line: LineString) -> float:
    x1, y1 = line.coords[0]
    x2, y2 = line.coords[-1]
    return float(math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0)


def _polygon_axis_angles(polygon: Polygon) -> tuple[float, float]:
    rectangle = as_polygon(polygon.minimum_rotated_rectangle)
    coords = list(rectangle.exterior.coords)
    if len(coords) < 5:
        return 0.0, 90.0
    edges: list[tuple[float, float]] = []
    for index in range(len(coords) - 1):
        x1, y1 = coords[index]
        x2, y2 = coords[index + 1]
        length = float(math.hypot(x2 - x1, y2 - y1))
        angle = float(math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0)
        if length > 0.0:
            edges.append((length, angle))
    if not edges:
        return 0.0, 90.0
    dominant_angle = max(edges, key=lambda item: item[0])[1]
    return dominant_angle, (dominant_angle + 90.0) % 180.0


def _angle_difference(first: float, second: float) -> float:
    difference = abs((first % 180.0) - (second % 180.0))
    return float(min(difference, 180.0 - difference))


def _longest_line(geometry: Any) -> LineString | None:
    if geometry.is_empty:
        return None
    if geometry.geom_type == "LineString":
        return geometry
    if hasattr(geometry, "geoms"):
        lines = [item for item in geometry.geoms if item.geom_type == "LineString" and item.length > 0.0]
        if lines:
            return max(lines, key=lambda item: item.length)
    return None


def _pixel_line_to_map_line(transform: rasterio.Affine, values: np.ndarray) -> LineString:
    x1, y1, x2, y2 = [float(item) for item in values]
    start_x, start_y = transform * (x1, y1)
    end_x, end_y = transform * (x2, y2)
    return LineString([(start_x, start_y), (end_x, end_y)])


def _unit_normal(line: LineString) -> tuple[float, float]:
    x1, y1 = line.coords[0]
    x2, y2 = line.coords[-1]
    dx = float(x2 - x1)
    dy = float(y2 - y1)
    length = float(math.hypot(dx, dy))
    if length <= 0.0:
        return 0.0, 0.0
    return -dy / length, dx / length


def _shift_line(line: LineString, offset_m: float) -> LineString:
    nx, ny = _unit_normal(line)
    return LineString([(x + (nx * offset_m), y + (ny * offset_m)) for x, y in line.coords])


def _geometry_mean(values: np.ndarray, transform: rasterio.Affine, geometry: Any) -> float | None:
    mask = geometry_mask([mapping(geometry)], out_shape=(values.shape[0], values.shape[1]), transform=transform, invert=True, all_touched=True)
    masked = values[mask]
    valid = np.isfinite(masked)
    masked = masked[valid]
    if masked.size == 0:
        return None
    return float(np.mean(masked))


def _line_ndsm_support(
    line: LineString,
    ndsm_window: np.ndarray,
    window_transform: rasterio.Affine,
    buffer_px: int,
    side_offset_px: int,
) -> tuple[float | None, float | None, float | None]:
    pixel_size_m = float((abs(window_transform.a) + abs(window_transform.e)) / 2.0)
    center_width_m = max(1.0, float(buffer_px) * pixel_size_m)
    side_offset_m = max(center_width_m, float(side_offset_px) * pixel_size_m)
    center_strip = line.buffer(center_width_m / 2.0, cap_style=2, join_style=2)
    left_strip = _shift_line(line, side_offset_m).buffer(center_width_m / 2.0, cap_style=2, join_style=2)
    right_strip = _shift_line(line, -side_offset_m).buffer(center_width_m / 2.0, cap_style=2, join_style=2)
    center_mean = _geometry_mean(ndsm_window, window_transform, center_strip)
    left_mean = _geometry_mean(ndsm_window, window_transform, left_strip)
    right_mean = _geometry_mean(ndsm_window, window_transform, right_strip)
    return center_mean, left_mean, right_mean


def _line_ndsm_prominence(
    line: LineString,
    ndsm_window: np.ndarray,
    window_transform: rasterio.Affine,
    buffer_px: int,
    side_offset_px: int,
) -> float:
    center_mean, left_mean, right_mean = _line_ndsm_support(line, ndsm_window, window_transform, buffer_px, side_offset_px)
    if center_mean is None or left_mean is None or right_mean is None:
        return 0.0
    return float(center_mean - min(left_mean, right_mean))


def _detect_pixel_lines(image: np.ndarray, settings: dict[str, Any]) -> list[np.ndarray]:
    if cv2 is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lsd_lines = lsd.detect(gray)[0]
        if lsd_lines is not None and len(lsd_lines) > 0:
            return [line.reshape(4) for line in lsd_lines]
        edges = cv2.Canny(gray, int(settings["canny_low"]), int(settings["canny_high"]))
        hough_lines = cv2.HoughLinesP(
            edges,
            rho=1.0,
            theta=np.pi / 180.0,
            threshold=int(settings["hough_threshold"]),
            minLineLength=int(settings["hough_min_line_length_px"]),
            maxLineGap=int(settings["hough_max_line_gap_px"]),
        )
        if hough_lines is None:
            return []
        return [line.reshape(4) for line in hough_lines]

    if image.ndim == 3 and image.shape[2] >= 3:
        gray = (
            0.299 * image[:, :, 0].astype(np.float32)
            + 0.587 * image[:, :, 1].astype(np.float32)
            + 0.114 * image[:, :, 2].astype(np.float32)
        )
    else:
        gray = image.astype(np.float32)
    if gray.size == 0:
        return []
    max_value = float(np.max(gray))
    if max_value > 1.0:
        gray = gray / max_value
    grad_x = ndi.sobel(gray, axis=1)
    grad_y = ndi.sobel(gray, axis=0)
    gradient = np.hypot(grad_x, grad_y)
    finite_gradient = gradient[np.isfinite(gradient)]
    if finite_gradient.size == 0:
        return []
    percentile = float(np.clip(100.0 - float(settings["canny_low"]) / 4.0, 70.0, 98.0))
    threshold = float(np.percentile(finite_gradient, percentile))
    edges = gradient >= threshold
    edges = ndi.binary_dilation(edges, iterations=1)
    labeled, component_count = ndi.label(edges)
    if component_count == 0:
        return []
    min_component_size = max(12, int(settings["hough_min_line_length_px"] // 2))
    min_line_length = float(settings["hough_min_line_length_px"])
    lines: list[np.ndarray] = []
    for component_id in range(1, component_count + 1):
        component = labeled == component_id
        if int(np.count_nonzero(component)) < min_component_size:
            continue
        y_coords, x_coords = np.nonzero(component)
        points = np.column_stack((x_coords.astype(np.float32), y_coords.astype(np.float32)))
        centroid = np.mean(points, axis=0)
        centered = points - centroid
        covariance = centered.T @ centered
        if covariance.shape != (2, 2):
            continue
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if not np.isfinite(eigenvalues).all():
            continue
        direction = eigenvectors[:, int(np.argmax(eigenvalues))]
        projections = centered @ direction
        start_point = centroid + direction * float(np.min(projections))
        end_point = centroid + direction * float(np.max(projections))
        line_length = float(np.linalg.norm(end_point - start_point))
        if line_length < min_line_length:
            continue
        lines.append(np.asarray([start_point[0], start_point[1], end_point[0], end_point[1]], dtype=np.float32))
    return lines


def _inner_polygon(polygon: Polygon, buffer_m: float) -> Polygon:
    if buffer_m <= 0.0:
        return polygon
    buffered = polygon.buffer(-buffer_m)
    if buffered.is_empty:
        return polygon
    if hasattr(buffered, "geoms"):
        polygons = [item for item in buffered.geoms if item.geom_type == "Polygon" and item.area > 0.0]
        if not polygons:
            return polygon
        buffered = max(polygons, key=lambda item: item.area)
    candidate = as_polygon(buffered)
    if candidate.area < polygon.area * 0.20:
        return polygon
    return candidate


def _regularized_angle(angle: float, reference_angles: tuple[float, float], roof_type: str, tolerance: float) -> tuple[float, float]:
    candidate_angles = [reference_angles[0], reference_angles[1]]
    if roof_type == "hip":
        candidate_angles.extend([(reference_angles[0] + 45.0) % 180.0, (reference_angles[0] - 45.0) % 180.0])
    best_angle = min(candidate_angles, key=lambda item: _angle_difference(angle, item))
    difference = _angle_difference(angle, best_angle)
    if difference > tolerance:
        return angle, difference
    return best_angle, difference


def _line_confidence(line: LineString, polygon: Polygon, angle_difference: float, angle_tolerance: float) -> float:
    length_score = min(1.0, float(line.length) / max(math.sqrt(float(polygon.area)) * 0.45, 1e-6))
    center_distance = float(line.centroid.distance(polygon.centroid))
    extent = max(math.sqrt(float(polygon.area)), 1e-6)
    center_score = max(0.0, 1.0 - (center_distance / extent))
    angle_score = max(0.0, 1.0 - (angle_difference / max(angle_tolerance, 1e-6)))
    return float(max(0.0, min(1.0, (0.45 * length_score) + (0.35 * angle_score) + (0.20 * center_score))))


def _mask_non_building_pixels(image: np.ndarray, polygon: Polygon, transform: rasterio.Affine) -> np.ndarray:
    mask = geometry_mask([mapping(polygon)], out_shape=(image.shape[0], image.shape[1]), transform=transform, invert=True, all_touched=True)
    masked = image.copy()
    masked[~mask] = 0
    return masked


def _candidate_class(confidence: float, strong_confidence: float, weak_confidence: float) -> str:
    if confidence >= strong_confidence:
        return "strong_roofline_candidate"
    if confidence >= weak_confidence:
        return "medium_roofline_candidate"
    return "texture_noise"


def _ridge_support_class(center_mean: float | None, left_mean: float | None, right_mean: float | None, prominence_m: float, support_min_mean_m: float) -> tuple[str, float]:
    if center_mean is None or left_mean is None or right_mean is None:
        return "medium_roofline_candidate", 0.0
    side_reference = min(left_mean, right_mean)
    prominence = float(center_mean - side_reference)
    if prominence >= prominence_m and center_mean >= (support_min_mean_m * 0.50):
        return "strong_roofline_candidate", prominence
    if prominence >= (prominence_m * 0.25):
        return "medium_roofline_candidate", prominence
    if center_mean >= (support_min_mean_m * 0.25):
        return "medium_roofline_candidate", prominence
    return "texture_noise", prominence


def _filter_lines(
    pixel_lines: list[np.ndarray],
    transform: rasterio.Affine,
    polygon: Polygon,
    analysis_polygon: Polygon,
    roof_type: str,
    min_line_length_m: float,
    boundary_exclusion_m: float,
    angle_snap_degrees: float,
    strong_confidence: float,
    weak_confidence: float,
    ndsm_window: np.ndarray,
    ndsm_dataset: rasterio.io.DatasetReader,
    ndsm_support_buffer_px: int,
    ndsm_side_offset_px: int,
    ndsm_prominence_m: float,
    ndsm_support_min_mean_m: float,
) -> list[tuple[LineString, float, float, float, str, float]]:
    candidates: list[tuple[LineString, float, float, float, str, float]] = []
    reference_angles = _polygon_axis_angles(polygon)
    for pixel_line in pixel_lines:
        map_line = _pixel_line_to_map_line(transform, pixel_line)
        clipped = _longest_line(map_line.intersection(analysis_polygon))
        if clipped is None:
            continue
        if clipped.length < min_line_length_m:
            continue
        if clipped.distance(polygon.boundary) < boundary_exclusion_m:
            continue
        raw_angle = _line_angle(clipped)
        regularized_angle, angle_difference = _regularized_angle(raw_angle, reference_angles, roof_type, angle_snap_degrees)
        confidence = _line_confidence(clipped, polygon, angle_difference, angle_snap_degrees)
        candidate_class = _candidate_class(confidence, strong_confidence, weak_confidence)
        center_mean, left_mean, right_mean = _line_ndsm_support(
            clipped,
            ndsm_window,
            transform,
            ndsm_support_buffer_px,
            ndsm_side_offset_px,
        )
        ridge_class, prominence = _ridge_support_class(
            center_mean,
            left_mean,
            right_mean,
            ndsm_prominence_m,
            ndsm_support_min_mean_m,
        )
        if ridge_class == "texture_noise":
            candidate_class = "texture_noise"
        elif candidate_class == "texture_noise":
            candidate_class = ridge_class
        else:
            if ridge_class == "medium_roofline_candidate":
                candidate_class = "medium_roofline_candidate"
            elif ridge_class == "strong_roofline_candidate" and candidate_class != "strong_roofline_candidate":
                candidate_class = "medium_roofline_candidate"
        if angle_difference > angle_snap_degrees and ridge_class == "texture_noise":
            candidate_class = "texture_noise"
        candidates.append((clipped, raw_angle, regularized_angle, confidence, candidate_class, prominence))
    return candidates


def _deduplicate_lines(lines: list[tuple[LineString, float, float, float, str, float]], merge_angle_degrees: float, merge_distance_m: float, max_count: int, min_confidence: float) -> list[tuple[LineString, float, float, float, str, float]]:
    selected: list[tuple[LineString, float, float, float, str, float]] = []
    usable_lines = [item for item in lines if item[3] >= min_confidence and item[4] != "texture_noise"]
    for line, raw_angle, regularized_angle, confidence, candidate_class, prominence in sorted(usable_lines, key=lambda item: (item[3], item[5], item[0].length), reverse=True):
        angle = _line_angle(line)
        duplicate = False
        for existing, _, _, _, _, _ in selected:
            if _angle_difference(angle, _line_angle(existing)) <= merge_angle_degrees and line.distance(existing) <= merge_distance_m:
                duplicate = True
                break
        if not duplicate:
            selected.append((line, raw_angle, regularized_angle, confidence, candidate_class, prominence))
        if len(selected) >= max_count:
            break
    return selected


def _preview_image(
    orthophoto_path: Path,
    output_path: Path,
    outlines: gpd.GeoDataFrame,
    lines: gpd.GeoDataFrame,
    max_size_px: int,
) -> None:
    ensure_directory(output_path.parent)
    with rasterio.open(orthophoto_path) as dataset:
        scale = min(float(max_size_px) / float(max(dataset.width, dataset.height)), 1.0)
        out_width = max(1, int(round(dataset.width * scale)))
        out_height = max(1, int(round(dataset.height * scale)))
        array = dataset.read(out_shape=(dataset.count, out_height, out_width), out_dtype=np.uint8)
        if array.shape[0] == 1:
            array = np.repeat(array, 3, axis=0)
        elif array.shape[0] == 2:
            array = np.concatenate([array, array[1:2, :, :]], axis=0)
        image_array = np.transpose(array[:3, :, :], (1, 2, 0))
        image = Image.fromarray(image_array, mode="RGB")
        draw = ImageDraw.Draw(image, "RGBA")

        def to_pixel(x_value: float, y_value: float) -> tuple[int, int]:
            col, row = ~dataset.transform * (x_value, y_value)
            return int(round(col * scale)), int(round(row * scale))

        outline_frame = outlines
        line_frame = lines
        if outline_frame.crs != dataset.crs:
            outline_frame = outline_frame.to_crs(dataset.crs)
        if not line_frame.empty and line_frame.crs != dataset.crs:
            line_frame = line_frame.to_crs(dataset.crs)

        for geometry in outline_frame.geometry:
            polygon = _normalized_polygon(geometry)
            coords = [to_pixel(float(x_value), float(y_value)) for x_value, y_value in polygon.exterior.coords]
            draw.line(coords, fill=(255, 220, 0, 180), width=2)
        for row in line_frame.itertuples():
            coords = [to_pixel(float(x_value), float(y_value)) for x_value, y_value in row.geometry.coords]
            draw.line(coords, fill=(255, 0, 0, 230), width=3)
        draw.rectangle((8, 8, 450, 42), fill=(255, 255, 255, 210))
        draw.text((16, 16), "yellow=building outline red=roofline candidate", fill=(0, 0, 0), font=ImageFont.load_default())
        image.save(output_path, quality=92)


def _debug_preview(
    output_path: Path,
    image: np.ndarray,
    polygon: Polygon,
    transform: rasterio.Affine,
    candidate_lines: list[tuple[LineString, float, float, float, str, float]],
    selected_lines: list[tuple[LineString, float, float, float, str, float]],
    object_id: str,
) -> None:
    ensure_directory(output_path.parent)
    preview = Image.fromarray(image, mode="RGB")
    draw = ImageDraw.Draw(preview, "RGBA")

    def to_pixel(x_value: float, y_value: float) -> tuple[int, int]:
        col, row = ~transform * (x_value, y_value)
        return int(round(col)), int(round(row))

    outline_points = [to_pixel(float(x_value), float(y_value)) for x_value, y_value in polygon.exterior.coords]
    draw.line(outline_points, fill=(255, 230, 0, 220), width=3)
    selected_ids = {id(item[0]) for item in selected_lines}
    for line, _, _, confidence, candidate_class, prominence in candidate_lines:
        if id(line) in selected_ids:
            color = (255, 0, 0, 235)
            width = 4
        elif candidate_class == "strong_roofline_candidate":
            color = (0, 80, 255, 180)
            width = 3
        elif candidate_class == "medium_roofline_candidate":
            color = (0, 200, 255, 150)
            width = 2
        else:
            color = (160, 160, 160, 90)
            width = 1
        coords = [to_pixel(float(x_value), float(y_value)) for x_value, y_value in line.coords]
        draw.line(coords, fill=color, width=width)
        midpoint = line.interpolate(0.5, normalized=True)
        mx, my = to_pixel(float(midpoint.x), float(midpoint.y))
        if candidate_class != "texture_noise":
            draw.text((mx, my), f"{confidence:.2f}/{prominence:.1f}", fill=(255, 255, 255, 230), font=ImageFont.load_default())
    draw.rectangle((8, 8, 620, 42), fill=(0, 0, 0, 160))
    draw.text((16, 16), f"{object_id}: red=selected blue=strong cyan=medium gray=texture", fill=(255, 255, 255), font=ImageFont.load_default())
    preview.save(output_path, quality=92)


def run_extract_rooflines_stage(config: PipelineConfig, object_ids: list[str] | None, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    inputs = get_required_mapping(config.values, "inputs")
    settings = _settings(config)
    source_path = _source_path(config, paths)
    orthophoto_path = resolve_project_path(config, str(inputs["orthophoto"]))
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
    output_path = resolve_project_path(config, str(paths["roofline_candidates"]))
    all_candidates_path = resolve_project_path(config, str(paths["roofline_candidates_all"]))
    report_path = resolve_project_path(config, str(paths["roofline_extraction_report"]))
    review_path = resolve_project_path(config, str(paths["roofline_review"]))
    review_report_path = resolve_project_path(config, str(paths["roofline_review_report"]))
    preview_path = resolve_project_path(config, str(paths["roofline_preview"]))
    debug_dir = resolve_project_path(config, str(paths["roofline_debug_previews"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    for candidate in (output_path, all_candidates_path, report_path, review_path, review_report_path, preview_path):
        if candidate.exists():
            refuse_overwrite(candidate, overwrite)
    ensure_directory(output_path.parent)
    ensure_directory(report_path.parent)
    ensure_directory(review_path.parent)
    ensure_directory(preview_path.parent)
    ensure_directory(debug_dir)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("extract-rooflines", log_dir)

    outlines = gpd.read_file(source_path)
    if outlines.empty:
        raise ValueError(f"Source outline file is empty: {source_path}")
    outlines = _with_roof_prior_attributes(config, outlines, paths)
    if object_ids is not None:
        selected_ids = {str(item) for item in object_ids}
        outlines = outlines[outlines["object_id"].astype(str).isin(selected_ids)].copy()
    else:
        target_roof_types = settings["target_roof_types"]
        if not bool(settings["process_all_validated_outlines"]) and "roof_type" in outlines.columns:
            outlines = outlines[outlines["roof_type"].astype(str).str.lower().isin(target_roof_types)].copy()
        outlines = outlines.sort_values(by="area_m2", ascending=False) if "area_m2" in outlines.columns else outlines
        max_buildings = int(settings["max_buildings"])
        if max_buildings > 0:
            outlines = outlines.head(max_buildings).copy()
    if outlines.empty:
        raise ValueError("No building outlines selected for roofline extraction.")

    line_rows: list[dict[str, Any]] = []
    line_geometries: list[LineString] = []
    all_line_rows: list[dict[str, Any]] = []
    all_line_geometries: list[LineString] = []
    object_reports: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    review_geometries: list[Polygon] = []
    failed: list[dict[str, str]] = []
    skipped_count = 0
    skipped_empty_crop_count = 0

    processing_crs = outlines.crs
    with rasterio.open(orthophoto_path) as dataset, rasterio.open(ndsm_path) as ndsm_dataset:
        pixel_size_m = _pixel_size_m(dataset)
        footprint_inner_buffer_m = float(settings["footprint_inner_buffer_px"]) * pixel_size_m
        boundary_exclusion_m = float(settings["boundary_exclusion_px"]) * pixel_size_m
        if outlines.crs is not None and dataset.crs is not None and outlines.crs != dataset.crs:
            outlines_for_processing = outlines.to_crs(dataset.crs)
        else:
            outlines_for_processing = outlines
        processing_crs = outlines_for_processing.crs
        for raw_row in outlines_for_processing.itertuples():
            object_id = str(getattr(raw_row, "object_id", getattr(raw_row, "building_id", "")))
            roof_type = str(getattr(raw_row, "roof_type", "unknown")).lower()
            try:
                polygon = _normalized_polygon(raw_row.geometry)
                window = _window_for_polygon(dataset, polygon, float(settings["crop_buffer_m"]))
                if window.width <= 0 or window.height <= 0:
                    raise ValueError("Crop window is empty.")
                image = _read_rgb_window(dataset, window)
                ndsm_window = _read_raster_window(ndsm_dataset, window)
                transform = dataset.window_transform(window)
                masked_image = _mask_non_building_pixels(image, polygon, transform)
                pixel_lines = _detect_pixel_lines(masked_image, settings)
                analysis_polygon = _inner_polygon(polygon, footprint_inner_buffer_m)
                filtered = _filter_lines(
                    pixel_lines,
                    transform,
                    polygon,
                    analysis_polygon,
                    roof_type,
                    float(settings["min_line_length_m"]),
                    boundary_exclusion_m,
                    float(settings["angle_snap_degrees"]),
                    float(settings["strong_confidence"]),
                    float(settings["weak_confidence"]),
                    ndsm_window,
                    transform,
                    int(settings["ndsm_support_buffer_px"]),
                    int(settings["ndsm_side_offset_px"]),
                    float(settings["ndsm_prominence_m"]),
                    float(settings["ndsm_support_min_mean_m"]),
                )
                selected = _deduplicate_lines(
                    filtered,
                    float(settings["merge_angle_degrees"]),
                    float(settings["merge_distance_m"]),
                    int(settings["max_lines_per_building"]),
                    float(settings["min_confidence"]),
                )
                if not selected:
                    skipped_count += 1
                for candidate_index, (line, raw_angle, regularized_angle, confidence, candidate_class, prominence) in enumerate(filtered, start=1):
                    all_line_rows.append(
                        {
                            "roofline_id": f"{object_id}_candidate_{candidate_index:04d}",
                            "building_id": object_id,
                            "object_id": object_id,
                            "roof_type": roof_type,
                            "length_m": float(line.length),
                            "angle_deg": raw_angle,
                            "regularized_angle_deg": regularized_angle,
                            "confidence": confidence,
                            "candidate_class": candidate_class,
                            "selected": bool(any(id(line) == id(item[0]) for item in selected)),
                            "ndsm_prominence_m": prominence,
                            "source": "orthophoto_line_detection",
                        }
                    )
                    all_line_geometries.append(line)
                for line_index, (line, raw_angle, regularized_angle, confidence, candidate_class, prominence) in enumerate(selected, start=1):
                    line_rows.append(
                        {
                            "roofline_id": f"{object_id}_roofline_{line_index:03d}",
                            "building_id": object_id,
                            "object_id": object_id,
                            "roof_type": roof_type,
                            "length_m": float(line.length),
                            "angle_deg": raw_angle,
                            "regularized_angle_deg": regularized_angle,
                            "confidence": confidence,
                            "candidate_class": candidate_class,
                            "ndsm_prominence_m": prominence,
                            "source": "orthophoto_line_detection",
                        }
                    )
                    line_geometries.append(line)
                if len(object_reports) < int(settings["max_debug_previews"]):
                    _debug_preview(debug_dir / f"{object_id}.jpg", image, polygon, transform, filtered, selected, object_id)
                needs_manual_review = len(selected) == 0
                review_reason_parts: list[str] = []
                if needs_manual_review:
                    review_reason_parts.append("no_selected_rooflines")
                if int(sum(1 for item in filtered if item[4] == "strong_roofline_candidate")) > 0:
                    review_reason_parts.append("strong_candidates_unresolved")
                elif int(sum(1 for item in filtered if item[4] == "medium_roofline_candidate")) > 0:
                    review_reason_parts.append("medium_candidates_unresolved")
                elif len(pixel_lines) > 0:
                    review_reason_parts.append("raw_lines_filtered_out")
                review_priority = "high" if int(sum(1 for item in filtered if item[4] == "strong_roofline_candidate")) > 0 else "medium" if int(sum(1 for item in filtered if item[4] == "medium_roofline_candidate")) > 0 else "low"
                if needs_manual_review:
                    review_rows.append(
                        {
                            "review_id": f"{object_id}_roofline_review",
                            "building_id": object_id,
                            "object_id": object_id,
                            "roof_type": roof_type,
                            "pixel_line_count": int(len(pixel_lines)),
                            "filtered_line_count": int(len(filtered)),
                            "selected_line_count": int(len(selected)),
                            "texture_noise_count": int(sum(1 for item in filtered if item[4] == "texture_noise")),
                            "medium_candidate_count": int(sum(1 for item in filtered if item[4] == "medium_roofline_candidate")),
                            "strong_candidate_count": int(sum(1 for item in filtered if item[4] == "strong_roofline_candidate")),
                            "review_priority": review_priority,
                            "review_reason": "; ".join(review_reason_parts) or "no selected rooflines",
                        }
                    )
                    review_geometries.append(polygon)
                object_reports.append(
                    {
                        "object_id": object_id,
                        "roof_type": roof_type,
                        "pixel_line_count": int(len(pixel_lines)),
                        "filtered_line_count": int(len(filtered)),
                        "selected_line_count": int(len(selected)),
                        "texture_noise_count": int(sum(1 for item in filtered if item[4] == "texture_noise")),
                        "medium_candidate_count": int(sum(1 for item in filtered if item[4] == "medium_roofline_candidate")),
                        "strong_candidate_count": int(sum(1 for item in filtered if item[4] == "strong_roofline_candidate")),
                        "inner_buffer_m": footprint_inner_buffer_m,
                        "boundary_exclusion_m": boundary_exclusion_m,
                    }
                )
                logger.info("Rooflines extracted", extra={"object_id": object_id, "selected_line_count": len(selected)})
            except (ValueError, OSError, AttributeError, TypeError) as error:
                error_message = str(error)
                if "Raster crop is empty" in error_message or "Orthophoto crop is empty" in error_message:
                    skipped_empty_crop_count += 1
                    continue
                failed.append({"object_id": object_id, "error": error_message})

    if line_rows:
        line_frame = gpd.GeoDataFrame(line_rows, geometry=line_geometries, crs=processing_crs)
        if line_frame.crs != outlines.crs:
            line_frame = line_frame.to_crs(outlines.crs)
    else:
        line_frame = gpd.GeoDataFrame(line_rows, geometry=[], crs=outlines.crs)
    line_frame.to_file(output_path, driver="GPKG")
    if all_line_rows:
        all_line_frame = gpd.GeoDataFrame(all_line_rows, geometry=all_line_geometries, crs=processing_crs)
        if all_line_frame.crs != outlines.crs:
            all_line_frame = all_line_frame.to_crs(outlines.crs)
    else:
        all_line_frame = gpd.GeoDataFrame(all_line_rows, geometry=[], crs=outlines.crs)
    all_line_frame.to_file(all_candidates_path, driver="GPKG")
    if review_rows:
        review_frame = gpd.GeoDataFrame(review_rows, geometry=review_geometries, crs=processing_crs)
        if review_frame.crs != outlines.crs:
            review_frame = review_frame.to_crs(outlines.crs)
    else:
        review_frame = gpd.GeoDataFrame(review_rows, geometry=[], crs=outlines.crs)
    review_frame.to_file(review_path, driver="GPKG")
    _preview_image(orthophoto_path, preview_path, outlines, line_frame, int(settings["preview_max_size_px"]))

    roof_type_counts = Counter(str(row["roof_type"]) for row in line_rows)
    report_settings = dict(settings)
    report_settings["target_roof_types"] = sorted(str(item) for item in settings["target_roof_types"])
    report: dict[str, Any] = {
        "status": "success" if not failed else "partial",
        "source_outline_path": str(source_path),
        "orthophoto": str(orthophoto_path),
        "roofline_candidates": str(output_path),
        "roofline_candidates_all": str(all_candidates_path),
        "roofline_extraction_report": str(report_path),
        "roofline_review": str(review_path),
        "roofline_review_report": str(review_report_path),
        "roofline_preview": str(preview_path),
        "roofline_debug_previews": str(debug_dir),
        "selected_building_count": int(len(outlines)),
        "building_without_roofline_count": int(skipped_count),
        "skipped_empty_crop_count": int(skipped_empty_crop_count),
        "roofline_count": int(len(line_rows)),
        "all_candidate_count": int(len(all_line_rows)),
        "manual_review_count": int(len(review_rows)),
        "roofline_count_by_roof_type": dict(sorted(roof_type_counts.items())),
        "settings": report_settings,
        "objects": object_reports,
        "failed_count": int(len(failed)),
        "failed_objects": failed,
        "review_objects": review_rows,
    }
    write_json(report_path, report)
    write_json(
        review_report_path,
        {
            "status": report["status"],
            "roofline_review": str(review_path),
            "roofline_extraction_report": str(report_path),
            "manual_review_count": int(len(review_rows)),
            "review_objects": review_rows,
        },
    )
    write_stage_metadata(
        metadata_dir,
        "extract-rooflines",
        [str(source_path), str(orthophoto_path)],
        [str(output_path), str(all_candidates_path), str(report_path), str(review_path), str(review_report_path), str(preview_path)],
        {"selected_building_count": int(len(outlines))},
        [],
    )
    return report
