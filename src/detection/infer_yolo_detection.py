from __future__ import annotations

import base64
import json
import os
from urllib import parse, request
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import box

from src.detection.utils import require_ultralytics
from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, read_json, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _require_roboflow_api_key(env_name: str) -> str:
    api_key = os.environ.get(env_name)
    if not api_key:
        raise ValueError(f"Missing Roboflow API key environment variable: {env_name}")
    return api_key.strip()

def _normalize_bbox_xyxy(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> list[int]:
    xmin = max(0, min(1000, int(round(x1 * 1000.0 / width))))
    ymin = max(0, min(1000, int(round(y1 * 1000.0 / height))))
    xmax = max(0, min(1000, int(round(x2 * 1000.0 / width))))
    ymax = max(0, min(1000, int(round(y2 * 1000.0 / height))))
    return [xmin, ymin, xmax, ymax]


def _bbox_to_geometry(metadata: dict[str, Any], bbox_1000: list[int]) -> Any:
    min_x, min_y, max_x, max_y = [float(value) for value in metadata["bounds"]]
    width = max_x - min_x
    height = max_y - min_y
    left = min_x + (float(bbox_1000[0]) / 1000.0) * width
    right = min_x + (float(bbox_1000[2]) / 1000.0) * width
    top = max_y - (float(bbox_1000[1]) / 1000.0) * height
    bottom = max_y - (float(bbox_1000[3]) / 1000.0) * height
    return box(left, bottom, right, top)


def _bbox_iou(first: list[float], second: list[float]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection_width = max(0.0, right - left)
    intersection_height = max(0.0, bottom - top)
    intersection_area = intersection_width * intersection_height
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union_area = first_area + second_area - intersection_area
    if union_area <= 0.0:
        return 0.0
    return float(intersection_area / union_area)


def _non_max_suppression(candidates: list[dict[str, Any]], iou_threshold: float) -> list[dict[str, Any]]:
    ordered = sorted(candidates, key=lambda item: float(item["detection"]["confidence"]), reverse=True)
    selected: list[dict[str, Any]] = []
    for candidate in ordered:
        candidate_bbox = [float(value) for value in candidate["bbox_full_pixels"]]
        overlaps_existing = any(_bbox_iou(candidate_bbox, [float(value) for value in kept["bbox_full_pixels"]]) > iou_threshold for kept in selected)
        if not overlaps_existing:
            selected.append(candidate)
    return selected


def _box_area(bbox: list[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _intersection_area(first: list[float], second: list[float]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    return max(0.0, right - left) * max(0.0, bottom - top)


def _axis_overlap_ratio(first_min: float, first_max: float, second_min: float, second_max: float) -> float:
    overlap = max(0.0, min(first_max, second_max) - max(first_min, second_min))
    smaller_span = max(1.0, min(first_max - first_min, second_max - second_min))
    return float(overlap / smaller_span)


def _axis_gap(first_min: float, first_max: float, second_min: float, second_max: float) -> float:
    if first_max < second_min:
        return float(second_min - first_max)
    if second_max < first_min:
        return float(first_min - second_max)
    return 0.0


def _should_merge_full_bboxes(
    first: list[float],
    second: list[float],
    iou_threshold: float,
    contained_overlap_threshold: float,
    axis_overlap_threshold: float,
    gap_px: float,
) -> bool:
    intersection = _intersection_area(first, second)
    smaller_area = max(1.0, min(_box_area(first), _box_area(second)))
    if _bbox_iou(first, second) >= iou_threshold:
        return True
    if intersection / smaller_area >= contained_overlap_threshold:
        return True
    if gap_px < 0.0:
        return False
    x_overlap = _axis_overlap_ratio(first[0], first[2], second[0], second[2])
    y_overlap = _axis_overlap_ratio(first[1], first[3], second[1], second[3])
    x_gap = _axis_gap(first[0], first[2], second[0], second[2])
    y_gap = _axis_gap(first[1], first[3], second[1], second[3])
    return (x_overlap >= axis_overlap_threshold and y_gap <= gap_px) or (y_overlap >= axis_overlap_threshold and x_gap <= gap_px)


def _merge_full_bbox_clusters(
    candidates: list[dict[str, Any]],
    iou_threshold: float,
    contained_overlap_threshold: float,
    axis_overlap_threshold: float,
    gap_px: float,
) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    ordered = sorted(candidates, key=lambda item: float(item["detection"]["confidence"]), reverse=True)
    for candidate in ordered:
        candidate_bbox = [float(value) for value in candidate["bbox_full_pixels"]]
        matching_indexes = [
            index
            for index, cluster in enumerate(clusters)
            if _should_merge_full_bboxes(
                candidate_bbox,
                [float(value) for value in cluster["bbox_full_pixels"]],
                iou_threshold,
                contained_overlap_threshold,
                axis_overlap_threshold,
                gap_px,
            )
        ]
        if not matching_indexes:
            clusters.append(
                {
                    "items": [candidate],
                    "bbox_full_pixels": candidate_bbox,
                    "confidence": float(candidate["detection"]["confidence"]),
                    "representative": candidate,
                }
            )
            continue

        target = clusters[matching_indexes[0]]
        target["items"].append(candidate)
        target["bbox_full_pixels"] = [
            min(float(target["bbox_full_pixels"][0]), candidate_bbox[0]),
            min(float(target["bbox_full_pixels"][1]), candidate_bbox[1]),
            max(float(target["bbox_full_pixels"][2]), candidate_bbox[2]),
            max(float(target["bbox_full_pixels"][3]), candidate_bbox[3]),
        ]
        if float(candidate["detection"]["confidence"]) > float(target["confidence"]):
            target["confidence"] = float(candidate["detection"]["confidence"])
            target["representative"] = candidate

        for extra_index in reversed(matching_indexes[1:]):
            extra = clusters.pop(extra_index)
            target["items"].extend(extra["items"])
            extra_bbox = [float(value) for value in extra["bbox_full_pixels"]]
            target["bbox_full_pixels"] = [
                min(float(target["bbox_full_pixels"][0]), extra_bbox[0]),
                min(float(target["bbox_full_pixels"][1]), extra_bbox[1]),
                max(float(target["bbox_full_pixels"][2]), extra_bbox[2]),
                max(float(target["bbox_full_pixels"][3]), extra_bbox[3]),
            ]
            if float(extra["confidence"]) > float(target["confidence"]):
                target["confidence"] = float(extra["confidence"])
                target["representative"] = extra["representative"]
    return sorted(clusters, key=lambda item: float(item["confidence"]), reverse=True)


def _clamp_bbox(bbox: list[float], width: int, height: int) -> list[int]:
    x1 = max(0, min(width - 1, int(round(bbox[0]))))
    y1 = max(0, min(height - 1, int(round(bbox[1]))))
    x2 = max(x1 + 1, min(width, int(round(bbox[2]))))
    y2 = max(y1 + 1, min(height, int(round(bbox[3]))))
    return [x1, y1, x2, y2]


def _expand_bbox(bbox: list[float], padding_px: int, width: int, height: int) -> list[int]:
    return _clamp_bbox([bbox[0] - padding_px, bbox[1] - padding_px, bbox[2] + padding_px, bbox[3] + padding_px], width, height)


def _bbox_1000_from_crop_bbox(bbox_full_pixels: list[int], crop_window: list[int]) -> list[int]:
    left, top, width, height = crop_window
    return _normalize_bbox_xyxy(
        float(bbox_full_pixels[0] - left),
        float(bbox_full_pixels[1] - top),
        float(bbox_full_pixels[2] - left),
        float(bbox_full_pixels[3] - top),
        width,
        height,
    )


def _infer_with_roboflow_api(
    image_path: Path,
    api_url: str,
    model_id: str,
    api_key: str,
    confidence: float,
    overlap: float,
    output_format: str,
) -> dict[str, Any]:
    payload = base64.b64encode(image_path.read_bytes())
    params = parse.urlencode(
        {
            "api_key": api_key,
            "confidence": str(int(round(confidence))),
            "overlap": str(int(round(overlap))),
            "format": output_format,
        }
    )
    url = f"{api_url.rstrip('/')}/{model_id}?{params}"
    req = request.Request(url, data=payload, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    req.add_header("Accept", "application/json")
    req.add_header("User-Agent", "Mozilla/5.0")
    with request.urlopen(req, timeout=120) as response:
        body = response.read().decode("utf-8")
    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise ValueError(f"Roboflow API response must be a JSON object: {image_path}")
    return parsed


def _build_full_orthophoto_image(raw_orthophoto_path: Path, output_path: Path) -> dict[str, Any]:
    with rasterio.open(raw_orthophoto_path) as dataset:
        rgb = dataset.read(indexes=[1, 2, 3])
        preview = Image.fromarray(np.moveaxis(rgb, 0, -1), mode="RGB")
        ensure_directory(output_path.parent)
        preview.save(output_path, quality=95)
        return {
            "image_path": str(output_path),
            "width": int(dataset.width),
            "height": int(dataset.height),
            "bounds": [float(value) for value in dataset.bounds],
            "crs": str(dataset.crs) if dataset.crs else "unknown",
            "source_orthophoto": str(raw_orthophoto_path),
        }


def _roboflow_prediction_to_detection(prediction: dict[str, Any], tile_id: str, index: int) -> dict[str, Any]:
    if not {"x", "y", "width", "height"}.issubset(prediction.keys()):
        raise ValueError(f"Roboflow prediction missing bbox fields: {prediction}")
    confidence = float(prediction.get("confidence", 0.0))
    source_class = str(prediction.get("class", "building"))
    x_center = float(prediction["x"])
    y_center = float(prediction["y"])
    width = float(prediction["width"])
    height = float(prediction["height"])
    x1 = x_center - (width / 2.0)
    y1 = y_center - (height / 2.0)
    x2 = x_center + (width / 2.0)
    y2 = y_center + (height / 2.0)
    return {
        "object_id": f"{tile_id}_obj_{index:03d}",
        "class": "building",
        "source_class": source_class,
        "confidence": confidence,
        "bbox_xyxy": [x1, y1, x2, y2],
        "bbox_1000": [],
        "tile_id": tile_id,
        "manual_review": confidence < 0.5,
        "reason": "Roboflow hosted inference",
        "roboflow_prediction": prediction,
    }


def _draw_bbox_preview(items: list[dict[str, Any]], output_path: Path) -> None:
    if not items:
        raise ValueError("No detections available for preview.")
    thumb_size = 320
    label_height = 44
    columns = min(4, len(items))
    rows = (len(items) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_size, rows * (thumb_size + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, item in enumerate(items):
        image = Image.open(item["image_path"]).convert("RGB")
        original_width, original_height = image.size
        image.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        scale_x = image.width / max(1, original_width)
        scale_y = image.height / max(1, original_height)
        bbox_pixels = item["bbox_pixels"]
        scaled_bbox = [
            int(round(bbox_pixels[0] * scale_x)),
            int(round(bbox_pixels[1] * scale_y)),
            int(round(bbox_pixels[2] * scale_x)),
            int(round(bbox_pixels[3] * scale_y)),
        ]
        tile_draw = ImageDraw.Draw(image)
        tile_draw.rectangle(scaled_bbox, outline=(255, 230, 0), width=4)
        tile_draw.text((scaled_bbox[0] + 4, scaled_bbox[1] + 4), item["object_id"], fill=(255, 230, 0), font=font)
        row = index // columns
        column = index % columns
        x = column * thumb_size
        y = row * (thumb_size + label_height)
        sheet.paste(image, (x, y))
        draw.text((x + 6, y + thumb_size + 8), f"{item['tile_id']} {item['object_id']}", fill=(0, 0, 0), font=font)
    ensure_directory(output_path.parent)
    sheet.save(output_path, quality=92)


def _draw_full_orthophoto_preview(
    orthophoto_path: Path,
    detections: list[dict[str, Any]],
    output_path: Path,
    max_dim: int,
) -> None:
    with rasterio.open(orthophoto_path) as dataset:
        scale = min(max_dim / dataset.width, max_dim / dataset.height, 1.0)
        out_width = max(1, int(round(dataset.width * scale)))
        out_height = max(1, int(round(dataset.height * scale)))
        data = dataset.read(out_shape=(dataset.count, out_height, out_width), resampling=rasterio.enums.Resampling.bilinear)
        rgb = data[:3] if dataset.count >= 3 else data.repeat(3, axis=0)
        preview = Image.fromarray(np.moveaxis(rgb.astype(np.uint8), 0, -1), mode="RGB")
        draw = ImageDraw.Draw(preview)
        font = ImageFont.load_default()
        x_scale = out_width / float(dataset.width)
        y_scale = out_height / float(dataset.height)
        for detection in detections:
            bbox = detection.get("bbox_full_pixels", detection["bbox_pixels"])
            x1 = int(round(float(bbox[0]) * x_scale))
            y1 = int(round(float(bbox[1]) * y_scale))
            x2 = int(round(float(bbox[2]) * x_scale))
            y2 = int(round(float(bbox[3]) * y_scale))
            draw.rectangle([x1, y1, x2, y2], outline=(255, 80, 0), width=3)
            label = detection["object_id"]
            if "confidence" in detection:
                label = f"{label} {float(detection['confidence']):.2f}"
            draw.text((x1 + 4, y1 + 4), label, fill=(255, 80, 0), font=font)
        ensure_directory(output_path.parent)
        preview.save(output_path, quality=92)


def _write_slice_image(
    dataset: Any,
    window: Window,
    image_path: Path,
) -> Image.Image:
    data = dataset.read(indexes=[1, 2, 3], window=window)
    arr = np.moveaxis(data, 0, -1).astype(np.uint8)
    image = Image.fromarray(arr, mode="RGB")
    ensure_directory(image_path.parent)
    image.save(image_path)
    return image


def _write_window_image(dataset: Any, window: Window, image_path: Path) -> Image.Image:
    data = dataset.read(indexes=[1, 2, 3], window=window)
    arr = np.moveaxis(data, 0, -1).astype(np.uint8)
    image = Image.fromarray(arr, mode="RGB")
    ensure_directory(image_path.parent)
    image.save(image_path)
    return image


def _build_slice_metadata(
    dataset: Any,
    window: Window,
    tile_id: str,
    image_path: Path,
    metadata_path: Path,
    source_orthophoto: Path,
) -> dict[str, Any]:
    bounds = rasterio.windows.bounds(window, dataset.transform)
    return {
        "tile_id": tile_id,
        "image_path": str(image_path),
        "metadata_path": str(metadata_path),
        "width": int(window.width),
        "height": int(window.height),
        "bounds": [float(value) for value in bounds],
        "crs": str(dataset.crs) if dataset.crs else "unknown",
        "source_orthophoto": str(source_orthophoto),
        "pixel_window": [int(window.col_off), int(window.row_off), int(window.width), int(window.height)],
    }


def _build_window_metadata(
    dataset: Any,
    window: Window,
    tile_id: str,
    image_path: Path,
    metadata_path: Path,
    source_orthophoto: Path,
) -> dict[str, Any]:
    return _build_slice_metadata(dataset, window, tile_id, image_path, metadata_path, source_orthophoto)


def _window_starts(total_size: int, window_size: int, step: int) -> list[int]:
    if total_size <= window_size:
        return [0]
    starts = list(range(0, total_size - window_size + 1, step))
    final_start = total_size - window_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def run_infer_yolo_detection_stage(
    config: PipelineConfig,
    overwrite: bool,
    tile_ids: list[str] | None = None,
    full_orthophoto: bool = False,
    sliced_full_orthophoto: bool = False,
) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    yolo_cfg = get_required_mapping(config.values, "yolo")
    sliced_cfg = get_required_mapping(config.values, "sliced_inference")
    tiles_dir = resolve_project_path(config, str(paths["tiles"]))
    base_tiles_dir = config.project_root / "data" / "interim" / "tiles"
    raw_orthophoto_path = resolve_project_path(config, str(config.values["inputs"]["orthophoto"]))
    output_json_path = resolve_project_path(config, str(paths["yolo_detection_results"]))
    output_gpkg_path = resolve_project_path(config, str(paths["yolo_detection_bbox"]))
    preview_path = resolve_project_path(config, str(paths["yolo_detection_preview"]))
    report_path = resolve_project_path(config, str(paths["yolo_inference_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))

    if full_orthophoto and sliced_full_orthophoto:
        raise ValueError("Choose only one inference mode: --full-orthophoto or --sliced-full-orthophoto.")

    for path in (output_json_path, output_gpkg_path, preview_path, report_path):
        if path.exists():
            refuse_overwrite(path, overwrite)
    ensure_directory(output_json_path.parent)
    ensure_directory(output_gpkg_path.parent)
    ensure_directory(report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("infer-yolo-detection", log_dir)

    project_root = resolve_project_path(config, str(yolo_cfg["project"]))
    inference_backend = str(yolo_cfg.get("inference_backend", "local")).lower()
    inference_model_value = yolo_cfg.get("inference_model")
    best_weights = resolve_project_path(config, str(inference_model_value)) if inference_model_value else project_root / str(yolo_cfg["name"]) / "weights" / "best.pt"
    if inference_backend == "local" and not best_weights.exists():
        raise FileNotFoundError(f"Trained YOLO weights not found: {best_weights}")

    model = None
    if inference_backend == "local":
        YOLO = require_ultralytics()
        model = YOLO(str(best_weights))
    elif inference_backend == "roboflow":
        api_url = str(yolo_cfg.get("roboflow_api_url", "https://detect.roboflow.com"))
        model_id_value = yolo_cfg.get("roboflow_model_id")
        api_key_env = str(yolo_cfg.get("roboflow_api_key_env", "ROBOFLOW_API_KEY"))
        if not model_id_value:
            raise ValueError("Missing yolo.roboflow_model_id in config.")
        model_id = str(model_id_value)
        api_key = _require_roboflow_api_key(api_key_env)
    else:
        raise ValueError(f"Unsupported yolo.inference_backend: {inference_backend}")

    tile_source_dir = tiles_dir
    tile_paths: list[Path] = []
    full_orthophoto_image_path: Path | None = None
    full_orthophoto_metadata: dict[str, Any] | None = None
    if sliced_full_orthophoto:
        ensure_directory(tiles_dir)
        window_size = int(sliced_cfg["window_size_px"])
        overlap = int(sliced_cfg["overlap_px"])
        if overlap >= window_size:
            raise ValueError(f"sliced_inference.overlap_px must be smaller than window_size_px: {overlap} >= {window_size}")
        step = max(1, window_size - overlap)
        with rasterio.open(raw_orthophoto_path) as dataset:
            slice_index = 0
            for top in _window_starts(int(dataset.height), window_size, step):
                for left in _window_starts(int(dataset.width), window_size, step):
                    window_width = min(window_size, int(dataset.width) - left)
                    window_height = min(window_size, int(dataset.height) - top)
                    window = Window(left, top, window_width, window_height)
                    slice_index += 1
                    tile_id = f"slice_{slice_index:06d}"
                    image_path = tiles_dir / f"{tile_id}.png"
                    metadata_path = tiles_dir / f"{tile_id}.json"
                    if image_path.exists():
                        refuse_overwrite(image_path, overwrite)
                    if metadata_path.exists():
                        refuse_overwrite(metadata_path, overwrite)
                    _write_slice_image(dataset, window, image_path)
                    metadata = _build_slice_metadata(dataset, window, tile_id, image_path, metadata_path, raw_orthophoto_path)
                    write_json(metadata_path, metadata)
                    tile_paths.append(image_path)
    elif full_orthophoto:
        full_orthophoto_image_path = output_gpkg_path.parent / "full_orthophoto_input.jpg"
        full_orthophoto_metadata = _build_full_orthophoto_image(raw_orthophoto_path, full_orthophoto_image_path)
        tile_paths = [full_orthophoto_image_path]
    else:
        tile_paths = sorted(tile_source_dir.glob("tile_*.png"))
        if not tile_paths and base_tiles_dir != tile_source_dir:
            tile_source_dir = base_tiles_dir
            tile_paths = sorted(tile_source_dir.glob("tile_*.png"))
        if not tile_paths:
            raise ValueError(f"No tile PNG files found in: {tiles_dir}")
        if tile_ids:
            selected = {tile_id for tile_id in tile_ids}
            tile_paths = [path for path in tile_paths if path.stem in selected]
            if not tile_paths:
                raise ValueError(f"No matching tile PNG files found for requested tile IDs: {tile_ids}")

    tiles_payload: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    geometries: list[Any] = []
    preview_samples: list[dict[str, Any]] = []
    candidate_items: list[dict[str, Any]] = []
    for tile_path in tile_paths:
        tile_id = "orthophoto_full" if full_orthophoto else tile_path.stem
        if full_orthophoto:
            assert full_orthophoto_metadata is not None
            tile_metadata = dict(full_orthophoto_metadata)
            tile_metadata["tile_id"] = tile_id
            tile_metadata["metadata_path"] = str(output_gpkg_path.parent / "full_orthophoto_metadata.json")
            with Path(tile_metadata["metadata_path"]).open("w", encoding="utf-8") as handle:
                json.dump(tile_metadata, handle, indent=2)
        else:
            tile_metadata = read_json(tile_source_dir / f"{tile_id}.json")
        if inference_backend == "local":
            assert model is not None
            results = model.predict(
                source=str(tile_path),
                conf=float(yolo_cfg["conf"]),
                iou=float(yolo_cfg["iou"]),
                imgsz=int(yolo_cfg["imgsz"]),
                verbose=False,
            )
            boxes = results[0].boxes
            raw_predictions: list[dict[str, Any]] = []
            if boxes is not None and len(boxes) > 0:
                for box_item in boxes:
                    xyxy = [float(value) for value in box_item.xyxy[0].tolist()]
                    raw_predictions.append(
                        {
                            "x": (xyxy[0] + xyxy[2]) / 2.0,
                            "y": (xyxy[1] + xyxy[3]) / 2.0,
                            "width": xyxy[2] - xyxy[0],
                            "height": xyxy[3] - xyxy[1],
                            "confidence": float(box_item.conf[0].item()),
                            "class": "building",
                            "xyxy": xyxy,
                        }
                    )
        else:
            raw_response = _infer_with_roboflow_api(
                tile_path,
                api_url=api_url,
                model_id=model_id,
                api_key=api_key,
                confidence=float(yolo_cfg.get("roboflow_confidence", 40)),
                overlap=float(yolo_cfg.get("roboflow_overlap", 30)),
                output_format=str(yolo_cfg.get("roboflow_format", "json")),
            )
            raw_predictions = []
            predictions = raw_response.get("predictions")
            if not isinstance(predictions, list):
                raise ValueError(f"Roboflow response missing predictions list for tile: {tile_id}")
            for prediction in predictions:
                if not isinstance(prediction, dict):
                    raise ValueError(f"Roboflow prediction must be an object: {prediction}")
                raw_predictions.append(prediction)
        tile = Image.open(tile_path).convert("RGB")
        detections: list[dict[str, Any]] = []
        if raw_predictions:
            for index, prediction in enumerate(raw_predictions, start=1):
                detection = _roboflow_prediction_to_detection(prediction, tile_id, index)
                bbox_xyxy = [float(value) for value in detection["bbox_xyxy"]]
                bbox_pixels = [int(round(value)) for value in bbox_xyxy]
                bbox_1000 = _normalize_bbox_xyxy(*bbox_xyxy, tile.width, tile.height)
                detection["bbox_1000"] = bbox_1000
                pixel_window = tile_metadata.get("pixel_window", [0, 0, tile.width, tile.height])
                bbox_full_pixels = [
                    int(round(float(pixel_window[0]) + bbox_pixels[0])),
                    int(round(float(pixel_window[1]) + bbox_pixels[1])),
                    int(round(float(pixel_window[0]) + bbox_pixels[2])),
                    int(round(float(pixel_window[1]) + bbox_pixels[3])),
                ]
                candidate_items.append(
                    {
                        "tile_id": tile_id,
                        "tile_metadata": tile_metadata,
                        "tile_path": tile_path,
                        "detection": detection,
                        "bbox_pixels": bbox_pixels,
                        "bbox_full_pixels": bbox_full_pixels,
                    }
                )
                if not sliced_full_orthophoto:
                    detections.append(detection)
                    frame_rows.append(
                        {
                            "tile_id": tile_id,
                            "object_id": detection["object_id"],
                            "class_name": str(detection["class"]),
                            "confidence": float(detection["confidence"]),
                            "bbox_1000": bbox_1000,
                            "image_path": str(tile_path),
                        }
                    )
                    geometries.append(_bbox_to_geometry(tile_metadata, bbox_1000))
                    preview_samples.append(
                        {
                            "tile_id": tile_id,
                            "object_id": detection["object_id"],
                            "confidence": float(detection["confidence"]),
                            "bbox_pixels": bbox_pixels,
                            "bbox_full_pixels": bbox_full_pixels,
                            "image_path": str(tile_path),
                        }
                    )
        tiles_payload.append({"tile_id": tile_id, "objects": detections})
        logger.info("YOLO tile inference completed", extra={"tile_id": tile_id, "object_count": len(detections)})

    if sliced_full_orthophoto:
        selected_candidates = _merge_full_bbox_clusters(
            candidate_items,
            float(sliced_cfg["merge_iou"]),
            float(sliced_cfg.get("contained_overlap_ratio", 0.65)),
            float(sliced_cfg.get("axis_overlap_ratio", 0.65)),
            float(sliced_cfg.get("merge_gap_px", 24)),
        )
        max_detections = int(sliced_cfg["max_detections"])
        if max_detections > 0:
            selected_candidates = selected_candidates[:max_detections]
        tiles_by_id: dict[str, list[dict[str, Any]]] = {}
        crop_padding_px = int(sliced_cfg.get("crop_padding_px", 96))
        with rasterio.open(raw_orthophoto_path) as dataset:
            for new_index, candidate in enumerate(selected_candidates, start=1):
                merged_tile_id = f"merged_{new_index:04d}"
                merged_bbox = _clamp_bbox([float(value) for value in candidate["bbox_full_pixels"]], int(dataset.width), int(dataset.height))
                crop_bbox = _expand_bbox([float(value) for value in merged_bbox], crop_padding_px, int(dataset.width), int(dataset.height))
                crop_window = Window(crop_bbox[0], crop_bbox[1], crop_bbox[2] - crop_bbox[0], crop_bbox[3] - crop_bbox[1])
                crop_image_path = tiles_dir / f"{merged_tile_id}.png"
                crop_metadata_path = tiles_dir / f"{merged_tile_id}.json"
                if crop_image_path.exists():
                    refuse_overwrite(crop_image_path, overwrite)
                if crop_metadata_path.exists():
                    refuse_overwrite(crop_metadata_path, overwrite)
                _write_window_image(dataset, crop_window, crop_image_path)
                crop_metadata = _build_window_metadata(dataset, crop_window, merged_tile_id, crop_image_path, crop_metadata_path, raw_orthophoto_path)
                write_json(crop_metadata_path, crop_metadata)

                representative = candidate["representative"]
                detection = dict(representative["detection"])
                detection["object_id"] = f"building_{new_index:04d}"
                detection["tile_id"] = merged_tile_id
                detection["bbox_full_pixels"] = merged_bbox
                detection["bbox_1000"] = _bbox_1000_from_crop_bbox(
                    merged_bbox,
                    [int(crop_window.col_off), int(crop_window.row_off), int(crop_window.width), int(crop_window.height)],
                )
                detection["merged_source_count"] = len(candidate["items"])
                detection["merged_source_tile_ids"] = sorted({str(item["tile_id"]) for item in candidate["items"]})
                detection["reason"] = "Merged sliced full-orthophoto detection"
                tiles_by_id[merged_tile_id] = [detection]
                frame_rows.append(
                    {
                        "tile_id": merged_tile_id,
                        "object_id": str(detection["object_id"]),
                        "class_name": str(detection["class"]),
                        "confidence": float(detection["confidence"]),
                        "bbox_1000": detection["bbox_1000"],
                        "image_path": str(crop_image_path),
                        "merged_source_count": len(candidate["items"]),
                    }
                )
                geometries.append(_bbox_to_geometry(crop_metadata, detection["bbox_1000"]))
                preview_samples.append(
                    {
                        "tile_id": merged_tile_id,
                        "object_id": str(detection["object_id"]),
                        "confidence": float(detection["confidence"]),
                        "bbox_pixels": [
                            merged_bbox[0] - int(crop_window.col_off),
                            merged_bbox[1] - int(crop_window.row_off),
                            merged_bbox[2] - int(crop_window.col_off),
                            merged_bbox[3] - int(crop_window.row_off),
                        ],
                        "bbox_full_pixels": merged_bbox,
                        "image_path": str(crop_image_path),
                    }
                )
        tiles_payload = [{"tile_id": tile_id, "objects": objects} for tile_id, objects in tiles_by_id.items()]

    if not any(tile["objects"] for tile in tiles_payload):
        raise ValueError("YOLO inference produced no detections.")

    if sliced_full_orthophoto and not frame_rows:
        raise ValueError("Sliced full-orthophoto inference produced no detections after merging.")

    detection_json = {
        "status": "success",
        "backend": inference_backend,
        "source_mode": "sliced_full_orthophoto" if sliced_full_orthophoto else "full_orthophoto" if full_orthophoto else "tiles",
        "model": str(best_weights) if inference_backend == "local" else str(yolo_cfg.get("roboflow_model_id")),
        "tiles": tiles_payload,
    }
    with output_json_path.open("w", encoding="utf-8") as handle:
        json.dump(detection_json, handle, indent=2)

    if full_orthophoto:
        assert full_orthophoto_metadata is not None
        crs_value = full_orthophoto_metadata["crs"]
    else:
        crs_value = read_json(tile_source_dir / f"{tile_paths[0].stem}.json")["crs"]
    detection_frame = gpd.GeoDataFrame(frame_rows, geometry=geometries, crs=crs_value)
    detection_frame.to_file(output_gpkg_path, driver="GPKG")

    preview_count = min(12, len(preview_samples))
    if preview_count > 0:
        if full_orthophoto and full_orthophoto_image_path is not None or sliced_full_orthophoto:
            _draw_full_orthophoto_preview(raw_orthophoto_path, preview_samples, preview_path, int(sliced_cfg["preview_max_size_px"]))
        else:
            _draw_bbox_preview(preview_samples[:preview_count], preview_path)

    report = {
        "status": "success",
        "backend": inference_backend,
        "source_mode": "sliced_full_orthophoto" if sliced_full_orthophoto else "full_orthophoto" if full_orthophoto else "tiles",
        "model": str(best_weights) if inference_backend == "local" else str(yolo_cfg.get("roboflow_model_id")),
        "tile_count": len(tile_paths),
        "object_count": len(frame_rows),
        "detection_json": str(output_json_path),
        "detection_bbox": str(output_gpkg_path),
        "detection_preview": str(preview_path),
        "report": str(report_path),
    }
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "infer-yolo-detection",
        [str(raw_orthophoto_path)] if full_orthophoto or sliced_full_orthophoto else [str(best_weights), str(tile_source_dir)],
        [str(output_json_path), str(output_gpkg_path), str(preview_path), str(report_path)],
        {
            "backend": inference_backend,
            "source_mode": "sliced_full_orthophoto" if sliced_full_orthophoto else "full_orthophoto" if full_orthophoto else "tiles",
            "conf": float(yolo_cfg["conf"]),
            "iou": float(yolo_cfg["iou"]),
            "imgsz": int(yolo_cfg["imgsz"]),
        },
        [],
    )
    return report
