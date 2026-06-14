from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, read_json, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _flatten_detection_objects(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    raw_tiles = payload.get("tiles")
    if not isinstance(raw_tiles, list):
        raise ValueError("YOLO detection JSON must contain a tiles list.")
    for raw_tile in raw_tiles:
        if not isinstance(raw_tile, dict):
            raise ValueError("Each YOLO tile entry must be a JSON object.")
        tile_id = str(raw_tile["tile_id"])
        raw_objects = raw_tile.get("objects")
        if not isinstance(raw_objects, list):
            raise ValueError(f"YOLO tile must contain an objects list: {tile_id}")
        for raw_object in raw_objects:
            if not isinstance(raw_object, dict):
                raise ValueError(f"YOLO object must be a JSON object in tile: {tile_id}")
            object_id = str(raw_object["object_id"])
            item = dict(raw_object)
            item["tile_id"] = tile_id
            indexed[object_id] = item
    return indexed


def _bbox_1000_to_pixel(bbox_1000: list[int], width: int, height: int) -> tuple[int, int, int, int]:
    x1 = int(round(float(bbox_1000[0]) * width / 1000.0))
    y1 = int(round(float(bbox_1000[1]) * height / 1000.0))
    x2 = int(round(float(bbox_1000[2]) * width / 1000.0))
    y2 = int(round(float(bbox_1000[3]) * height / 1000.0))
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def _predict_sam_mask(predictor: Any, image: Image.Image, bbox_pixels: tuple[int, int, int, int]) -> tuple[np.ndarray, float]:
    image_array = np.asarray(image.convert("RGB"))
    predictor.set_image(image_array)
    box_prompt = np.array(bbox_pixels, dtype=np.float32)
    masks, scores, _ = predictor.predict(box=box_prompt, multimask_output=True)
    if len(masks) == 0:
        raise ValueError("SAM returned no masks for bbox prompt.")
    best_index = int(np.argmax(scores))
    return masks[best_index].astype(np.uint8) * 255, float(scores[best_index])


def _sam_model_available(checkpoint_path: Path | None) -> bool:
    if checkpoint_path is None or not checkpoint_path.exists():
        return False
    return importlib.util.find_spec("segment_anything") is not None and importlib.util.find_spec("torch") is not None


def _build_sam_predictor(model_type: str, checkpoint_path: Path, device: str) -> Any:
    from segment_anything import SamPredictor, sam_model_registry  # type: ignore

    if model_type not in sam_model_registry:
        raise ValueError(f"Unsupported SAM model_type: {model_type}. Expected one of: {sorted(sam_model_registry.keys())}")
    model = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
    model.to(device=device)
    return SamPredictor(model)


def run_sam_segmentation_stage(config: PipelineConfig, object_ids: list[str] | None, overwrite: bool, use_object_crops: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    sam_config = get_required_mapping(config.values, "sam")
    detection_path = resolve_project_path(config, str(paths["yolo_detection_results"]))
    tiles_dir = resolve_project_path(config, str(paths["tiles"]))
    sam_masks_dir = resolve_project_path(config, str(paths["sam_masks"]))
    report_path = resolve_project_path(config, str(paths["sam_segmentation_report"]))
    preview_path = resolve_project_path(config, str(paths["sam_mask_overlay_preview"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    if report_path.exists():
        refuse_overwrite(report_path, overwrite)
    if preview_path.exists():
        refuse_overwrite(preview_path, overwrite)
    for directory in (sam_masks_dir, report_path.parent, metadata_dir):
        ensure_directory(directory)
    logger = configure_stage_logger("sam-segment", log_dir)

    detection_payload = read_json(detection_path)
    indexed = _flatten_detection_objects(detection_payload)
    selected_ids = object_ids if object_ids else sorted(indexed.keys())
    if not selected_ids:
        raise ValueError("At least one object ID is required for SAM segmentation.")

    checkpoint_value = sam_config.get("checkpoint_path")
    checkpoint_path = None if checkpoint_value is None else resolve_project_path(config, str(checkpoint_value))
    sam_available = _sam_model_available(checkpoint_path)
    if checkpoint_path is None:
        raise FileNotFoundError("SAM checkpoint_path is not configured.")
    if not sam_available:
        raise RuntimeError(
            f"SAM is not ready. checkpoint_exists={checkpoint_path.exists()} "
            f"segment_anything_installed={importlib.util.find_spec('segment_anything') is not None} "
            f"torch_installed={importlib.util.find_spec('torch') is not None}"
        )
    predictor = _build_sam_predictor(str(sam_config["model_type"]), checkpoint_path, str(sam_config["device"]))

    processed: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    overlays: list[dict[str, Any]] = []

    for object_id in selected_ids:
        try:
            item = indexed[object_id]
            tile_metadata = read_json(tiles_dir / f"{item['tile_id']}.json")
            image = Image.open(str(tile_metadata["image_path"])).convert("RGB")
            bbox_pixels = _bbox_1000_to_pixel(item["bbox_1000"], image.width, image.height)
            mask, sam_score = _predict_sam_mask(predictor, image, bbox_pixels)
            mask_area_px = int(np.sum(mask > 0))
            if mask_area_px < int(sam_config["min_mask_area_px"]):
                raise ValueError(f"Mask area is too small for {object_id}: {mask_area_px}px")
            sam_mask_path = sam_masks_dir / f"{object_id}.png"
            if sam_mask_path.exists():
                refuse_overwrite(sam_mask_path, overwrite)
            Image.fromarray(mask, mode="L").save(sam_mask_path)
            overlays.append(
                {
                    "object_id": object_id,
                    "image": _draw_overlay(image, mask, bbox_pixels, object_id),
                    "mask_area_px": mask_area_px,
                }
            )
            processed.append(
                {
                    "object_id": object_id,
                    "tile_id": item["tile_id"],
                    "metadata_path": str(tiles_dir / f"{item['tile_id']}.json"),
                    "backend": "sam",
                    "sam_mask": str(sam_mask_path),
                    "mask_area_px": mask_area_px,
                    "sam_score": sam_score,
                    "bbox_1000": item["bbox_1000"],
                    "class_name": str(item.get("class", item.get("class_name", "building"))),
                    "status": "success",
                }
            )
            logger.info("Segmentation object completed", extra={"object_id": object_id, "mask_area_px": mask_area_px})
        except (FileNotFoundError, KeyError, ValueError, OSError) as error:
            failed.append({"object_id": object_id, "error": str(error)})

    if processed:
        _make_overlay_preview(overlays, preview_path)

    report: dict[str, Any] = {
        "status": "success" if not failed else "partial",
        "backend": "sam",
        "sam_model_available": sam_available,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "object_count_requested": len(selected_ids),
        "mask_success_count": len(processed),
        "mask_failed_count": len(failed),
        "processed_objects": processed,
        "failed_objects": failed,
        "outputs": {
            "sam_masks": str(sam_masks_dir),
            "overlay_preview": str(preview_path),
            "report": str(report_path),
        },
    }
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "sam-segment",
        [str(detection_path)],
        [str(report_path), str(preview_path), str(sam_masks_dir)],
        {"object_ids": selected_ids, "backend": "sam", "source_mode": "tile"},
        [],
    )
    return report


def _draw_overlay(image: Image.Image, mask: np.ndarray, bbox_pixels: tuple[int, int, int, int], object_id: str) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    overlay_array = np.asarray(overlay).copy()
    overlay_array[mask > 0] = np.array([0, 220, 255, 95], dtype=np.uint8)
    overlay = Image.fromarray(overlay_array, mode="RGBA")
    composed = Image.alpha_composite(base, overlay)
    draw = ImageDraw.Draw(composed)
    draw.rectangle(bbox_pixels, outline=(255, 230, 0, 255), width=5)
    draw.text((bbox_pixels[0] + 6, bbox_pixels[1] + 6), object_id, fill=(255, 230, 0, 255), font=ImageFont.load_default())
    return composed.convert("RGB")


def _make_overlay_preview(overlays: list[dict[str, Any]], output_path: Path) -> None:
    if not overlays:
        raise ValueError("No overlays available for preview.")
    thumb_size = 320
    label_height = 44
    columns = min(4, len(overlays))
    rows = (len(overlays) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_size, rows * (thumb_size + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, overlay in enumerate(overlays):
        image = overlay["image"].copy()
        image.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        row = index // columns
        column = index % columns
        x = column * thumb_size
        y = row * (thumb_size + label_height)
        sheet.paste(image, (x, y))
        label = f"{overlay['object_id']} area={overlay['mask_area_px']}"
        draw.text((x + 6, y + thumb_size + 8), label, fill=(0, 0, 0), font=font)
    ensure_directory(output_path.parent)
    sheet.save(output_path, quality=92)
