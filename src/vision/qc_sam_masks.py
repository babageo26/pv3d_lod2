from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import geometry_mask, shapes
from scipy.ndimage import binary_erosion, binary_fill_holes, label
from shapely.geometry import shape
from shapely.ops import unary_union

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.geometry_utils import mask_transform
from src.utils.io_utils import ensure_directory, read_json, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _object_metadata(item: dict[str, Any], tiles_dir: Path) -> dict[str, Any]:
    metadata_path = item.get("metadata_path")
    if metadata_path:
        return read_json(Path(str(metadata_path)))
    return read_json(tiles_dir / f"{item['tile_id']}.json")


def _largest_polygon_from_mask(mask: np.ndarray, transform: Any) -> Any:
    binary = (mask > 0).astype(np.uint8)
    geometries = [shape(geometry) for geometry, value in shapes(binary, mask=binary.astype(bool), transform=transform) if int(value) == 1]
    if not geometries:
        raise ValueError("Mask does not contain any positive pixels.")
    merged = unary_union(geometries)
    if merged.geom_type == "Polygon":
        return merged
    if merged.geom_type == "MultiPolygon":
        return max(list(merged.geoms), key=lambda item: item.area)
    if hasattr(merged, "geoms"):
        polygons = [item for item in merged.geoms if item.geom_type == "Polygon"]
        if polygons:
            return max(polygons, key=lambda item: item.area)
    raise ValueError("Unable to derive polygon from mask.")


def _mask_metrics(mask: np.ndarray) -> dict[str, float]:
    binary = mask > 0
    area_px = int(binary.sum())
    if area_px == 0:
        raise ValueError("Mask is empty.")
    ys, xs = np.where(binary)
    min_x = int(xs.min())
    max_x = int(xs.max()) + 1
    min_y = int(ys.min())
    max_y = int(ys.max()) + 1
    bbox_area = max(1, (max_x - min_x) * (max_y - min_y))
    mask_to_bbox_ratio = float(area_px / bbox_area)
    border = np.zeros_like(binary, dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    edge_touch_ratio = float(binary[border].sum() / area_px)
    structure = np.ones((3, 3), dtype=bool)
    _, component_count = label(binary, structure=structure)
    filled = binary_fill_holes(binary)
    holes = np.logical_and(filled, ~binary)
    _, hole_count = label(holes, structure=structure)
    hole_area_ratio = float(holes.sum() / area_px)
    eroded = binary_erosion(binary, structure=structure)
    perimeter_px = float(max(1, np.logical_and(binary, ~eroded).sum()))
    compactness = float((4.0 * np.pi * area_px) / (perimeter_px * perimeter_px))
    rectangularity = float(area_px / bbox_area)
    return {
        "mask_area_px": float(area_px),
        "bbox_area_px": float(bbox_area),
        "mask_to_bbox_ratio": mask_to_bbox_ratio,
        "edge_touch_ratio": edge_touch_ratio,
        "component_count": float(component_count),
        "hole_count": float(hole_count),
        "hole_area_ratio": hole_area_ratio,
        "compactness": compactness,
        "rectangularity": rectangularity,
    }


def _read_ndsm_stats(ndsm_path: Path, geometry: Any) -> dict[str, float] | None:
    import rasterio

    with rasterio.open(ndsm_path) as dataset:
        mask = geometry_mask([geometry], out_shape=(dataset.height, dataset.width), transform=dataset.transform, invert=True, all_touched=True)
        values = dataset.read(1, masked=False)[mask]
        valid = np.isfinite(values)
        if dataset.nodata is not None:
            valid &= values != dataset.nodata
        values = values[valid]
        if values.size == 0:
            return None
        return {"mean_nDSM": float(np.mean(values)), "max_nDSM": float(np.max(values))}


def _classify_qc(
    metrics: dict[str, float],
    sam_score: float,
    ndsm_stats: dict[str, float] | None,
    settings: dict[str, Any],
) -> tuple[str, str, str]:
    score_cfg = settings["sam_score"]
    area_cfg = settings["mask_area"]
    ratio_cfg = settings["mask_to_bbox_ratio"]
    edge_cfg = settings["edge_touch"]
    shape_cfg = settings["shape"]
    holes_cfg = settings["holes"]
    frag_cfg = settings["fragmentation"]
    ndsm_cfg = settings["ndsm_precheck"]
    reject_reasons: list[str] = []

    if sam_score < float(score_cfg["reject_below"]):
        return "D", "skip_polygonize", "low SAM score"
    if metrics["mask_area_px"] < float(area_cfg["min_area_px"]):
        return "D", "skip_polygonize", "mask too small"
    if metrics["mask_to_bbox_ratio"] < float(ratio_cfg["reject_below"]) or metrics["mask_to_bbox_ratio"] > float(ratio_cfg["reject_above"]):
        return "D", "skip_polygonize", "mask-to-bbox ratio out of range"
    if metrics["edge_touch_ratio"] > float(edge_cfg["reject_above"]):
        return "D", "skip_polygonize", "mask touches tile edge too much"
    if metrics["component_count"] > float(frag_cfg["reject_component_count_above"]):
        return "D", "skip_polygonize", "too fragmented"
    if metrics["compactness"] < float(shape_cfg["min_compactness_review"]):
        reject_reasons.append("low compactness")
    if metrics["rectangularity"] < float(shape_cfg["min_rectangularity_review"]):
        reject_reasons.append("low rectangularity")
    if metrics["hole_area_ratio"] > float(holes_cfg["max_hole_area_ratio_review"]):
        reject_reasons.append("large hole area")
    if ndsm_cfg.get("enabled", True) and ndsm_stats is not None:
        if ndsm_stats["mean_nDSM"] < float(ndsm_cfg["min_mean_ndsm_review"]):
            reject_reasons.append("low mean nDSM")
        if ndsm_stats["max_nDSM"] < float(ndsm_cfg["min_max_ndsm_review"]):
            reject_reasons.append("low max nDSM")

    if (
        sam_score >= float(score_cfg["accept_min"])
        and float(area_cfg["min_area_m2"]) <= metrics["mask_area_m2"] <= float(area_cfg["max_area_m2"])
        and float(ratio_cfg["accept_min"]) <= metrics["mask_to_bbox_ratio"] <= float(ratio_cfg["accept_max"])
        and metrics["edge_touch_ratio"] <= float(edge_cfg["max_edge_touch_ratio_accept"])
        and metrics["component_count"] <= float(frag_cfg["max_component_count_accept"])
        and metrics["compactness"] >= float(shape_cfg["min_compactness_accept"])
        and metrics["rectangularity"] >= float(shape_cfg["min_rectangularity_accept"])
        and metrics["hole_count"] <= float(holes_cfg["max_hole_count_accept"])
        and metrics["hole_area_ratio"] <= float(holes_cfg["max_hole_area_ratio_accept"])
    ):
        return "A", "polygonize", "clean mask"

    if (
        sam_score >= float(score_cfg["review_min"])
        and float(ratio_cfg["review_min"]) <= metrics["mask_to_bbox_ratio"] <= float(ratio_cfg["review_max"])
        and metrics["edge_touch_ratio"] <= float(edge_cfg["max_edge_touch_ratio_review"])
        and metrics["component_count"] <= float(frag_cfg["max_component_count_review"])
        and metrics["compactness"] >= float(shape_cfg["min_compactness_review"])
        and metrics["rectangularity"] >= float(shape_cfg["min_rectangularity_review"])
    ):
        return "B", "polygonize_with_review", "; ".join(reject_reasons) or "usable with review"

    if sam_score >= float(score_cfg["reject_below"]) and metrics["mask_to_bbox_ratio"] >= float(ratio_cfg["reject_below"]) and metrics["edge_touch_ratio"] <= float(edge_cfg["reject_above"]):
        return "C", "polygonize_with_review", "; ".join(reject_reasons) or "low confidence"

    return "D", "skip_polygonize", "; ".join(reject_reasons) or "below QC thresholds"


def run_sam_mask_qc_stage(config: PipelineConfig, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    sam_report_path = resolve_project_path(config, str(paths["sam_segmentation_report"]))
    tiles_dir = resolve_project_path(config, str(paths["tiles"]))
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
    qc_report_path = resolve_project_path(config, str(paths["sam_mask_qc_report"]))
    passed_path = resolve_project_path(config, str(paths["sam_mask_qc_passed"]))
    review_path = resolve_project_path(config, str(paths["sam_mask_qc_review"]))
    rejected_path = resolve_project_path(config, str(paths["sam_mask_qc_rejected"]))
    preview_path = resolve_project_path(config, str(paths["sam_mask_qc_preview"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))

    for path in (qc_report_path, passed_path, review_path, rejected_path, preview_path):
        if path.exists():
            refuse_overwrite(path, overwrite)
    ensure_directory(qc_report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("qc-sam-masks", log_dir)

    sam_report = read_json(sam_report_path)
    processed = sam_report.get("processed_objects")
    if not isinstance(processed, list) or not processed:
        raise ValueError(f"SAM report must contain processed_objects: {sam_report_path}")
    settings = get_required_mapping(config.values, "sam_mask_qc")

    passed_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    passed_geometries: list[Any] = []
    review_geometries: list[Any] = []
    rejected_geometries: list[Any] = []
    preview_rows: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}
    object_qc_map: dict[str, dict[str, Any]] = {}
    crs = None

    for item in processed:
        if not isinstance(item, dict):
            continue
        object_id = str(item["object_id"])
        tile_id = str(item["tile_id"])
        tile_metadata = _object_metadata(item, tiles_dir)
        crs = tile_metadata["crs"]
        mask_path = Path(str(item["sam_mask"]))
        mask = np.asarray(Image.open(mask_path).convert("L"))
        metrics = _mask_metrics(mask)
        transform = mask_transform(tile_metadata)
        polygon = _largest_polygon_from_mask(mask, transform)
        metrics["mask_area_m2"] = float(polygon.area)
        ndsm_stats = _read_ndsm_stats(ndsm_path, polygon)
        qc_status, polygonize_action, qc_reason = _classify_qc(metrics, float(item["sam_score"]), ndsm_stats, settings)
        status_counts[qc_status] = status_counts.get(qc_status, 0) + 1
        record = {
            "object_id": object_id,
            "tile_id": tile_id,
            "sam_mask": str(mask_path),
            "sam_score": float(item["sam_score"]),
            "qc_status": qc_status,
            "polygonize_action": polygonize_action,
            "qc_reason": qc_reason,
            "mask_area_px": metrics["mask_area_px"],
            "mask_area_m2": metrics["mask_area_m2"],
            "bbox_area_px": metrics["bbox_area_px"],
            "mask_to_bbox_ratio": metrics["mask_to_bbox_ratio"],
            "edge_touch_ratio": metrics["edge_touch_ratio"],
            "component_count": metrics["component_count"],
            "hole_count": metrics["hole_count"],
            "hole_area_ratio": metrics["hole_area_ratio"],
            "compactness": metrics["compactness"],
            "rectangularity": metrics["rectangularity"],
            "mean_nDSM": float(ndsm_stats["mean_nDSM"]) if ndsm_stats is not None else None,
            "max_nDSM": float(ndsm_stats["max_nDSM"]) if ndsm_stats is not None else None,
            "ndsm_available": ndsm_stats is not None,
            "bbox_1000": item["bbox_1000"],
        }
        object_qc_map[object_id] = record
        if qc_status == "A":
            passed_rows.append(record)
            passed_geometries.append(polygon)
        elif qc_status in {"B", "C"}:
            review_rows.append(record)
            review_geometries.append(polygon)
        else:
            rejected_rows.append(record)
            rejected_geometries.append(polygon)
        preview_rows.append(
            {
                "object_id": object_id,
                "qc_status": qc_status,
                "sam_score": float(item["sam_score"]),
                "image": _mask_overlay(
                    Image.open(str(tile_metadata["image_path"])).convert("RGB"),
                    mask,
                    f"{object_id} {qc_status}",
                    (0, 220, 255) if qc_status == "A" else (255, 200, 0) if qc_status == "B" else (255, 165, 0) if qc_status == "C" else (255, 80, 80),
                ),
            }
        )
        logger.info("QC SAM mask", extra={"object_id": object_id, "qc_status": qc_status})

    passed_frame = gpd.GeoDataFrame(passed_rows, geometry=passed_geometries, crs=crs)
    review_frame = gpd.GeoDataFrame(review_rows, geometry=review_geometries, crs=crs)
    rejected_frame = gpd.GeoDataFrame(rejected_rows, geometry=rejected_geometries, crs=crs)
    passed_frame.to_file(passed_path, driver="GeoJSON")
    review_frame.to_file(review_path, driver="GeoJSON")
    rejected_frame.to_file(rejected_path, driver="GeoJSON")
    _make_preview(preview_rows[: min(len(preview_rows), 16)], preview_path)

    report: dict[str, Any] = {
        "status": "success",
        "sam_mask_qc_report": str(qc_report_path),
        "sam_mask_qc_passed": str(passed_path),
        "sam_mask_qc_review": str(review_path),
        "sam_mask_qc_rejected": str(rejected_path),
        "sam_mask_qc_preview": str(preview_path),
        "mask_count": len(processed),
        "A": len(passed_rows),
        "B": int(sum(1 for row in review_rows if str(row["qc_status"]) == "B")),
        "C": int(sum(1 for row in review_rows if str(row["qc_status"]) == "C")),
        "D": len(rejected_rows),
        "rejected_count": len(rejected_rows),
        "review_count": len(review_rows),
        "records": list(object_qc_map.values()),
        "status_counts": status_counts,
    }
    write_json(qc_report_path, report)
    write_stage_metadata(metadata_dir, "qc-sam-masks", [str(sam_report_path), str(ndsm_path)], [str(qc_report_path), str(passed_path), str(review_path), str(rejected_path), str(preview_path)], {"accept_min": settings["sam_score"]["accept_min"]}, [])
    return report


def _mask_overlay(image: Image.Image, mask: np.ndarray, label_text: str, color: tuple[int, int, int]) -> Image.Image:
    base = image.convert("RGBA")
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    overlay[mask > 0] = np.array([color[0], color[1], color[2], 95], dtype=np.uint8)
    overlay_img = Image.fromarray(overlay, mode="RGBA")
    composed = Image.alpha_composite(base, overlay_img)
    draw = ImageDraw.Draw(composed)
    draw.text((8, 8), label_text, fill=(255, 255, 255, 255), font=ImageFont.load_default())
    return composed.convert("RGB")


def _make_preview(rows: list[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        raise ValueError("No QC rows available for preview.")
    thumb_size = 320
    label_height = 50
    columns = min(4, len(rows))
    row_count = (len(rows) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_size, row_count * (thumb_size + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, row in enumerate(rows):
        image = row["image"].copy()
        image.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        grid_row = index // columns
        grid_col = index % columns
        x = grid_col * thumb_size
        y = grid_row * (thumb_size + label_height)
        sheet.paste(image, (x, y))
        label = f"{row['object_id']} {row['qc_status']} score={row['sam_score']:.2f}"
        draw.text((x + 4, y + thumb_size + 10), label, fill=(0, 0, 0), font=font)
    ensure_directory(output_path.parent)
    sheet.save(output_path, quality=92)
