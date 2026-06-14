from __future__ import annotations

from pathlib import Path
from typing import Any

import rasterio
from PIL import Image, ImageDraw

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def run_prepare_aoi_overview_stage(config: PipelineConfig, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    settings = get_required_mapping(config.values, "aoi_overview")
    ortho_path = resolve_project_path(config, str(paths["orthophoto_aoi"]))
    overview_path = resolve_project_path(config, str(paths["orthophoto_aoi_overview"]))
    metadata_path = resolve_project_path(config, str(paths["orthophoto_aoi_overview_metadata"]))
    report_path = resolve_project_path(config, str(paths["aoi_overview_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    if report_path.exists():
        refuse_overwrite(report_path, overwrite)
    ensure_directory(overview_path.parent)
    ensure_directory(metadata_path.parent)
    ensure_directory(report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("prepare-aoi-overview", log_dir)

    with rasterio.open(ortho_path) as src:
        scale = max(1, int(max(src.width, src.height) / int(settings["max_size_px"])))
        data = src.read(
            out_shape=(src.count, src.height // scale, src.width // scale),
            resampling=rasterio.enums.Resampling.bilinear,
        )
        arr = data[:3].transpose(1, 2, 0)
        image = Image.fromarray(arr.astype("uint8"), mode="RGB")
        image.save(overview_path)
        metadata = {
            "image_path": str(overview_path),
            "width": image.width,
            "height": image.height,
            "bounds": [float(v) for v in src.bounds],
            "crs": str(src.crs) if src.crs else "unknown",
            "source_orthophoto": str(ortho_path),
        }
    write_json(metadata_path, metadata)
    report = {
        "status": "success",
        "orthophoto_aoi_overview": str(overview_path),
        "orthophoto_aoi_overview_metadata": str(metadata_path),
        "aoi_overview_report": str(report_path),
        "source_orthophoto": str(ortho_path),
    }
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "prepare-aoi-overview",
        [str(ortho_path)],
        [str(overview_path), str(metadata_path), str(report_path)],
        {"max_size_px": int(settings["max_size_px"])},
        [],
    )
    logger.info("AOI overview prepared", extra={"path": str(overview_path)})
    return report

