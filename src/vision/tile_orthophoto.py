from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def run_orthophoto_tiling_stage(config: PipelineConfig, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    inputs = get_required_mapping(config.values, "inputs")
    settings = get_required_mapping(config.values, "tiling")
    ortho_aoi_path = resolve_project_path(config, str(paths["orthophoto_aoi"]))
    ortho_raw_path = resolve_project_path(config, str(inputs["orthophoto"]))
    ortho_path = ortho_aoi_path if ortho_aoi_path.exists() else ortho_raw_path
    tiles_dir = resolve_project_path(config, str(paths["tiles"]))
    report_path = resolve_project_path(config, str(paths["tiling_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    if report_path.exists():
        refuse_overwrite(report_path, overwrite)
    ensure_directory(tiles_dir)
    ensure_directory(report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("tile-orthophoto", log_dir)

    tile_size = int(settings["tile_size_px"])
    overlap = int(settings["overlap_px"])
    step = max(1, tile_size - overlap)
    tile_count = 0
    tiles: list[dict[str, Any]] = []
    with rasterio.open(ortho_path) as src:
        width = src.width
        height = src.height
        crs = str(src.crs) if src.crs else "unknown"
        for top in range(0, height, step):
            for left in range(0, width, step):
                window = rasterio.windows.Window(left, top, min(tile_size, width - left), min(tile_size, height - top))
                data = src.read(window=window)
                if data.size == 0:
                    continue
                tile_count += 1
                tile_id = f"tile_{tile_count:04d}"
                image_path = tiles_dir / f"{tile_id}.png"
                meta_path = tiles_dir / f"{tile_id}.json"
                arr = np.moveaxis(data[:3], 0, -1)
                Image.fromarray(arr.astype(np.uint8), mode="RGB").save(image_path)
                bounds = rasterio.windows.bounds(window, src.transform)
                metadata = {
                    "tile_id": tile_id,
                    "image_path": str(image_path),
                    "metadata_path": str(meta_path),
                    "width": int(arr.shape[1]),
                    "height": int(arr.shape[0]),
                    "bounds": [float(value) for value in bounds],
                    "crs": crs,
                    "source_orthophoto": str(ortho_path),
                }
                write_json(meta_path, metadata)
                tiles.append(metadata)
                logger.info("Tile written", extra={"tile_id": tile_id})

    report = {
        "status": "success",
        "tiles_dir": str(tiles_dir),
        "tile_count": tile_count,
        "tile_size_px": tile_size,
        "overlap_px": overlap,
        "source_orthophoto": str(ortho_path),
        "tiles": tiles,
    }
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "tile-orthophoto",
        [str(ortho_path)],
        [str(report_path), str(tiles_dir)],
        {"tile_size_px": tile_size, "overlap_px": overlap},
        [],
    )
    return report
