from __future__ import annotations

from pathlib import Path
from typing import Any

import laspy
import numpy as np
import rasterio
from rasterio.transform import from_bounds

from src.terrain.generate_dsm import update_dsm_cell
from src.terrain.generate_dtm import update_dtm_cell
from src.terrain.generate_ndsm import build_ndsm
from src.terrain.ground_filter import classify_ground_points
from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _write_raster(path: Path, array: np.ndarray, transform: Any, crs: Any) -> None:
    ensure_directory(path.parent)
    meta = {
        "driver": "GTiff",
        "height": array.shape[0],
        "width": array.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": -9999.0,
    }
    out = np.where(np.isnan(array), -9999.0, array).astype(np.float32)
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(out, 1)


def run_terrain_stage(config: PipelineConfig, overwrite: bool) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")
    terrain = get_required_mapping(config.values, "terrain")
    las_path = resolve_project_path(config, str(paths["las_aoi"]))
    ortho_path = resolve_project_path(config, str(paths["orthophoto_aoi"]))
    dtm_path = resolve_project_path(config, str(paths["dtm"]))
    dsm_path = resolve_project_path(config, str(paths["dsm"]))
    ndsm_path = resolve_project_path(config, str(paths["ndsm"]))
    report_path = resolve_project_path(config, str(paths["terrain_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))
    for output_path in (dtm_path, dsm_path, ndsm_path, report_path):
        if output_path.exists():
            refuse_overwrite(output_path, overwrite)
    ensure_directory(report_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("terrain", log_dir)

    las = laspy.read(las_path)
    xs = np.asarray(las.x, dtype=np.float64)
    ys = np.asarray(las.y, dtype=np.float64)
    zs = np.asarray(las.z, dtype=np.float64)
    with rasterio.open(ortho_path) as ortho:
        crs = ortho.crs
        min_x, min_y, max_x, max_y = ortho.bounds
    resolution_m = float(terrain["raster_resolution_m"])
    width = int(np.ceil((max_x - min_x) / resolution_m))
    height = int(np.ceil((max_y - min_y) / resolution_m))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid terrain raster dimensions: width={width}, height={height}")
    transform = from_bounds(min_x, min_y, max_x, max_y, width, height)
    dsm = np.full((height, width), np.nan, dtype=np.float32)
    dtm = np.full((height, width), np.nan, dtype=np.float32)

    ground_mask = classify_ground_points(xs, ys, zs, terrain)
    cols = np.floor((xs - min_x) / resolution_m).astype(int)
    rows = np.floor((max_y - ys) / resolution_m).astype(int)
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    for row, col, z, is_ground in zip(rows[valid], cols[valid], zs[valid], ground_mask[valid]):
        update_dsm_cell(dsm, int(row), int(col), float(z))
        if is_ground:
            update_dtm_cell(dtm, int(row), int(col), float(z))

    ndsm = build_ndsm(dsm, dtm)
    _write_raster(dtm_path, dtm, transform, crs)
    _write_raster(dsm_path, dsm, transform, crs)
    _write_raster(ndsm_path, ndsm, transform, crs)
    report = {
        "status": "success",
        "input_las": str(las_path),
        "input_orthophoto": str(ortho_path),
        "output": {
            "dtm": str(dtm_path),
            "dsm": str(dsm_path),
            "ndsm": str(ndsm_path),
            "report": str(report_path),
        },
        "crs": str(crs) if crs else "unknown",
        "resolution_m": float(terrain["raster_resolution_m"]),
        "point_count": int(len(zs)),
        "ground_point_count": int(np.count_nonzero(ground_mask)),
        "ndsm_min": float(np.nanmin(ndsm)),
        "ndsm_max": float(np.nanmax(ndsm)),
        "ndsm_mean": float(np.nanmean(ndsm)),
    }
    write_json(report_path, report)
    write_stage_metadata(
        metadata_dir,
        "terrain",
        [str(las_path), str(ortho_path)],
        [str(dtm_path), str(dsm_path), str(ndsm_path), str(report_path)],
        {"raster_resolution_m": float(terrain["raster_resolution_m"]), "ground_filter": "csf"},
        [],
    )
    logger.info("Terrain stage completed", extra={"point_count": int(len(zs))})
    return report
