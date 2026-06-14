from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import laspy
import rasterio

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


@dataclass(frozen=True)
class InputCheckResult:
    orthophoto: Path
    las: Path
    aoi: Path
    warnings: list[str]


def run_input_check(config: PipelineConfig, overwrite: bool) -> InputCheckResult:
    paths = get_required_mapping(config.values, "inputs")
    output_path = resolve_project_path(config, str(config.values["paths"]["input_check_report"]))
    log_dir = resolve_project_path(config, str(config.values["paths"]["logs"]))
    metadata_dir = resolve_project_path(config, str(config.values["paths"]["metadata"]))
    if output_path.exists():
        refuse_overwrite(output_path, overwrite)
    ensure_directory(output_path.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("check-inputs", log_dir)

    orthophoto = resolve_project_path(config, str(paths["orthophoto"]))
    las = resolve_project_path(config, str(paths["las"]))
    aoi = resolve_project_path(config, str(paths["aoi"]))
    warnings: list[str] = []

    if not orthophoto.exists():
        raise FileNotFoundError(f"Orthophoto not found: {orthophoto}")
    if not las.exists():
        raise FileNotFoundError(f"LAS not found: {las}")
    if not aoi.exists() and bool(paths.get("aoi_required", False)):
        raise FileNotFoundError(f"AOI not found: {aoi}")

    with rasterio.open(orthophoto) as src:
        ortho_crs = str(src.crs) if src.crs else "unknown"
        ortho_res = [float(value) for value in src.res]
        ortho_bounds = [float(value) for value in src.bounds]

    las_data = laspy.read(las)
    point_count = int(len(las_data.x))
    las_crs = getattr(las_data.header, "parse_crs", lambda: None)()
    aoi_crs = "unknown"
    aoi_bounds: list[float] = []
    if aoi.exists():
        aoi_frame = gpd.read_file(aoi)
        if not aoi_frame.empty:
            aoi_crs = str(aoi_frame.crs) if aoi_frame.crs else "unknown"
            aoi_bounds = [float(value) for value in aoi_frame.total_bounds]
        else:
            warnings.append("AOI file exists but is empty.")
    else:
        warnings.append("AOI is missing but optional; pipeline may continue without clipping.")

    report = {
        "status": "success",
        "orthophoto": str(orthophoto),
        "las": str(las),
        "aoi": str(aoi),
        "orthophoto_crs": ortho_crs,
        "orthophoto_resolution": ortho_res,
        "orthophoto_bounds": ortho_bounds,
        "las_point_count": point_count,
        "las_crs": str(las_crs) if las_crs is not None else "unknown",
        "aoi_crs": aoi_crs,
        "aoi_bounds": aoi_bounds,
        "warnings": warnings,
    }
    write_json(output_path, report)
    write_stage_metadata(
        metadata_dir,
        "check-inputs",
        [str(orthophoto), str(las), str(aoi)],
        [str(output_path)],
        {},
        warnings,
    )
    logger.info("Input check completed", extra={"las_point_count": point_count})
    return InputCheckResult(orthophoto=orthophoto, las=las, aoi=aoi, warnings=warnings)

