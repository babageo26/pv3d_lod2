from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

import geopandas as gpd
import laspy
import numpy as np
import rasterio
from rasterio.mask import mask
from shapely import contains_xy
from shapely.geometry import mapping

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def run_clip_aoi_stage(config: PipelineConfig, overwrite: bool) -> dict[str, Any]:
    inputs = get_required_mapping(config.values, "inputs")
    paths = get_required_mapping(config.values, "paths")
    orthophoto_in = resolve_project_path(config, str(inputs["orthophoto"]))
    las_in = resolve_project_path(config, str(inputs["las"]))
    aoi_path = resolve_project_path(config, str(inputs["aoi"]))
    orthophoto_out = resolve_project_path(config, str(paths["orthophoto_aoi"]))
    las_out = resolve_project_path(config, str(paths["las_aoi"]))
    boundary_out = resolve_project_path(config, str(paths["aoi_boundary"]))
    report_out = resolve_project_path(config, str(paths["clip_aoi_report"]))
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))

    for path in (orthophoto_out, las_out, boundary_out, report_out):
        if path.exists():
            refuse_overwrite(path, overwrite)
    ensure_directory(orthophoto_out.parent)
    ensure_directory(las_out.parent)
    ensure_directory(boundary_out.parent)
    ensure_directory(report_out.parent)
    ensure_directory(metadata_dir)
    logger = configure_stage_logger("clip-aoi", log_dir)

    if not aoi_path.exists():
        if bool(inputs["aoi_required"]):
            raise FileNotFoundError(f"AOI not found: {aoi_path}")
        shutil.copy2(orthophoto_in, orthophoto_out)
        shutil.copy2(las_in, las_out)
        report = {
            "status": "skipped",
            "reason": "AOI is optional and was not found.",
            "orthophoto_aoi": str(orthophoto_out),
            "las_aoi": str(las_out),
            "aoi_boundary": None,
            "clip_aoi_report": str(report_out),
            "orthophoto_source": str(orthophoto_in),
            "las_source": str(las_in),
            "aoi_source": str(aoi_path),
        }
        write_json(report_out, report)
        write_stage_metadata(metadata_dir, "clip-aoi", [str(orthophoto_in), str(las_in)], [str(orthophoto_out), str(las_out), str(report_out)], {"status": "skipped"}, [])
        return report
    aoi = gpd.read_file(aoi_path)
    if aoi.empty:
        raise ValueError(f"AOI is empty: {aoi_path}")

    with rasterio.open(orthophoto_in) as src:
        aoi_proj = aoi.to_crs(src.crs)
        shapes = [mapping(geom) for geom in aoi_proj.geometry if geom is not None and not geom.is_empty]
        clipped, transform = mask(src, shapes, crop=True)
        meta = src.meta.copy()
        meta.update(
            {
                "height": clipped.shape[1],
                "width": clipped.shape[2],
                "transform": transform,
            }
        )
        with rasterio.open(orthophoto_out, "w", **meta) as dst:
            dst.write(clipped)

    las = laspy.read(las_in)
    aoi_union = aoi.geometry.unary_union
    if aoi.crs is not None and las.header.parse_crs() is not None and str(aoi.crs) != str(las.header.parse_crs()):
        aoi_union = aoi.to_crs(las.header.parse_crs()).geometry.unary_union
    inside = contains_xy(aoi_union, np.asarray(las.x, dtype=np.float64), np.asarray(las.y, dtype=np.float64))
    clipped_las = laspy.LasData(las.header)
    clipped_las.points = las.points[np.asarray(inside, dtype=bool)]
    clipped_las.write(las_out)

    aoi.to_file(boundary_out, driver="GPKG")
    report = {
        "status": "success",
        "orthophoto_aoi": str(orthophoto_out),
        "las_aoi": str(las_out),
        "aoi_boundary": str(boundary_out),
        "clip_aoi_report": str(report_out),
        "orthophoto_source": str(orthophoto_in),
        "las_source": str(las_in),
        "aoi_source": str(aoi_path),
        "clipped_point_count": int(np.count_nonzero(inside)),
    }
    write_json(report_out, report)
    write_stage_metadata(
        metadata_dir,
        "clip-aoi",
        [str(orthophoto_in), str(las_in), str(aoi_path)],
        [str(orthophoto_out), str(las_out), str(boundary_out), str(report_out)],
        {},
        [],
    )
    logger.info("AOI clipping completed", extra={"clipped_point_count": int(np.count_nonzero(inside))})
    return report
