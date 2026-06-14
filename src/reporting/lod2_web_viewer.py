from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from shapely.geometry import LineString, MultiPolygon, Polygon

from src.utils.config import PipelineConfig, resolve_project_path
from src.utils.io_utils import ensure_directory, read_json, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _path_from_config(config: PipelineConfig, key: str) -> Path:
    return resolve_project_path(config, str(config.values["paths"][key]))


def _read_summary(path: Path) -> dict[str, Any]:
    summary = read_json(path)
    if not isinstance(summary, dict):
        raise ValueError(f"Invalid summary file: {path}")
    return summary


def _read_roof_aspect(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid roof aspect file: {path}")
    return payload


def _read_validated_outline(path: Path) -> gpd.GeoDataFrame:
    frame = gpd.read_file(path)
    if frame.empty:
        raise ValueError(f"Validated outline file is empty: {path}")
    if frame.crs is None:
        raise ValueError(f"Validated outline has no CRS: {path}")
    return frame


def _load_orthophoto_preview(orthophoto_path: Path, output_path: Path, max_size_px: int) -> tuple[str, tuple[float, float, float, float], str]:
    with rasterio.open(orthophoto_path) as src:
        bounds = src.bounds
        scale = min(float(max_size_px) / float(max(src.width, src.height)), 1.0)
        out_width = max(1, int(round(src.width * scale)))
        out_height = max(1, int(round(src.height * scale)))
        bands = min(src.count, 3)
        data = src.read(indexes=list(range(1, bands + 1)), out_shape=(bands, out_height, out_width), resampling=Resampling.bilinear)
        if bands == 1:
            data = np.repeat(data, 3, axis=0)
        if data.dtype != np.uint8:
            data = np.clip(data, 0, 255).astype(np.uint8)
        image = np.moveaxis(data[:3], 0, -1)
        if image.shape[2] == 4:
            image = image[:, :, :3]
        from PIL import Image

        ensure_directory(output_path.parent)
        Image.fromarray(image, mode="RGB").save(output_path, quality=92)
        image_bytes = output_path.read_bytes()
        encoded = base64.b64encode(image_bytes).decode("ascii")
        mime = "image/jpeg"
        return encoded, (bounds.left, bounds.bottom, bounds.right, bounds.top), src.crs.to_string()


def _add_outline_properties(frame: gpd.GeoDataFrame, roof_aspect: dict[str, Any]) -> gpd.GeoDataFrame:
    aspect_rows = roof_aspect.get("objects", [])
    aspect_index = {str(item.get("building_id")): item for item in aspect_rows if isinstance(item, dict)}
    merged = frame.copy()
    merged["roof_height_m"] = 0.0
    merged["roof_aspect_confidence"] = np.nan
    merged["roof_ridge_direction"] = ""
    merged["roof_ridge_direction_deg"] = np.nan
    merged["roof_height_p50_m"] = 0.0
    merged["roof_height_range_m"] = 0.0
    merged["review_flag"] = merged.get("quality_flag", "").astype(str)
    merged["visual_role"] = np.where(merged.get("ndsm_available", False).astype(bool), "ndsm_valid", "outside_ndsm")
    merged["needs_review"] = merged.get("requires_manual_review", False).astype(bool)

    for index, row in merged.iterrows():
        building_id = str(row.get("building_id"))
        aspect = aspect_index.get(building_id)
        footprint_p95 = _safe_float(row.get("p95_nDSM", 0.0), 0.0)
        footprint_mean = _safe_float(row.get("mean_nDSM", 0.0), 0.0)
        if aspect is None:
            if footprint_p95 > 0.0:
                merged.at[index, "roof_height_m"] = footprint_p95
                merged.at[index, "roof_height_p50_m"] = footprint_mean
            continue
        aspect_height_p95 = float(aspect.get("height_p95", 0.0))
        aspect_height_p50 = float(aspect.get("height_p50", 0.0))
        aspect_height_range = float(aspect.get("height_range_m", 0.0))
        merged.at[index, "roof_height_m"] = max(aspect_height_p95, footprint_p95)
        merged.at[index, "roof_height_p50_m"] = max(aspect_height_p50, footprint_mean)
        merged.at[index, "roof_height_range_m"] = max(
            aspect_height_range,
            max(0.0, footprint_p95 - footprint_mean),
        )
        merged.at[index, "roof_aspect_confidence"] = float(aspect.get("aspect_confidence", 0.0))
        merged.at[index, "roof_ridge_direction"] = str(aspect.get("ridge_direction", ""))
        merged.at[index, "roof_ridge_direction_deg"] = float(aspect.get("ridge_direction_deg", np.nan))
        merged.at[index, "review_flag"] = str(aspect.get("quality_flag", row.get("quality_flag", "")))
        merged.at[index, "needs_review"] = bool(aspect.get("requires_manual_review", row.get("requires_manual_review", False)))
        merged.at[index, "visual_role"] = "manual_review" if bool(merged.at[index, "needs_review"]) else "ndsm_valid"
    return merged


def _as_geojson_dict(frame: gpd.GeoDataFrame) -> dict[str, Any]:
    payload = json.loads(frame.to_json())
    if not isinstance(payload, dict):
        raise ValueError("Unexpected GeoJSON payload")
    return payload


def _to_wgs84(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if frame.crs is None:
        raise ValueError("CRS is required for map export")
    if frame.crs.to_string().upper() == "EPSG:4326":
        return frame
    return frame.to_crs("EPSG:4326")


def _color_for_role(role: str, flag: str) -> str:
    if flag.upper() == "D":
        return "#ff4d4d"
    if role == "outside_ndsm":
        return "#8f9aa7"
    if flag.upper() == "B":
        return "#ffb347"
    return "#4dd17b"


def _largest_polygon(geometry: Any) -> Polygon | None:
    if isinstance(geometry, Polygon):
        return geometry
    if isinstance(geometry, MultiPolygon):
        polygons = list(geometry.geoms)
        if len(polygons) == 0:
            return None
        return max(polygons, key=lambda item: item.area)
    return None


def _manual_roof_faces_are_plausible(footprint: Polygon, roof_surfaces: list[list[list[float]]]) -> bool:
    if not roof_surfaces:
        return False
    footprint_area = max(float(footprint.area), 1e-9)
    footprint_bounds = footprint.bounds
    footprint_poly_2d = footprint
    surfaces_2d: list[Polygon] = []
    for surface in roof_surfaces:
        if len(surface) < 3:
            continue
        coords_2d = [(float(pt[0]), float(pt[1])) for pt in surface]
        poly = Polygon(coords_2d)
        if poly.is_empty or not poly.is_valid or poly.area <= 0.0:
            continue
        surfaces_2d.append(poly)
    if not surfaces_2d:
        return False
    union = surfaces_2d[0]
    for poly in surfaces_2d[1:]:
        union = union.union(poly)
    if union.is_empty or not union.is_valid:
        return False
    minx, miny, maxx, maxy = union.bounds
    fxmin, fymin, fxmax, fymax = footprint_bounds
    margin_x = max((fxmax - fxmin) * 0.20, 1.0)
    margin_y = max((fymax - fymin) * 0.20, 1.0)
    if minx < fxmin - margin_x or maxx > fxmax + margin_x or miny < fymin - margin_y or maxy > fymax + margin_y:
        return False
    overlap = footprint_poly_2d.intersection(union).area / footprint_area
    return overlap >= 0.35


def _safe_float(value: Any, fallback: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    if np.isnan(result):
        return fallback
    return result


def _visual_heights(row: Any) -> tuple[float, float, str]:
    height_p95 = _safe_float(row.get("roof_height_m", 0.0), 0.0)
    height_p50 = _safe_float(row.get("roof_height_p50_m", 0.0), 0.0)
    height_range = _safe_float(row.get("roof_height_range_m", 0.0), 0.0)
    ndsm_p95 = _safe_float(row.get("p95_nDSM", 0.0), 0.0)
    ndsm_mean = _safe_float(row.get("mean_nDSM", 0.0), 0.0)
    role = str(row.get("visual_role", ""))
    flag = str(row.get("review_flag", "")).upper()
    if role == "outside_ndsm":
        if ndsm_p95 >= 2.5:
            ridge_z = max(ndsm_p95, 3.5)
            eave_z = max(ndsm_mean, ridge_z * 0.62, 2.5)
            eave_z = min(eave_z, ridge_z - 0.8)
            return eave_z, ridge_z, "ndsm_outline_outside_role"
        return 3.0, 4.2, "fallback_outside_ndsm"
    if flag == "D" or height_p95 < 2.5 or height_range < 0.75:
        if ndsm_p95 >= 2.5:
            ridge_z = max(ndsm_p95, 3.5)
            eave_z = max(ndsm_mean, ridge_z * 0.62, 2.5)
            eave_z = min(eave_z, ridge_z - 0.8)
            return eave_z, ridge_z, "ndsm_outline_fallback"
        return 2.5, 3.2, "fallback_review"
    ridge_z = max(height_p95, 3.5)
    eave_z = max(height_p50, ridge_z * 0.62, 2.5)
    eave_z = min(eave_z, ridge_z - 0.8)
    if ridge_z < 4.0 and ndsm_p95 >= 2.5:
        ridge_z = max(ndsm_p95, ridge_z)
        eave_z = max(ndsm_mean, ridge_z * 0.62, eave_z, 2.5)
        eave_z = min(eave_z, ridge_z - 0.8)
        return eave_z, ridge_z, "ndsm_outline_override"
    return eave_z, ridge_z, "ndsm_aspect"


def _ridge_segment(polygon: Polygon, ridge_degrees: float) -> LineString:
    centroid = polygon.centroid
    minx, miny, maxx, maxy = polygon.bounds
    span = max(maxx - minx, maxy - miny, 1.0) * 3.0
    angle = np.deg2rad(ridge_degrees)
    dx = float(np.cos(angle))
    dy = float(np.sin(angle))
    line = LineString([(centroid.x - dx * span, centroid.y - dy * span), (centroid.x + dx * span, centroid.y + dy * span)])
    intersection = polygon.intersection(line)
    if intersection.is_empty:
        return LineString([(centroid.x - dx, centroid.y - dy), (centroid.x + dx, centroid.y + dy)])
    if isinstance(intersection, LineString):
        return intersection
    segments = [geom for geom in getattr(intersection, "geoms", []) if isinstance(geom, LineString)]
    if len(segments) == 0:
        return LineString([(centroid.x - dx, centroid.y - dy), (centroid.x + dx, centroid.y + dy)])
    return max(segments, key=lambda item: item.length)


def _interpolate_line_point(line: LineString, fraction: float) -> tuple[float, float]:
    point = line.interpolate(max(0.0, min(1.0, fraction)) * line.length)
    return float(point.x), float(point.y)


def _building_models(
    frame: gpd.GeoDataFrame,
    aspect_index: dict[str, Any] | None = None,
    face_index: dict[str, Any] | None = None,
    roofline_building_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    if frame.crs is None:
        raise ValueError("CRS is required for Cesium model export")
    transformer = Transformer.from_crs(frame.crs, "EPSG:4326", always_xy=True)
    models: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        polygon = _largest_polygon(row.geometry)
        if polygon is None or polygon.is_empty:
            continue
        exterior = list(polygon.exterior.coords)
        if len(exterior) < 4:
            continue
        if exterior[0] == exterior[-1]:
            exterior = exterior[:-1]
        eave_z, ridge_z, height_source = _visual_heights(row)
        building_id = str(row.get("building_id", ""))
        footprint = [[float(lon), float(lat)] for lon, lat in (transformer.transform(x, y) for x, y in exterior)]
        footprint_poly_wgs84 = Polygon(footprint)

        # --- Use manual face reconstruction when available ---
        manual_faces = None
        if face_index is not None and (
            roofline_building_ids is None or building_id in roofline_building_ids
        ):
            bdata = face_index.get(building_id)
            if bdata and bdata.get("faces"):
                manual_faces = bdata["faces"]
                eave_z = float(bdata.get("eave_z", eave_z))
                ridge_z = float(bdata.get("ridge_z", ridge_z))
                height_source = "manual_rooflines"

        roof_surfaces: list[list[list[float]]] = []
        roof_surface_spans: list[float] = []

        if manual_faces:
            if not _manual_roof_faces_are_plausible(footprint_poly_wgs84, [[list(v) for v in face.get("vertices_wgs84", [])] for face in manual_faces]):
                manual_faces = None
                height_source = "manual_rooflines_rejected"
            else:
                for face in manual_faces:
                    verts = face.get("vertices_wgs84", [])
                    if len(verts) >= 3:
                        surface = [[float(v[0]), float(v[1]), float(v[2])] for v in verts]
                        roof_surfaces.append(surface)
                        z_values = [float(v[2]) for v in surface]
                        roof_surface_spans.append(float(max(z_values) - min(z_values)))
        else:
            flat = [[float(lon), float(lat), float(ridge_z)] for lon, lat in (transformer.transform(x, y) for x, y in exterior)]
            if len(flat) >= 3:
                roof_surfaces.append(flat)
                roof_surface_spans.append(0.0)

        if not roof_surfaces:
            flat = [[float(lon), float(lat), float(ridge_z)] for lon, lat in (transformer.transform(x, y) for x, y in exterior)]
            if len(flat) >= 3:
                roof_surfaces.append(flat)
                roof_surface_spans.append(0.0)

        roof_surface_min_z = min(
            (float(vertex[2]) for surface in roof_surfaces for vertex in surface),
            default=float(eave_z),
        )
        roof_wall_top_z = max(float(eave_z), float(roof_surface_min_z))

        models.append(
            {
                "building_id": building_id,
                "flag": str(row.get("review_flag", "")),
                "role": str(row.get("visual_role", "")),
                "needs_review": bool(row.get("needs_review", False)),
                "eave_z": float(eave_z),
                "ridge_z": float(ridge_z),
                "roof_wall_top_z": float(roof_wall_top_z),
                "height_source": height_source,
                "footprint": footprint,
                "roof_surfaces": roof_surfaces,
                "roof_surface_spans": roof_surface_spans,
            }
        )
    return models


def _bounds_to_wgs84(bounds: tuple[float, float, float, float], source_crs: str) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = bounds
    transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    west, south = transformer.transform(minx, miny)
    east, north = transformer.transform(maxx, maxy)
    return west, south, east, north


def _review_target_rows(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in models:
        if not (str(model.get("flag", "")).upper() == "D" or bool(model.get("needs_review", False))):
            continue
        rows.append(
            {
                "building_id": str(model.get("building_id", "")),
                "flag": str(model.get("flag", "")),
                "height_m": round(float(model.get("ridge_z", 0.0)), 2),
                "ridge": str(model.get("height_source", "")),
                "role": str(model.get("role", "")),
            }
        )
    return rows


def _paged_review_panel(panel_id: str, title: str, rows: list[dict[str, Any]], page_size: int) -> str:
    rows_json = json.dumps(rows)
    return f"""
  <div class="review-panel" id="{panel_id}">
    <div class="review-panel-header">
      <h3>{title}</h3>
      <div class="review-panel-meta">
        <span id="{panel_id}-summary" class="review-panel-summary"></span>
        <div class="review-panel-actions">
          <button type="button" id="{panel_id}-prev">Prev</button>
          <button type="button" id="{panel_id}-next">Next</button>
        </div>
      </div>
    </div>
    <table class="review-table">
      <thead><tr><th>Building</th><th>Flag</th><th>Height m</th><th>Source</th></tr></thead>
      <tbody id="{panel_id}-tbody"></tbody>
    </table>
    <div id="{panel_id}-empty" class="review-empty" style="display:none;">No review targets.</div>
  </div>
  <script>
    (() => {{
      const rows = {rows_json};
      const pageSize = {page_size};
      let page = 0;
      const tbody = document.getElementById('{panel_id}-tbody');
      const summary = document.getElementById('{panel_id}-summary');
      const empty = document.getElementById('{panel_id}-empty');
      const prev = document.getElementById('{panel_id}-prev');
      const next = document.getElementById('{panel_id}-next');

      function render() {{
        const total = rows.length;
        const pages = Math.max(1, Math.ceil(Math.max(total, 1) / pageSize));
        page = Math.max(0, Math.min(page, pages - 1));
        const start = page * pageSize;
        const chunk = rows.slice(start, start + pageSize);
        tbody.innerHTML = '';
        empty.style.display = total === 0 ? 'block' : 'none';
        summary.textContent = total === 0 ? '0 items' : `Page ${{page + 1}} / ${{pages}} | ${{start + 1}}-${{Math.min(start + pageSize, total)}} of ${{total}}`;
        prev.disabled = page <= 0;
        next.disabled = page >= pages - 1;
        if (total === 0) {{
          return;
        }}
        for (const row of chunk) {{
          const tr = document.createElement('tr');
          tr.innerHTML = `<td>${{row.building_id}}</td><td>${{row.flag}}</td><td>${{row.height_m}}</td><td>${{row.ridge}}</td>`;
          tbody.appendChild(tr);
        }}
      }}
      prev.addEventListener('click', () => {{ page -= 1; render(); }});
      next.addEventListener('click', () => {{ page += 1; render(); }});
      render();
    }})();
  </script>
"""


def _folium_map(
    frame: gpd.GeoDataFrame,
    preview_path: Path,
    bounds: tuple[float, float, float, float],
    source_crs: str,
    output_path: Path,
) -> None:
    geojson = _as_geojson_dict(frame)
    west, south, east, north = _bounds_to_wgs84(bounds, source_crs)
    center_lon = (west + east) / 2.0
    center_lat = (south + north) / 2.0
    m = folium.Map(location=[center_lat, center_lon], zoom_start=17, tiles=None, control_scale=True)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="Imagery basemap",
        control=True,
        attr="&copy; OpenStreetMap contributors",
    ).add_to(m)
    folium.raster_layers.ImageOverlay(
        image=str(preview_path),
        bounds=[[south, west], [north, east]],
        opacity=0.88,
        interactive=False,
        cross_origin=False,
        zindex=2,
    ).add_to(m)

    def style_fn(feature: dict[str, Any]) -> dict[str, Any]:
        props = feature.get("properties", {})
        return {
            "color": _color_for_role(str(props.get("visual_role", "")), str(props.get("review_flag", ""))),
            "weight": 2,
            "fillColor": _color_for_role(str(props.get("visual_role", "")), str(props.get("review_flag", ""))),
            "fillOpacity": 0.18 if str(props.get("visual_role", "")) != "outside_ndsm" else 0.08,
        }

    tooltip = folium.GeoJsonTooltip(
        fields=["building_id", "roof_height_m", "roof_aspect_confidence", "review_flag", "roof_ridge_direction", "visual_role"],
        aliases=["Building", "Roof height m", "Confidence", "Flag", "Ridge", "Role"],
        localize=True,
        sticky=False,
    )
    folium.GeoJson(geojson, name="Buildings", style_function=style_fn, tooltip=tooltip).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    bounds_list = [[south, west], [north, east]]
    m.fit_bounds(bounds_list)

    review_rows = _review_target_rows(_building_models(frame))
    panel_html = _paged_review_panel("foliumReviewPanel", "Roof review targets", review_rows, 8)
    m.get_root().html.add_child(folium.Element(
        """
        <style>
          .lod2-panel {
            position: fixed;
            left: 16px;
            bottom: 16px;
            z-index: 9999;
            width: 360px;
            max-height: 48vh;
            background: rgba(17, 23, 30, 0.94);
            color: #eef3f8;
            border: 1px solid #34414f;
            border-radius: 14px;
            box-shadow: 0 12px 30px rgba(0,0,0,.35);
            backdrop-filter: blur(4px);
          }
          .review-panel {padding: 12px 14px;}
          .review-panel-header {display: flex; flex-direction: column; gap: 8px; margin-bottom: 8px;}
          .review-panel h3 {margin: 0; font: 700 16px/1.2 Segoe UI, Arial, sans-serif;}
          .review-panel-meta {display: flex; justify-content: space-between; gap: 10px; align-items: center; flex-wrap: wrap;}
          .review-panel-summary {font: 12px/1.3 Segoe UI, Arial, sans-serif; color: #9fb0bf;}
          .review-panel-actions {display: flex; gap: 6px;}
          .review-panel-actions button {border: 1px solid #33404c; background: #121920; color: #eef3f8; border-radius: 8px; padding: 5px 10px; cursor: pointer;}
          .review-panel-actions button:disabled {opacity: 0.4; cursor: default;}
          .review-table {width: 100%; border-collapse: collapse; font: 12px/1.35 Segoe UI, Arial, sans-serif;}
          .review-table th, .review-table td {border-top: 1px solid #33404c; padding: 6px 4px; text-align: left; vertical-align: top;}
          .review-table th {color: #9fb0bf;}
          .review-empty {font: 12px/1.35 Segoe UI, Arial, sans-serif; color: #9fb0bf; padding-top: 8px;}
        </style>
        """
        + panel_html
    ))
    ensure_directory(output_path.parent)
    m.save(str(output_path))


def _cesium_page(
    frame: gpd.GeoDataFrame,
    preview_name: str,
    bounds: tuple[float, float, float, float],
    source_crs: str,
    output_path: Path,
    run_id: str,
    aspect_index: dict[str, Any] | None = None,
    face_index: dict[str, Any] | None = None,
    roofline_building_ids: set[str] | None = None,
) -> None:
    west, south, east, north = _bounds_to_wgs84(bounds, source_crs)
    with open(output_path.parent / preview_name, "rb") as image_file:
        image_data = base64.b64encode(image_file.read()).decode("ascii")
    image_url = f"data:image/jpeg;base64,{image_data}"
    building_models = _building_models(frame, aspect_index, face_index, roofline_building_ids)
    model_json = json.dumps(building_models)
    review_panel_html = _paged_review_panel("cesiumReviewPanel", "Roof review targets", _review_target_rows(building_models), 8)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LoD2 Cesium Viewer - {run_id}</title>
  <link href="https://cesium.com/downloads/cesiumjs/releases/1.118/Build/Cesium/Widgets/widgets.css" rel="stylesheet">
  <script src="https://cesium.com/downloads/cesiumjs/releases/1.118/Build/Cesium/Cesium.js"></script>
  <style>
    html, body, #cesiumContainer {{ width: 100%; height: 100%; margin: 0; padding: 0; overflow: hidden; background: #0b1116; }}
    .panel {{
      position: absolute;
      top: 14px;
      left: 14px;
      z-index: 10;
      width: 410px;
      max-width: calc(100vw - 28px);
      max-height: calc(100vh - 28px);
      overflow: auto;
      background: rgba(17, 23, 30, 0.92);
      color: #eef3f8;
      border: 1px solid #34414f;
      border-radius: 14px;
      padding: 12px 14px 14px;
      font-family: Segoe UI, Arial, sans-serif;
      box-shadow: 0 12px 30px rgba(0,0,0,.35);
    }}
    .panel h2 {{ margin: 0 0 8px; font-size: 16px; }}
    .panel p {{ margin: 6px 0; font-size: 13px; color: #b9c6d1; }}
    .badge {{ display: inline-block; margin: 2px 6px 2px 0; padding: 3px 8px; border-radius: 999px; font-size: 12px; background: rgba(99, 210, 255, 0.12); color: #63d2ff; }}
    .badge.danger {{ background: rgba(255, 107, 107, 0.14); color: #ff8b8b; }}
    .toolbar {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin: 8px 0 10px; }}
    .tool-btn {{ border: 1px solid #32404d; background: #121920; color: #eef3f8; border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer; }}
    .tool-btn.active {{ background: #274057; }}
    .measure-readout {{ font-size: 12px; color: #9fb0bf; min-height: 18px; }}
    .review-panel {{ margin-top: 10px; }}
    .review-panel-header {{ display: flex; flex-direction: column; gap: 8px; margin-bottom: 8px; }}
    .review-panel h3 {{ margin: 0; font-size: 15px; }}
    .review-panel-meta {{ display: flex; justify-content: space-between; gap: 10px; align-items: center; flex-wrap: wrap; }}
    .review-panel-summary {{ font-size: 12px; color: #9fb0bf; }}
    .review-panel-actions {{ display: flex; gap: 6px; }}
    .review-panel-actions button {{ border: 1px solid #32404d; background: #121920; color: #eef3f8; border-radius: 8px; padding: 5px 10px; cursor: pointer; }}
    .review-panel-actions button:disabled {{ opacity: 0.4; cursor: default; }}
    .review-table {{ width: 100%; border-collapse: collapse; margin-top: 0; font-size: 12px; }}
    .review-table th, .review-table td {{ border-top: 1px solid #32404d; padding: 6px 4px; text-align: left; vertical-align: top; }}
    .review-table th {{ color: #9fb0bf; }}
    .review-empty {{ font-size: 12px; color: #9fb0bf; padding-top: 8px; }}
  </style>
</head>
<body>
  <div id="cesiumContainer"></div>
  <div class="panel">
    <h2>LoD2 3D Review</h2>
    <div><span class="badge">Folium 2D companion available</span><span class="badge danger">roof review targets</span></div>
    <p>Solid roof volumes are drawn from reviewed outlines and nDSM roof-aspect results.</p>
    <div class="toolbar">
      <button id="measureToggle" class="tool-btn" type="button">Measure height</button>
      <button id="measureClear" class="tool-btn" type="button">Clear ruler</button>
      <span class="measure-readout" id="measureReadout">Click Measure height, then select roof and ground points.</span>
    </div>
{review_panel_html}
  </div>
  <script>
    if (typeof Cesium === 'undefined') {{
      document.getElementById('cesiumContainer').innerHTML =
        '<div style="color:#ff6b57;padding:30px;font:16px Segoe UI">CesiumJS gagal dimuat dari CDN. Pastikan koneksi internet aktif lalu muat ulang halaman.</div>';
    }}

    const viewer = new Cesium.Viewer('cesiumContainer', {{
      baseLayerPicker: false,
      geocoder: false,
      homeButton: true,
      sceneModePicker: true,
      navigationHelpButton: true,
      timeline: false,
      animation: false,
      fullscreenButton: false,
      baseLayer: false,
      terrainProvider: new Cesium.EllipsoidTerrainProvider()
    }});
    viewer.imageryLayers.removeAll();
    const rectangle = Cesium.Rectangle.fromDegrees({west}, {south}, {east}, {north});
    const _imageUrl = '{image_url}';
    function _addBasemapLayers() {{
      try {{
        viewer.imageryLayers.addImageryProvider(new Cesium.OpenStreetMapImageryProvider({{
          url: 'https://tile.openstreetmap.org/'
        }}));
      }} catch (e) {{
        console.warn('Basemap layer load error:', e);
      }}
      if (Cesium.SingleTileImageryProvider.fromUrl) {{
        Cesium.SingleTileImageryProvider.fromUrl(_imageUrl, {{ rectangle: rectangle, credit: '' }}).then(function(p) {{
          const layer = viewer.imageryLayers.add(new Cesium.ImageryLayer(p));
          layer.alpha = 0.90;
        }}).catch(function(e) {{ console.warn('Ortho imagery load error:', e); }});
      }} else {{
        try {{
          const layer = viewer.imageryLayers.addImageryProvider(new Cesium.SingleTileImageryProvider({{ url: _imageUrl, rectangle: rectangle }}));
          layer.alpha = 0.90;
        }} catch(e) {{ console.warn('Legacy imagery error:', e); }}
      }}
    }}
    _addBasemapLayers();
    viewer.scene.globe.baseColor = Cesium.Color.fromCssColorString('#e8e8e8');
    viewer.scene.screenSpaceCameraController.maximumTiltAngle = Cesium.Math.toRadians(82);
    viewer.scene.globe.depthTestAgainstTerrain = true;
    viewer.camera.setView({{
      destination: Cesium.Rectangle.fromDegrees({west}, {south}, {east}, {north}),
      orientation: {{
        heading: Cesium.Math.toRadians(0),
        pitch: Cesium.Math.toRadians(-62),
        roll: 0
      }}
    }});

    const buildingModels = {model_json};

    function modelColor(model) {{
      if (model.flag === 'D' || model.needs_review) {{
        return Cesium.Color.fromCssColorString('#d84b38');
      }}
      if (model.role === 'outside_ndsm') {{
        return Cesium.Color.fromCssColorString('#87909b');
      }}
      if (model.flag === 'B') {{
        return Cesium.Color.fromCssColorString('#d69429');
      }}
      return Cesium.Color.fromCssColorString('#2f9e44');
    }}

    function roofColor(model) {{
      if (model.flag === 'D' || model.needs_review) {{
        return Cesium.Color.fromCssColorString('#ff6b57');
      }}
      if (model.role === 'outside_ndsm') {{
        return Cesium.Color.fromCssColorString('#a7b0bb');
      }}
      if (model.flag === 'B') {{
        return Cesium.Color.fromCssColorString('#f0aa32');
      }}
      return Cesium.Color.fromCssColorString('#39d353');
    }}

    function roofCapColor(model) {{
      return roofColor(model).withAlpha(0.92);
    }}

    function flatDegrees(points) {{
      const result = [];
      for (let i = 0; i < points.length; i++) {{
        result.push(points[i][0]);
        result.push(points[i][1]);
      }}
      return result;
    }}

    function flatDegreesHeights(points, height) {{
      const result = [];
      for (let i = 0; i < points.length; i++) {{
        result.push(points[i][0]);
        result.push(points[i][1]);
        result.push(height);
      }}
      return result;
    }}

    function positionSurface(surface) {{
      const result = [];
      for (let i = 0; i < surface.length; i++) {{
        result.push(Cesium.Cartesian3.fromDegrees(surface[i][0], surface[i][1], surface[i][2]));
      }}
      return result;
    }}

    function surfaceSpan(surface) {{
      let minZ = Number.POSITIVE_INFINITY;
      let maxZ = Number.NEGATIVE_INFINITY;
      for (let i = 0; i < surface.length; i++) {{
        const z = surface[i][2];
        if (z < minZ) {{ minZ = z; }}
        if (z > maxZ) {{ maxZ = z; }}
      }}
      return maxZ - minZ;
    }}

    const measureState = {{
      active: false,
      points: [],
      lineId: 'measure-line',
      labelId: 'measure-label'
    }};

    function clearMeasure() {{
      viewer.entities.removeById(measureState.lineId);
      viewer.entities.removeById(measureState.labelId);
      measureState.points = [];
      document.getElementById('measureReadout').textContent = 'Click Measure height, then select roof and ground points.';
    }}

    function setMeasureActive(active) {{
      measureState.active = active;
      document.getElementById('measureToggle').classList.toggle('active', active);
      document.getElementById('measureReadout').textContent = active
        ? 'Measurement active. Click two points to read height difference.'
        : 'Click Measure height, then select roof and ground points.';
      if (!active) {{
        measureState.points = [];
      }}
    }}

    const measureHandler = new Cesium.ScreenSpaceEventHandler(viewer.scene.canvas);
    measureHandler.setInputAction(function(click) {{
      if (!measureState.active) {{
        return;
      }}
      const picked = viewer.scene.pickPosition(click.position);
      const position = Cesium.defined(picked) ? picked : viewer.camera.pickEllipsoid(click.position, viewer.scene.globe.ellipsoid);
      if (!Cesium.defined(position)) {{
        return;
      }}
      measureState.points.push(position);
      if (measureState.points.length < 2) {{
        document.getElementById('measureReadout').textContent = 'First point set. Pick the second point.';
        return;
      }}
      const start = measureState.points[0];
      const end = measureState.points[1];
      const startCarto = Cesium.Cartographic.fromCartesian(start);
      const endCarto = Cesium.Cartographic.fromCartesian(end);
      const delta = Math.abs((endCarto.height || 0.0) - (startCarto.height || 0.0));
      viewer.entities.removeById(measureState.lineId);
      viewer.entities.removeById(measureState.labelId);
      viewer.entities.add({{
        id: measureState.lineId,
        polyline: {{
          positions: [start, end],
          width: 4,
          material: Cesium.Color.fromCssColorString('#ffd166')
        }}
      }});
      const mid = Cesium.Cartesian3.midpoint(start, end, new Cesium.Cartesian3());
      viewer.entities.add({{
        id: measureState.labelId,
        position: mid,
        label: {{
          text: `Dh ${{delta.toFixed(2)}} m`,
          font: 'bold 14px Segoe UI, Arial',
          style: Cesium.LabelStyle.FILL_AND_OUTLINE,
          fillColor: Cesium.Color.WHITE,
          outlineColor: Cesium.Color.BLACK,
          outlineWidth: 3,
          pixelOffset: new Cesium.Cartesian2(0, -12),
          disableDepthTestDistance: Number.POSITIVE_INFINITY
        }}
      }});
      document.getElementById('measureReadout').textContent = `Height difference: ${{delta.toFixed(2)}} m`;
      measureState.points = [];
      setMeasureActive(false);
    }}, Cesium.ScreenSpaceEventType.LEFT_CLICK);

    document.getElementById('measureToggle').addEventListener('click', function() {{
      const nextState = !measureState.active;
      clearMeasure();
      setMeasureActive(nextState);
    }});
    document.getElementById('measureClear').addEventListener('click', function() {{
      clearMeasure();
      setMeasureActive(false);
    }});

    for (let i = 0; i < buildingModels.length; i++) {{
      const model = buildingModels[i];
      const wallColor = modelColor(model);
      viewer.entities.add({{
        id: model.building_id + '_body',
        name: model.building_id,
        polygon: {{
          hierarchy: Cesium.Cartesian3.fromDegreesArrayHeights(flatDegreesHeights(model.footprint, 0.0)),
          extrudedHeight: model.roof_wall_top_z ?? model.eave_z,
          material: wallColor.withAlpha(0.88),
          outline: true,
          outlineColor: Cesium.Color.BLACK
        }}
      }});
      viewer.entities.add({{
        id: model.building_id + '_roof_cap',
        name: model.building_id,
        polygon: {{
          hierarchy: new Cesium.PolygonHierarchy(positionSurface(model.footprint.map(function(pt) {{
            return [pt[0], pt[1], model.roof_wall_top_z ?? model.eave_z];
          }}))),
          perPositionHeight: true,
          material: roofCapColor(model),
          outline: false
        }}
      }});
      for (let j = 0; j < model.roof_surfaces.length; j++) {{
        const spanZ = model.roof_surface_spans && model.roof_surface_spans[j] !== undefined
          ? model.roof_surface_spans[j]
          : surfaceSpan(model.roof_surfaces[j]);
        const roofEntity = {{
          id: model.building_id + '_roof_' + j,
          name: model.building_id,
          polygon: {{
            hierarchy: new Cesium.PolygonHierarchy(positionSurface(model.roof_surfaces[j])),
            perPositionHeight: true,
            material: roofColor(model),
            outline: true,
            outlineColor: Cesium.Color.BLACK
          }}
        }};
        if (spanZ > 0.25) {{
          roofEntity.polygon.extrudedHeight = model.roof_wall_top_z ?? model.eave_z;
          roofEntity.polygon.closeTop = true;
          roofEntity.polygon.closeBottom = true;
        }}
        viewer.entities.add(roofEntity);
      }}
    }}
  </script>
</body>
</html>
"""
    ensure_directory(output_path.parent)
    output_path.write_text(html, encoding="utf-8")


def _index_page(summary: dict[str, Any], review_count: int, folium_name: str, cesium_name: str, output_path: Path) -> None:
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LoD2 Web Viewer - {summary['run_id']}</title>
  <style>
    body {{ margin: 0; font-family: Segoe UI, Arial, sans-serif; background: #0c1116; color: #eef3f8; }}
    .wrap {{ padding: 18px; }}
    .cards {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }}
    .card {{ background: #161d24; border: 1px solid #2b3845; border-radius: 14px; padding: 12px 14px; }}
    .label {{ color: #9fb0bf; font-size: 12px; text-transform: uppercase; letter-spacing: .08em; }}
    .value {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    .links a {{ color: #63d2ff; margin-right: 12px; text-decoration: none; }}
    .links a:hover {{ text-decoration: underline; }}
    iframe {{ width: 100%; height: 80vh; border: 1px solid #2b3845; border-radius: 16px; background: white; }}
    .buttons {{ margin: 10px 0 14px; }}
    .buttons button {{ margin-right: 8px; padding: 8px 12px; border: 1px solid #2b3845; background: #161d24; color: #eef3f8; border-radius: 10px; cursor: pointer; }}
    .buttons button.active {{ background: #2a3440; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>LoD2 Web Viewer</h1>
    <p>Main review point: roof objects with <code>quality_flag = D</code> or <code>requires_manual_review = true</code>.</p>
    <div class="cards">
      <div class="card"><div class="label">Reviewed outlines</div><div class="value">{summary['scope']['reviewed_outline_count']}</div></div>
      <div class="card"><div class="label">nDSM valid</div><div class="value">{summary['scope']['ndsm_valid_building_count']}</div></div>
      <div class="card"><div class="label">Review targets</div><div class="value">{review_count}</div></div>
      <div class="card"><div class="label">Roof aspect objects</div><div class="value">{summary['roof_aspect_prior']['object_count']}</div></div>
    </div>
    <div class="links">
      <a href="../final_lod2_summary.md">Open final summary</a>
      <a href="../roof_review_targets.json">Open review list</a>
      <a href="{folium_name}">Open Folium view</a>
      <a href="{cesium_name}">Open Cesium view</a>
    </div>
    <div class="buttons">
      <button id="btnFolium" class="active" onclick="showFrame('folium')">Folium 2D</button>
      <button id="btnCesium" onclick="showFrame('cesium')">Cesium 3D</button>
    </div>
    <iframe id="frame" src="{folium_name}"></iframe>
  </div>
  <script>
    function showFrame(name) {{
      const frame = document.getElementById('frame');
      frame.src = name === 'folium' ? '{folium_name}' : '{cesium_name}';
      document.getElementById('btnFolium').classList.toggle('active', name === 'folium');
      document.getElementById('btnCesium').classList.toggle('active', name === 'cesium');
    }}
  </script>
</body>
</html>
"""
    ensure_directory(output_path.parent)
    output_path.write_text(html, encoding="utf-8")


def run_build_lod2_web_viewer_stage(config: PipelineConfig, run_id: str, overwrite: bool) -> dict[str, Any]:
    log_dir = _path_from_config(config, "logs")
    metadata_dir = _path_from_config(config, "metadata")
    logger = configure_stage_logger("build-lod2-web-viewer", log_dir)
    summary_path = _path_from_config(config, "final_lod2_summary_json")
    roof_aspect_json_path = _path_from_config(config, "roof_aspect_prior_json")
    outline_path = _path_from_config(config, "validated_building_outline")
    orthophoto_path = resolve_project_path(config, str(config.values["inputs"]["orthophoto"]))
    output_dir = _path_from_config(config, "lod2_web_viewer_dir")
    index_path = _path_from_config(config, "lod2_web_index_html")
    folium_path = _path_from_config(config, "lod2_folium_viewer_html")
    cesium_path = _path_from_config(config, "lod2_cesium_viewer_html")
    buildings_geojson_path = _path_from_config(config, "lod2_web_buildings_geojson")
    preview_jpg_path = _path_from_config(config, "lod2_web_orthophoto_jpg")
    for path in (index_path, folium_path, cesium_path, buildings_geojson_path, preview_jpg_path):
        refuse_overwrite(path, overwrite)
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing final summary file: {summary_path}")
    if not roof_aspect_json_path.exists():
        raise FileNotFoundError(f"Missing roof aspect JSON: {roof_aspect_json_path}")
    if not outline_path.exists():
        raise FileNotFoundError(f"Missing validated outline GPKG: {outline_path}")

    summary = _read_summary(summary_path)
    roof_aspect = _read_roof_aspect(roof_aspect_json_path)
    frame = _read_validated_outline(outline_path)
    merged = _add_outline_properties(frame, roof_aspect)
    merged_4326 = _to_wgs84(merged)
    geojson = _as_geojson_dict(merged_4326)
    ensure_directory(output_dir)
    write_json(buildings_geojson_path, geojson)
    preview_b64, bounds, source_crs = _load_orthophoto_preview(orthophoto_path, preview_jpg_path, 3072)
    with open(preview_jpg_path, "wb") as handle:
        handle.write(base64.b64decode(preview_b64))
    _folium_map(merged_4326, preview_jpg_path, bounds, source_crs, folium_path)
    aspect_index = {str(item.get("building_id", item.get("object_id", ""))): item for item in roof_aspect.get("objects", []) if isinstance(item, dict)}

    # Load manual face reconstruction if available
    face_index: dict[str, Any] | None = None
    try:
        roof_face_json_path = _path_from_config(config, "roof_face_json")
        if roof_face_json_path.exists():
            import json as _json
            _face_data = _json.loads(roof_face_json_path.read_text(encoding="utf-8"))
            face_index = _face_data.get("buildings", {})
            logger.info("Loaded manual face data", extra={"buildings": len(face_index)})
    except Exception as exc:
        logger.warning("Could not load roof_face_json", extra={"error": str(exc)})

    roofline_building_ids: set[str] | None = None
    try:
        manual_rooflines_path = _path_from_config(config, "manual_rooflines")
        if manual_rooflines_path.exists():
            manual_rooflines = gpd.read_file(manual_rooflines_path)
            if "building_id" in manual_rooflines.columns:
                roofline_building_ids = {
                    str(value)
                    for value in manual_rooflines["building_id"].astype(str).tolist()
                    if value and value.lower() not in {"none", "nan"}
                }
                logger.info("Loaded manual roofline building ids", extra={"count": len(roofline_building_ids)})
    except Exception as exc:
        logger.warning("Could not load manual roofline ids", extra={"error": str(exc)})

    _cesium_page(
        merged,
        preview_jpg_path.name,
        bounds,
        source_crs,
        cesium_path,
        run_id,
        aspect_index=aspect_index,
        face_index=face_index,
        roofline_building_ids=roofline_building_ids,
    )
    _index_page(summary, int(summary["roof_aspect_prior"]["manual_review_count"]), folium_path.name, cesium_path.name, index_path)
    write_stage_metadata(
        metadata_dir,
        "build-lod2-web-viewer",
        [str(summary_path), str(roof_aspect_json_path), str(outline_path), str(orthophoto_path)],
        [str(index_path), str(folium_path), str(cesium_path), str(buildings_geojson_path), str(preview_jpg_path)],
        {"run_id": run_id},
        ["Web viewer includes Folium 2D and Cesium 3D views over the orthophoto basemap."],
    )
    logger.info("LoD2 web viewer written", extra={"run_id": run_id, "output_dir": str(output_dir)})
    return {
        "lod2_web_viewer_dir": str(output_dir),
        "lod2_web_index_html": str(index_path),
        "lod2_folium_viewer_html": str(folium_path),
        "lod2_cesium_viewer_html": str(cesium_path),
        "lod2_web_buildings_geojson": str(buildings_geojson_path),
        "lod2_web_orthophoto_jpg": str(preview_jpg_path),
    }
