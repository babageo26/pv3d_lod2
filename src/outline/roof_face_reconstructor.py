"""
Rekonstruksi face atap 3D LoD-2 dari rooflines manual + point cloud (LAS) + nDSM.

Algoritma per bangunan:
1. Clip rooflines ke dalam footprint (dengan tipe: ridge/hip/rake)
2. Polygonize: footprint boundary + rooflines → N face polygon
3. Per vertex: klasifikasi posisi + ambil ketinggian dari LAS point cloud
   - On boundary                → eave_z  (dari nDSM raster)
   - On ridge line              → ridge_z (dari LAS: p90 Z − DTM)
   - On hip/rake line           → interpolasi eave_z→ridge_z
   - Interior fallback          → LAS p90 − DTM → RANSAC global plane
4. Output: face polygon 3D (lon, lat, z) dalam WGS84
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, mapping
from shapely.ops import polygonize, unary_union
from shapely.validation import make_valid
from sklearn.linear_model import LinearRegression, RANSACRegressor

from src.utils.config import PipelineConfig, get_required_mapping, resolve_project_path
from src.utils.io_utils import ensure_directory, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata

# Alias untuk kemudahan
LineWithType = tuple[LineString, str]   # (geometry, line_type)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _first_existing(candidates: list[Path], label: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"{label} not found. Checked: " + ", ".join(str(p) for p in candidates))


def _find_ndsm(config: PipelineConfig, paths: dict[str, Any]) -> Path:
    candidates = [resolve_project_path(config, str(paths["ndsm"]))]
    runs_root = config.project_root / "data" / "runs"
    if runs_root.exists():
        candidates += sorted(runs_root.glob("*/processed/ndsm.tif"))
    candidates += [config.project_root / "data" / "processed" / "ndsm.tif"]
    return _first_existing(candidates, "nDSM raster")


def _find_dtm(config: PipelineConfig, paths: dict[str, Any]) -> Path | None:
    candidates = [resolve_project_path(config, str(paths.get("dtm", "data/processed/dtm.tif")))]
    runs_root = config.project_root / "data" / "runs"
    if runs_root.exists():
        candidates += sorted(runs_root.glob("*/processed/dtm.tif"))
    for p in candidates:
        if p.exists():
            return p
    return None


def _find_las(config: PipelineConfig) -> Path | None:
    """Cari LAS file dari config input atau path standar."""
    candidates = [
        resolve_project_path(config, str(config.values.get("inputs", {}).get("las", ""))),
        config.project_root / "data" / "processed" / "las_aoi.las",
    ]
    # Cari .las di data/raw
    raw_dir = config.project_root.parent / "data" / "raw" / "las"
    if raw_dir.exists():
        candidates += sorted(raw_dir.glob("*.las"))
    for p in candidates:
        if p and p.exists():
            return p
    return None


# ---------------------------------------------------------------------------
# LAS point cloud helpers
# ---------------------------------------------------------------------------

class LasHeightIndex:
    """
    KD-tree index dari LAS file untuk query ketinggian roof per titik (x, y).
    Menggunakan DTM untuk mengkonversi Z absolut → nDSM.
    """

    def __init__(self, las_path: Path, dtm_path: Path | None) -> None:
        import laspy
        las = laspy.read(str(las_path))
        self._xy = np.column_stack([
            np.array(las.x, dtype=np.float32),
            np.array(las.y, dtype=np.float32),
        ])
        self._z = np.array(las.z, dtype=np.float32)
        self._tree = cKDTree(self._xy)

        # DTM untuk ground subtraction
        self._dtm: rasterio.io.DatasetReader | None = None
        if dtm_path is not None and dtm_path.exists():
            self._dtm = rasterio.open(str(dtm_path))

    def close(self) -> None:
        if self._dtm is not None:
            self._dtm.close()

    def _ground_z(self, x: float, y: float) -> float | None:
        """Ground elevation (DTM) di titik (x, y)."""
        if self._dtm is None:
            return None
        try:
            row, col = rasterio.transform.rowcol(self._dtm.transform, x, y)
            if row < 0 or col < 0 or row >= self._dtm.height or col >= self._dtm.width:
                return None
            val = float(self._dtm.read(1, window=rasterio.windows.Window(col, row, 1, 1))[0, 0])
            if self._dtm.nodata is not None and val == float(self._dtm.nodata):
                return None
            if not math.isfinite(val):
                return None
            return val
        except Exception:
            return None

    def ndsm_at(
        self,
        x: float,
        y: float,
        radius: float = 1.5,
        percentile: float = 90.0,
    ) -> float | None:
        """
        Hitung nDSM = (Z_LAS_p90 di radius) - (DTM di titik).
        Return None jika tidak ada cukup titik.
        """
        indices = self._tree.query_ball_point([x, y], r=radius)
        if len(indices) < 3:
            return None
        nearby_z = self._z[indices]
        abs_roof_z = float(np.percentile(nearby_z, percentile))

        ground_z = self._ground_z(x, y)
        if ground_z is None:
            # Fallback: gunakan median Z seluruh titik dekat sebagai ground proxy
            ground_z = float(np.percentile(nearby_z, 5))

        ndsm = abs_roof_z - ground_z
        return max(0.0, ndsm)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _as_polygon(geom: Any) -> Polygon:
    if isinstance(geom, Polygon):
        return geom
    if isinstance(geom, MultiPolygon):
        return max(geom.geoms, key=lambda g: g.area)
    poly = make_valid(geom)
    if isinstance(poly, Polygon):
        return poly
    raise ValueError(f"Cannot convert {type(geom)} to Polygon")


def _clip_lines_typed(
    footprint: Polygon,
    lines_typed: list[LineWithType],
    snap_tol: float = 0.3,
) -> list[LineWithType]:
    """Clip rooflines ke dalam footprint + snap ke boundary."""
    buffered = footprint.buffer(snap_tol)
    result: list[LineWithType] = []
    for line, ltype in lines_typed:
        clipped = line.intersection(buffered)
        if clipped.is_empty:
            continue
        if isinstance(clipped, LineString) and clipped.length > 0.1:
            result.append((clipped, ltype))
        elif isinstance(clipped, MultiLineString):
            result.extend((g, ltype) for g in clipped.geoms if g.length > 0.1)
    return result


def _polygonize_faces(footprint: Polygon, clipped_lines: list[LineString]) -> list[Polygon]:
    """Bagi footprint menjadi face polygon menggunakan rooflines."""
    edges: list[Any] = [footprint.exterior]
    edges.extend(clipped_lines)
    network = unary_union(edges)
    faces = list(polygonize(network))

    valid: list[Polygon] = []
    for face in faces:
        if not isinstance(face, Polygon) or face.is_empty:
            continue
        overlap = footprint.intersection(face).area
        if overlap / max(face.area, 1e-9) >= 0.70:
            valid.append(face)

    return valid if valid else [footprint]


def _flat_roof_face(footprint: Polygon, z: float, to_wgs84: Transformer) -> list[dict[str, Any]]:
    exterior = list(footprint.exterior.coords)
    if len(exterior) < 4:
        return []
    if exterior[0] == exterior[-1]:
        exterior = exterior[:-1]
    vertices_wgs84: list[list[float]] = []
    for x, y in exterior:
        lon, lat = to_wgs84.transform(x, y)
        vertices_wgs84.append([float(lon), float(lat), float(z)])
    if len(vertices_wgs84) < 3:
        return []
    return [
        {
            "face_id": 0,
            "vertices_wgs84": vertices_wgs84,
            "area_m2": float(footprint.area),
        }
    ]


# ---------------------------------------------------------------------------
# nDSM helpers
# ---------------------------------------------------------------------------

def _sample_ndsm_window(
    dataset: rasterio.io.DatasetReader,
    x: float,
    y: float,
    window_px: int = 3,
) -> float | None:
    """Median nDSM dalam window (2*window_px+1)² di sekitar (x, y)."""
    try:
        row, col = rasterio.transform.rowcol(dataset.transform, x, y)
        r0 = max(0, row - window_px)
        r1 = min(dataset.height, row + window_px + 1)
        c0 = max(0, col - window_px)
        c1 = min(dataset.width, col + window_px + 1)
        if r1 <= r0 or c1 <= c0:
            return None
        data = dataset.read(1, window=rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float64)
        mask = np.isfinite(data)
        if dataset.nodata is not None:
            mask &= data != float(dataset.nodata)
        valid = data[mask]
        return float(np.median(valid)) if len(valid) > 0 else None
    except Exception:
        return None


def _fit_global_plane(
    footprint: Polygon,
    dataset: rasterio.io.DatasetReader,
    eave_z: float,
    ridge_z: float,
) -> tuple[float, float, float] | None:
    """
    Fit plane z = ax + by + c ke seluruh piksel nDSM dalam footprint.
    Digunakan sebagai fallback global untuk semua vertex dalam bangunan.
    """
    try:
        window = from_bounds(*footprint.bounds, transform=dataset.transform).round_offsets().round_lengths()
        if window.width <= 0 or window.height <= 0:
            return None
        array = dataset.read(1, window=window, boundless=True,
                             fill_value=dataset.nodata or np.nan).astype(np.float32)
        transform = dataset.window_transform(window)
        mask = geometry_mask([mapping(footprint)], out_shape=array.shape,
                             transform=transform, invert=True, all_touched=False)
        finite = np.isfinite(array) & mask
        if dataset.nodata is not None:
            finite &= array != float(dataset.nodata)
        row_idx, col_idx = np.where(finite)
        if len(row_idx) < 8:
            return None
        xs = float(transform.c) + (col_idx.astype(np.float64) + 0.5) * float(transform.a)
        ys = float(transform.f) + (row_idx.astype(np.float64) + 0.5) * float(transform.e)
        zs = array[row_idx, col_idx].astype(np.float64)
        # relax filter sedikit untuk data yang rendah
        valid = (zs >= max(eave_z * 0.5, 0.3)) & (zs <= ridge_z * 1.3)
        if np.sum(valid) < 6:
            valid = np.ones(len(zs), dtype=bool)
        if np.sum(valid) < 4:
            return None
        xs, ys, zs = xs[valid], ys[valid], zs[valid]
        n = len(xs)
        min_samples = max(4, min(int(0.3 * n), 30))
        try:
            ransac = RANSACRegressor(
                estimator=LinearRegression(),
                min_samples=min_samples,
                residual_threshold=0.5,
                max_trials=200,
                random_state=42,
            )
            ransac.fit(np.column_stack([xs, ys]), zs)
            return float(ransac.estimator_.coef_[0]), float(ransac.estimator_.coef_[1]), float(ransac.estimator_.intercept_)
        except Exception:
            lr = LinearRegression()
            lr.fit(np.column_stack([xs, ys]), zs)
            return float(lr.coef_[0]), float(lr.coef_[1]), float(lr.intercept_)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Vertex height assignment (core algorithm)
# ---------------------------------------------------------------------------

def _find_vertex_height(
    x: float,
    y: float,
    footprint: Polygon,
    clipped_typed: list[LineWithType],
    global_plane: tuple[float, float, float] | None,
    ndsm: rasterio.io.DatasetReader,
    eave_z: float,
    ridge_z: float,
    snap_tol: float = 0.4,
    las_index: "LasHeightIndex | None" = None,
) -> float:
    """
    Tentukan z vertex berdasarkan klasifikasi posisi:

    1. On building boundary                → eave_z
    2. On ridge line                       → ridge_z
    3. On hip/rake line                    → interpolasi eave_z..ridge_z
    4. Fallback                            → global RANSAC plane → nDSM window
    """
    pt = Point(x, y)
    boundary = footprint.exterior
    on_boundary = boundary.distance(pt) < snap_tol

    # Kumpulkan kontribusi z dari semua roofline yang melewati vertex ini
    candidate_z: list[float] = []
    for line, ltype in clipped_typed:
        if line.distance(pt) > snap_tol:
            continue

        if ltype == "ridge":
            candidate_z.append(ridge_z)

        elif ltype in ("hip", "rake"):
            # Tentukan endpoint mana yang di boundary (eave) dan mana di interior (ridge)
            p0 = Point(line.coords[0])
            p1 = Point(line.coords[-1])
            p0_on_bnd = boundary.distance(p0) < snap_tol
            p1_on_bnd = boundary.distance(p1) < snap_tol

            if p0_on_bnd and not p1_on_bnd:
                eave_end, ridge_end = p0, p1
            elif p1_on_bnd and not p0_on_bnd:
                eave_end, ridge_end = p1, p0
            else:
                # Kedua ujung di boundary atau keduanya di interior —
                # ini untuk rake yang ujung atasnya pada ridge yang sudah memotong boundary
                # Fallback: gunakan posisi relatif (ujung lebih dekat ke tengah = ridge)
                cx, cy = footprint.centroid.x, footprint.centroid.y
                d0 = p0.distance(Point(cx, cy))
                d1 = p1.distance(Point(cx, cy))
                if d0 < d1:
                    # p0 lebih dekat ke centroid → p0 adalah ridge end
                    eave_end, ridge_end = p1, p0
                else:
                    eave_end, ridge_end = p0, p1

            total = line.length
            if total < 0.01:
                candidate_z.append(eave_z)
                continue
            t = eave_end.distance(pt) / total
            t = max(0.0, min(1.0, t))
            z_interp = eave_z + t * (ridge_z - eave_z)
            candidate_z.append(z_interp)

    if candidate_z:
        # Ambil z tertinggi (ridge beats hip beats eave)
        return max(candidate_z)

    # Vertex hanya di boundary → eave
    if on_boundary:
        return eave_z

    # Interior vertex: coba LAS point cloud (akurasi tertinggi)
    if las_index is not None:
        z_las = las_index.ndsm_at(x, y, radius=1.5, percentile=90.0)
        if z_las is not None and eave_z * 0.4 <= z_las <= ridge_z * 1.4:
            return float(z_las)

    # Fallback: global RANSAC plane untuk bangunan
    if global_plane is not None:
        a, b, c = global_plane
        z_plane = a * x + b * y + c
        if eave_z * 0.5 <= z_plane <= ridge_z * 1.3:
            return float(z_plane)

    # Final fallback: median nDSM dalam window
    z_window = _sample_ndsm_window(ndsm, x, y, window_px=3)
    if z_window is not None and eave_z * 0.5 <= z_window <= ridge_z * 1.3:
        return float(z_window)

    return float(ridge_z)


# ---------------------------------------------------------------------------
# Per-building reconstruction
# ---------------------------------------------------------------------------

def _building_heights(
    aspect_data: dict[str, Any],
    row: Any,
    footprint: Polygon,
    ndsm: rasterio.io.DatasetReader,
) -> tuple[float, float]:
    """
    Ambil eave_z dan ridge_z.
    Priority: aspect JSON → row attributes → direct nDSM sampling.
    """
    h95 = float(aspect_data.get("height_p95", 0.0) or 0.0)
    h50 = float(aspect_data.get("height_p50", 0.0) or 0.0)

    if h95 < 2.5:
        h95 = float(getattr(row, "p95_nDSM", 0.0) or 0.0)
        h50 = float(getattr(row, "mean_nDSM", 0.0) or 0.0)

    # Jika masih tidak ada data, sample langsung dari nDSM
    if h95 < 2.5:
        try:
            from rasterio.features import geometry_mask as gm
            window = from_bounds(*footprint.bounds, transform=ndsm.transform).round_offsets().round_lengths()
            if window.width > 0 and window.height > 0:
                arr = ndsm.read(1, window=window, boundless=True,
                                fill_value=ndsm.nodata or np.nan).astype(np.float32)
                valid = arr[np.isfinite(arr)]
                if ndsm.nodata is not None:
                    valid = valid[valid != float(ndsm.nodata)]
                valid = valid[valid > 0.5]
                if len(valid) > 0:
                    h95 = float(np.percentile(valid, 95))
                    h50 = float(np.percentile(valid, 50))
        except Exception:
            pass

    ridge_z = max(h95, 3.5)
    eave_z = max(h50 * 0.75, ridge_z * 0.55, 2.0)
    eave_z = min(eave_z, ridge_z - 0.8)
    return float(eave_z), float(ridge_z)


def _reconstruct_building(
    building_id: str,
    footprint: Polygon,
    building_lines_typed: list[LineWithType],
    ndsm: rasterio.io.DatasetReader,
    eave_z: float,
    ridge_z: float,
    to_wgs84: Transformer,
    las_index: "LasHeightIndex | None" = None,
) -> list[dict[str, Any]]:
    """
    Rekonstruksi face atap untuk satu bangunan.
    Return list face dict dengan key: face_id, vertices_wgs84 [[lon,lat,z]], area_m2.
    """
    if not building_lines_typed:
        return _flat_roof_face(footprint, ridge_z, to_wgs84)

    clipped_typed = _clip_lines_typed(footprint, building_lines_typed)
    if not clipped_typed:
        return _flat_roof_face(footprint, ridge_z, to_wgs84)

    clipped_lines = [l for l, _ in clipped_typed]
    faces = _polygonize_faces(footprint, clipped_lines)
    if not faces:
        return _flat_roof_face(footprint, ridge_z, to_wgs84)

    # Global plane fallback sering terlalu berat untuk bangunan manual yang sudah punya roofline.
    # Untuk alur ini kita mengandalkan LAS / window nDSM fallback yang lebih stabil.
    global_plane = None

    result: list[dict[str, Any]] = []
    for face_id, face in enumerate(faces):
        if face.area < 1.0:
            continue

        coords = list(face.exterior.coords)
        if coords[0] == coords[-1]:
            coords = coords[:-1]

        vertices_wgs84: list[list[float]] = []
        for x, y in coords:
            z = _find_vertex_height(
                x, y, footprint, clipped_typed, global_plane, ndsm, eave_z, ridge_z,
                las_index=las_index,
            )
            # Clamp ke range yang valid
            z = max(eave_z * 0.85, min(ridge_z * 1.1, z))
            lon, lat = to_wgs84.transform(x, y)
            vertices_wgs84.append([float(lon), float(lat), float(z)])

        if len(vertices_wgs84) < 3:
            continue

        result.append({
            "face_id": face_id,
            "vertices_wgs84": vertices_wgs84,
            "area_m2": float(face.area),
        })

    return result


# ---------------------------------------------------------------------------
# Main stage
# ---------------------------------------------------------------------------

def run_roof_face_reconstruction_stage(
    config: PipelineConfig,
    run_id: str,
    overwrite: bool,
    building_ids: set[str] | None = None,
) -> dict[str, Any]:
    paths = get_required_mapping(config.values, "paths")

    manual_lines_path = _first_existing(
        [resolve_project_path(config, str(paths.get("manual_rooflines", "data/manual/rooflines.gpkg")))],
        "Manual rooflines",
    )
    buildings_path = _first_existing(
        [
            resolve_project_path(config, str(paths["roof_structure_prior"])),
            resolve_project_path(config, str(paths["validated_building_outline"])),
        ],
        "Building polygons",
    )
    ndsm_path = _find_ndsm(config, paths)
    dtm_path = _find_dtm(config, paths)
    las_path = _find_las(config)
    aspect_json_path = resolve_project_path(config, str(paths["roof_aspect_prior_json"]))

    output_json_path = resolve_project_path(
        config,
        str(paths.get("roof_face_json", f"data/runs/{run_id}/processed/roof_faces.json")),
    )
    log_dir = resolve_project_path(config, str(paths["logs"]))
    metadata_dir = resolve_project_path(config, str(paths["metadata"]))

    refuse_overwrite(output_json_path, overwrite)
    ensure_directory(output_json_path.parent)
    ensure_directory(metadata_dir)

    logger = configure_stage_logger("reconstruct-roof-faces", log_dir)

    # Load data
    lines_gdf = gpd.read_file(manual_lines_path)
    buildings_gdf = gpd.read_file(buildings_path)

    if lines_gdf.crs != buildings_gdf.crs:
        lines_gdf = lines_gdf.to_crs(buildings_gdf.crs)

    # Load aspect heights index
    aspect_index: dict[str, Any] = {}
    if aspect_json_path.exists():
        import json
        raw = json.loads(aspect_json_path.read_text(encoding="utf-8"))
        for obj in raw.get("objects", []):
            bid = str(obj.get("building_id", obj.get("object_id", "")))
            if bid:
                aspect_index[bid] = obj

    # Group lines by building_id (sertakan line_type)
    lines_by_building: dict[str, list[LineWithType]] = {}
    for _, lrow in lines_gdf.iterrows():
        bid = str(lrow.get("building_id", "") or "")
        if not bid or bid.lower() in ("none", "nan", ""):
            continue
        ltype = str(lrow.get("line_type", "unknown") or "unknown").strip().lower()
        geom = lrow.geometry
        if geom is None or geom.is_empty:
            continue
        if isinstance(geom, LineString):
            lines_by_building.setdefault(bid, []).append((geom, ltype))
        elif isinstance(geom, MultiLineString):
            for g in geom.geoms:
                lines_by_building.setdefault(bid, []).append((g, ltype))

    buildings_done = 0
    buildings_skipped = 0
    total_faces = 0
    output_buildings: dict[str, Any] = {}

    # Load LAS point cloud untuk vertex height accuracy
    las_index: LasHeightIndex | None = None
    if las_path is not None:
        logger.info("Loading LAS point cloud", extra={"path": str(las_path)})
        try:
            las_index = LasHeightIndex(las_path, dtm_path)
            logger.info("LAS KD-tree built", extra={"dtm": str(dtm_path) if dtm_path else "none"})
        except Exception as exc:
            logger.warning("LAS load failed, falling back to nDSM raster", extra={"error": str(exc)})
            las_index = None
    else:
        logger.warning("LAS not found, using nDSM raster only")

    try:
        with rasterio.open(ndsm_path) as ndsm:
            if buildings_gdf.crs != ndsm.crs:
                bld_ndsm = buildings_gdf.to_crs(ndsm.crs)
            else:
                bld_ndsm = buildings_gdf

            to_wgs84 = Transformer.from_crs(str(bld_ndsm.crs), "EPSG:4326", always_xy=True)

            for raw_row in bld_ndsm.itertuples():
                building_id = str(getattr(raw_row, "building_id", getattr(raw_row, "object_id", "")))
                if not building_id:
                    continue
                if building_ids is not None and building_id not in building_ids:
                    continue
                try:
                    footprint = _as_polygon(raw_row.geometry)
                except Exception:
                    buildings_skipped += 1
                    continue

                aspect_data = aspect_index.get(building_id, {})
                eave_z, ridge_z = _building_heights(aspect_data, raw_row, footprint, ndsm)

                building_lines_typed = lines_by_building.get(building_id, [])
                clipped_count = len(_clip_lines_typed(footprint, building_lines_typed)) if building_lines_typed else 0
                faces = _reconstruct_building(
                    building_id, footprint, building_lines_typed, ndsm, eave_z, ridge_z,
                    to_wgs84, las_index=las_index,
                )

                if not faces:
                    buildings_skipped += 1
                    logger.warning("No faces reconstructed", extra={"building_id": building_id})
                    continue

                output_buildings[building_id] = {
                    "eave_z": eave_z,
                    "ridge_z": ridge_z,
                    "face_count": len(faces),
                    "roofline_count": len(building_lines_typed),
                    "clipped_roofline_count": clipped_count,
                    "flat_roof": bool(len(faces) == 1 and float(faces[0].get("area_m2", 0.0)) >= max(float(footprint.area) * 0.95, 1.0)),
                    "faces": faces,
                    "crs": str(bld_ndsm.crs),
                }
                buildings_done += 1
                total_faces += len(faces)
                logger.info(
                    "Faces reconstructed",
                    extra={"building_id": building_id, "faces": len(faces), "eave": round(eave_z, 1), "ridge": round(ridge_z, 1)},
                )

    finally:
        if las_index is not None:
            las_index.close()

    payload: dict[str, Any] = {
        "status": "success" if buildings_done > 0 else "empty",
        "building_count": buildings_done,
        "building_skipped": buildings_skipped,
        "total_face_count": total_faces,
        "manual_rooflines_path": str(manual_lines_path),
        "ndsm_path": str(ndsm_path),
        "buildings": output_buildings,
    }
    write_json(output_json_path, payload)
    write_stage_metadata(
        metadata_dir,
        "reconstruct-roof-faces",
        [str(manual_lines_path), str(buildings_path), str(ndsm_path)],
        [str(output_json_path)],
        {"run_id": run_id, "building_count": buildings_done, "face_count": total_faces},
        [],
    )
    logger.info(
        "Roof face reconstruction complete",
        extra={"buildings": buildings_done, "faces": total_faces},
    )
    return {
        "building_count": buildings_done,
        "building_skipped": buildings_skipped,
        "total_face_count": total_faces,
        "roof_face_json": str(output_json_path),
    }
