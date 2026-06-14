from __future__ import annotations

from typing import Any

from rasterio.transform import Affine
from shapely.geometry import MultiPolygon, Polygon
from shapely.validation import make_valid


def compactness(area_m2: float, perimeter_m: float) -> float:
    if area_m2 <= 0.0 or perimeter_m <= 0.0:
        return 0.0
    return float((4.0 * 3.141592653589793 * area_m2) / (perimeter_m * perimeter_m))


def rectangularity(area_m2: float, rectangle_area_m2: float) -> float:
    if area_m2 <= 0.0 or rectangle_area_m2 <= 0.0:
        return 0.0
    return float(area_m2 / rectangle_area_m2)


def mask_transform(tile_metadata: dict[str, Any]) -> Affine:
    min_x, min_y, max_x, max_y = [float(value) for value in tile_metadata["bounds"]]
    width = int(tile_metadata["width"])
    height = int(tile_metadata["height"])
    pixel_width = (max_x - min_x) / float(width)
    pixel_height = (max_y - min_y) / float(height)
    return Affine(pixel_width, 0.0, min_x, 0.0, -pixel_height, max_y)


def as_polygon(geometry: Any) -> Polygon:
    valid_geometry = make_valid(geometry)
    if isinstance(valid_geometry, Polygon):
        return valid_geometry
    if isinstance(valid_geometry, MultiPolygon):
        return max(list(valid_geometry.geoms), key=lambda item: item.area)
    if hasattr(valid_geometry, "geoms"):
        polygons = [item for item in valid_geometry.geoms if isinstance(item, Polygon)]
        if polygons:
            return max(polygons, key=lambda item: item.area)
    raise ValueError(f"Geometry cannot be converted to a polygon: {geometry.geom_type}")
