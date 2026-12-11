"""
hexterrain.aggregator

Build a hexagonal terrain grid from a DEM and optional vector layers.

Pipeline (:func:`process_hex_grid`):

1. Pointy-top hexagonal grid over the DEM extent (``hex_size`` = distance
   between the centres of two neighbouring hexagons, in metres).
2. Elevation statistics (z_mean, z_min, z_max, z_std) and slope statistics
   (slope_mean, slope_max) per hexagon. Slope is computed once on the full
   DEM, block by block, so hexagon borders and nodata never distort it.
3. Coverage of each vector layer (roads, obstacles, water, vegetation,
   forbidden zones) as an exact percentage of the hexagon area.
4. Distance to the nearest road and a heuristic visibility index.
5. Movement cost and a ``passable`` flag (no DEM data, deep water, solid
   obstacles and forbidden zones are impassable).
6. Six-neighbour movement graph, saved next to the grid as ``hex_edges``.

A DEM line-of-sight function (:func:`compute_los`) is also provided.
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Callable, Optional, Sequence, Tuple, Union

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pyproj
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.windows import Window
from shapely.geometry import Point
from shapely.strtree import STRtree

#: A vector layer can be given as a path, several paths, or a GeoDataFrame.
LayerInput = Union[None, str, os.PathLike, gpd.GeoDataFrame,
                   Sequence[Union[str, os.PathLike, gpd.GeoDataFrame]]]

ProgressHook = Optional[Callable[[int, int], None]]

SQRT3 = math.sqrt(3.0)


class ProcessingCancelled(Exception):
    """Raised when ``should_cancel()`` returns True during processing."""


def _check_cancel(should_cancel: Optional[Callable[[], bool]]) -> None:
    if should_cancel is not None and should_cancel():
        raise ProcessingCancelled("Processing cancelled by the user")


def _emit(log: Optional[Callable[[str], None]], message: str) -> None:
    if log is not None:
        log(message)
    else:
        print(message)


def ensure_projected_crs(crs) -> pyproj.CRS:
    """Return ``crs`` as a pyproj CRS, or raise if it is not projected in metres.

    Hexagon sizes, slopes and distances are all computed in CRS units, so a
    geographic CRS (degrees) or a CRS in feet would give wrong results.
    """
    if crs is None:
        raise ValueError("The DEM has no coordinate reference system (CRS).")
    proj_crs = pyproj.CRS.from_user_input(crs)
    if proj_crs.is_geographic:
        raise ValueError(
            f"The DEM CRS ({proj_crs.name}) is geographic (degrees). "
            "Reproject the DEM to a projected CRS in metres, for example UTM."
        )
    units = {axis.unit_name.lower() for axis in proj_crs.axis_info}
    if units and not units <= {"metre", "meter", "m"}:
        raise ValueError(
            f"The DEM CRS ({proj_crs.name}) uses {', '.join(sorted(units))}. "
            "Reproject the DEM to a CRS in metres."
        )
    return proj_crs


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

def generate_hexagonal_grid(bounds: Tuple[float, float, float, float],
                            hex_size: float,
                            crs) -> gpd.GeoDataFrame:
    """Generate a pointy-top hexagonal grid covering ``bounds``.

    Rows are ``hex_size * sqrt(3) / 2`` apart and odd rows are shifted right
    by half a hexagon ("odd-r" layout). Each hexagon gets ``hex_id``
    (``hex_RRRRR_CCCCC``), ``row`` and ``col``; rows and columns are what
    :func:`hex_neighbour_pairs` uses to find neighbours.
    """
    if hex_size <= 0:
        raise ValueError("hex_size must be positive")

    minx, miny, maxx, maxy = bounds
    dx = hex_size
    dy = hex_size * SQRT3 / 2.0
    radius = hex_size / SQRT3

    rows, cols, cx, cy = [], [], [], []
    r = 0
    while miny + r * dy < maxy + dy:
        y = miny + r * dy
        x0 = minx + (hex_size / 2.0 if r % 2 else 0.0)
        n_cols = int(math.floor((maxx + dx - x0) / dx - 1e-9)) + 1
        c = np.arange(max(n_cols, 0))
        rows.append(np.full(c.size, r))
        cols.append(c)
        cx.append(x0 + c * dx)
        cy.append(np.full(c.size, y))
        r += 1

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    cx = np.concatenate(cx)
    cy = np.concatenate(cy)

    angles = -np.pi / 2.0 + np.pi / 3.0 * np.arange(6)
    vx = cx[:, None] + radius * np.cos(angles)[None, :]
    vy = cy[:, None] + radius * np.sin(angles)[None, :]
    polygons = shapely.polygons(np.stack([vx, vy], axis=-1))

    hex_ids = [f"hex_{r:05d}_{c:05d}" for r, c in zip(rows, cols)]
    return gpd.GeoDataFrame(
        {"hex_id": hex_ids, "row": rows.astype("int32"), "col": cols.astype("int32")},
        geometry=gpd.GeoSeries(polygons, crs=crs),
        crs=crs,
    )


# ---------------------------------------------------------------------------
# Terrain (DEM + slope)
# ---------------------------------------------------------------------------

def compute_slope_array(dem_array: np.ndarray,
                        transform: rasterio.Affine,
                        resolution: Optional[float] = None) -> np.ndarray:
    """Slope in degrees for each pixel of ``dem_array``.

    Nodata must already be NaN; pixels next to nodata get NaN instead of a
    huge artificial slope. Pixel sizes come from ``transform`` unless
    ``resolution`` is given.
    """
    dem = np.asarray(dem_array, dtype="float64")
    if resolution is not None:
        xres = yres = float(resolution)
    else:
        xres, yres = abs(transform.a), abs(transform.e)
    if dem.ndim != 2 or min(dem.shape) < 2:
        return np.where(np.isfinite(dem), 0.0, np.nan)
    dz_dy, dz_dx = np.gradient(dem, yres, xres)
    return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))


def _read_float(src, window: Window) -> np.ndarray:
    data = src.read(1, window=window, masked=True)
    return np.ma.filled(data.astype("float64"), np.nan)


def aggregate_terrain_attributes(hex_gdf: gpd.GeoDataFrame,
                                 dem_path: str,
                                 progress_hook: ProgressHook = None,
                                 should_cancel: Optional[Callable[[], bool]] = None,
                                 block_pixels: int = 4_000_000) -> gpd.GeoDataFrame:
    """Add elevation and slope statistics per hexagon.

    The DEM is read in blocks of rows (with a one-row halo so slope is right
    at block borders), hexagon ids are burned into each block and the
    statistics are accumulated with ``bincount``. Each DEM pixel counts for
    the hexagon that contains its centre. Hexagons smaller than a pixel take
    the value of the pixel under their centre.

    Added columns: z_mean, z_min, z_max, z_std, slope_mean, slope_max and
    dem_pct (share of the hexagon area with valid DEM data, 0-100).
    """
    result = hex_gdf.copy()
    n = len(result)

    with rasterio.open(dem_path) as src:
        hexes = result
        if result.crs is not None and src.crs is not None and result.crs != src.crs:
            hexes = result.to_crs(src.crs)
        geoms = np.asarray(hexes.geometry.array, dtype=object)
        tree = STRtree(geoms)
        height, width = src.height, src.width
        pixel_area = abs(src.transform.a * src.transform.e)

        count = np.zeros(n)
        z_sum = np.zeros(n)
        z_sq = np.zeros(n)
        z_min = np.full(n, np.inf)
        z_max = np.full(n, -np.inf)
        s_count = np.zeros(n)
        s_sum = np.zeros(n)
        s_max = np.full(n, -np.inf)
        cells = np.zeros(n)
        z_ref = None

        block = max(1, int(block_pixels // max(width, 1)))
        starts = list(range(0, height, block))
        for b, r0 in enumerate(starts):
            _check_cancel(should_cancel)
            r1 = min(height, r0 + block)
            h0, h1 = max(0, r0 - 1), min(height, r1 + 1)
            data = _read_float(src, Window(0, h0, width, h1 - h0))
            slope = compute_slope_array(data, src.transform)
            data = data[r0 - h0: r1 - h0]
            slope = slope[r0 - h0: r1 - h0]

            window = Window(0, r0, width, r1 - r0)
            candidates = tree.query(shapely.box(*rasterio.windows.bounds(window, src.transform)))
            if len(candidates):
                ids = rasterize(
                    ((geoms[i], int(i)) for i in candidates),
                    out_shape=data.shape,
                    transform=src.window_transform(window),
                    fill=-1,
                    all_touched=False,
                    dtype="int32",
                )
                inside = ids >= 0
                cells += np.bincount(ids[inside], minlength=n)

                valid = inside & np.isfinite(data)
                if valid.any():
                    vid, z = ids[valid], data[valid]
                    if z_ref is None:
                        z_ref = float(z[0])
                    zc = z - z_ref
                    count += np.bincount(vid, minlength=n)
                    z_sum += np.bincount(vid, zc, minlength=n)
                    z_sq += np.bincount(vid, zc * zc, minlength=n)
                    np.minimum.at(z_min, vid, z)
                    np.maximum.at(z_max, vid, z)

                svalid = inside & np.isfinite(slope)
                if svalid.any():
                    sid, s = ids[svalid], slope[svalid]
                    s_count += np.bincount(sid, minlength=n)
                    s_sum += np.bincount(sid, s, minlength=n)
                    np.maximum.at(s_max, sid, s)

            if progress_hook:
                progress_hook(b + 1, len(starts))

        # Hexagons smaller than a pixel: use the pixel under the centre.
        tiny = np.flatnonzero(cells == 0)
        if tiny.size:
            for i, c in zip(tiny, shapely.centroid(geoms[tiny])):
                row, col = rasterio.transform.rowcol(src.transform, c.x, c.y)
                if not (0 <= row < height and 0 <= col < width):
                    continue
                r0, c0 = max(0, row - 1), max(0, col - 1)
                patch = _read_float(src, Window(c0, r0, min(width, col + 2) - c0, min(height, row + 2) - r0))
                value = patch[row - r0, col - c0]
                if not np.isfinite(value):
                    continue
                if z_ref is None:
                    z_ref = float(value)
                count[i] = 1
                z_sum[i] = value - z_ref
                z_sq[i] = (value - z_ref) ** 2
                z_min[i] = z_max[i] = value
                s = compute_slope_array(patch, src.transform)[row - r0, col - c0]
                if np.isfinite(s):
                    s_count[i] = 1
                    s_sum[i] = s_max[i] = s

    has = count > 0
    safe = np.where(has, count, 1.0)
    mean_c = np.where(has, z_sum / safe, np.nan)
    var = np.where(has, z_sq / safe - np.nan_to_num(mean_c) ** 2, np.nan)
    shas = s_count > 0
    result["z_mean"] = mean_c + (z_ref or 0.0)
    result["z_min"] = np.where(has, z_min, np.nan)
    result["z_max"] = np.where(has, z_max, np.nan)
    result["z_std"] = np.sqrt(np.clip(var, 0.0, None))
    result["slope_mean"] = np.where(shas, s_sum / np.where(shas, s_count, 1.0), np.nan)
    result["slope_max"] = np.where(shas, s_max, np.nan)
    expected = np.maximum(shapely.area(geoms) / pixel_area, 1.0)
    result["dem_pct"] = np.clip(count / expected * 100.0, 0.0, 100.0)
    return result


# ---------------------------------------------------------------------------
# Vector layers
# ---------------------------------------------------------------------------

def _read_layers(layer: LayerInput, crs) -> Optional[np.ndarray]:
    """Read one or several vector layers and return their geometries in ``crs``."""
    if layer is None:
        return None
    items = [layer] if isinstance(layer, (str, os.PathLike, gpd.GeoDataFrame)) else list(layer)
    parts = []
    for item in items:
        if item is None or (isinstance(item, str) and not item):
            continue
        frame = item if isinstance(item, gpd.GeoDataFrame) else gpd.read_file(item)
        if frame.empty:
            continue
        if frame.crs is None:
            frame = frame.set_crs(crs)
        elif crs is not None and frame.crs != crs:
            frame = frame.to_crs(crs)
        parts.append(np.asarray(frame.geometry.array, dtype=object))
    if not parts:
        return None
    geoms = np.concatenate(parts)
    geoms = geoms[~(shapely.is_missing(geoms) | shapely.is_empty(geoms))]
    return shapely.make_valid(geoms) if len(geoms) else None


def _area_features(geoms: np.ndarray, line_width: float) -> np.ndarray:
    """Give lines and points an area (``line_width`` wide) so they can cover hexagons."""
    geoms = np.asarray(geoms, dtype=object)
    out = geoms.copy()
    thin = shapely.get_dimensions(geoms) < 2
    if thin.any():
        if line_width and line_width > 0:
            out[thin] = shapely.buffer(geoms[thin], line_width / 2.0, cap_style="flat")
        else:
            out[thin] = None
    out = out[~shapely.is_missing(out)]
    return out[~shapely.is_empty(out)]


def vector_coverage(hex_geoms: Sequence,
                    features: Sequence,
                    line_width: float = 2.0,
                    progress_hook: ProgressHook = None,
                    should_cancel: Optional[Callable[[], bool]] = None) -> np.ndarray:
    """Percentage (0-100) of each hexagon covered by ``features``.

    The area is computed exactly from the geometries, inside the true
    hexagon shape, so it does not depend on the DEM resolution. Overlapping
    features are merged so they are not counted twice. Lines and points are
    buffered to ``line_width`` metres first.
    """
    hex_geoms = np.asarray(hex_geoms, dtype=object)
    n = len(hex_geoms)
    coverage = np.zeros(n)
    feats = _area_features(features, line_width)
    if n == 0 or len(feats) == 0:
        return coverage

    tree = STRtree(feats)

    # Hexagons lying fully inside one feature are 100 % covered.
    within_h, _ = tree.query(hex_geoms, predicate="within")
    full = np.zeros(n, dtype=bool)
    full[within_h] = True
    coverage[full] = 100.0

    h_idx, f_idx = tree.query(hex_geoms, predicate="intersects")
    keep = ~full[h_idx]
    h_idx, f_idx = h_idx[keep], f_idx[keep]
    if len(h_idx) == 0:
        return coverage

    order = np.argsort(h_idx, kind="stable")
    h_idx, f_idx = h_idx[order], f_idx[order]
    pieces = shapely.intersection(hex_geoms[h_idx], feats[f_idx])
    unique_h, starts, counts = np.unique(h_idx, return_index=True, return_counts=True)
    areas = np.zeros(len(unique_h))
    single = counts == 1
    areas[single] = shapely.area(pieces[starts[single]])
    multi = np.flatnonzero(~single)
    for k, j in enumerate(multi):
        if k % 256 == 0:
            _check_cancel(should_cancel)
            if progress_hook:
                progress_hook(k, len(multi))
        areas[j] = shapely.area(shapely.union_all(pieces[starts[j]: starts[j] + counts[j]]))
    if progress_hook:
        progress_hook(len(multi), len(multi))

    coverage[unique_h] = np.clip(areas / shapely.area(hex_geoms[unique_h]) * 100.0, 0.0, 100.0)
    return coverage


def aggregate_vector_layer(hex_gdf: gpd.GeoDataFrame,
                           dem_path: Optional[str] = None,
                           vector_path: LayerInput = None,
                           vector_gdf: Optional[gpd.GeoDataFrame] = None,
                           column_name: str = "coverage_pct",
                           progress_hook: ProgressHook = None,
                           line_width: float = 2.0,
                           should_cancel: Optional[Callable[[], bool]] = None) -> gpd.GeoDataFrame:
    """Add ``column_name`` = % of each hexagon covered by a vector layer.

    ``vector_path`` may be one path or a list of paths; their features are
    merged. ``dem_path`` is accepted for backward compatibility and unused.
    """
    result = hex_gdf.copy()
    feats = _read_layers(vector_gdf if vector_gdf is not None else vector_path, result.crs)
    if feats is None:
        result[column_name] = 0.0
        return result
    geoms = np.asarray(result.geometry.array, dtype=object)
    result[column_name] = vector_coverage(geoms, feats, line_width=line_width,
                                          progress_hook=progress_hook, should_cancel=should_cancel)
    return result


def compute_road_fraction(hex_gdf: gpd.GeoDataFrame,
                          roads_path: LayerInput = None,
                          roads_gdf: Optional[gpd.GeoDataFrame] = None,
                          dem_path: Optional[str] = None,
                          progress_hook: ProgressHook = None,
                          road_width: float = 6.0) -> gpd.GeoDataFrame:
    """Add ``road_pct``: % of each hexagon covered by roads ``road_width`` metres wide."""
    return aggregate_vector_layer(hex_gdf, vector_path=roads_path, vector_gdf=roads_gdf,
                                  column_name="road_pct", progress_hook=progress_hook,
                                  line_width=road_width)


def compute_obstacle_fraction(hex_gdf: gpd.GeoDataFrame,
                              obstacles_path: LayerInput = None,
                              obstacles_gdf: Optional[gpd.GeoDataFrame] = None,
                              line_width: float = 2.0) -> gpd.GeoDataFrame:
    """Add ``obstacle_pct``: % of each hexagon covered by obstacles."""
    return aggregate_vector_layer(hex_gdf, vector_path=obstacles_path, vector_gdf=obstacles_gdf,
                                  column_name="obstacle_pct", line_width=line_width)


def compute_nearest_distance(hex_gdf: gpd.GeoDataFrame,
                             vector_path: LayerInput,
                             column_name: str = "dist_to_feature") -> gpd.GeoDataFrame:
    """Add the distance (metres) from each hexagon centre to the nearest feature."""
    result = hex_gdf.copy()
    feats = _read_layers(vector_path, result.crs)
    if feats is None or len(feats) == 0:
        result[column_name] = np.nan
        return result
    centres = shapely.centroid(np.asarray(result.geometry.array, dtype=object))
    (input_idx, _), dist = STRtree(feats).query_nearest(centres, return_distance=True, all_matches=False)
    distances = np.full(len(result), np.nan)
    distances[input_idx] = dist
    result[column_name] = distances
    return result


def _column(gdf: pd.DataFrame, name: str) -> pd.Series:
    if name in gdf.columns:
        return gdf[name].fillna(0.0).astype(float)
    return pd.Series(0.0, index=gdf.index)


def compute_visibility_index(hex_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add a heuristic ``visibility_index`` (0-100).

    This is a quick exposure score, not a line-of-sight viewshed:
    ``0.6 * relative elevation + 0.3 * (1 - vegetation) + 0.1 * (1 - obstacles)``.
    Hexagons without elevation get NaN.
    """
    result = hex_gdf.copy()
    z = result["z_mean"]
    z_lo, z_hi = z.min(), z.max()
    if pd.isna(z_lo) or pd.isna(z_hi) or z_hi == z_lo:
        z_norm = pd.Series(0.5, index=result.index).where(z.notna())
    else:
        z_norm = (z - z_lo) / (z_hi - z_lo)
    veg = _column(result, "vegetation_pct") / 100.0
    obs = _column(result, "obstacle_pct") / 100.0
    score = z_norm * 0.6 + (1.0 - veg) * 0.3 + (1.0 - obs) * 0.1
    result["visibility_index"] = np.clip(score * 100.0, 0.0, 100.0)
    return result


# ---------------------------------------------------------------------------
# Movement cost and graph
# ---------------------------------------------------------------------------

def compute_move_cost(hex_gdf: gpd.GeoDataFrame,
                      base_cost: float = 1.0,
                      w_slope: float = 1.0,
                      w_road: float = -0.8,
                      w_obstacle: float = 5.0,
                      w_water: float = 50.0,
                      w_vegetation: float = 1.5,
                      w_forbidden: float = 20.0,
                      water_impassable_pct: float = 90.0,
                      obstacle_impassable_pct: float = 90.0,
                      forbidden_impassable_pct: float = 50.0,
                      max_slope: Optional[float] = None,
                      hex_size: Optional[float] = None) -> gpd.GeoDataFrame:
    """Add ``move_cost`` and ``passable`` (1 = can be entered, 0 = cannot).

    ``move_cost = base * (1 + w_slope * slope/45 + w_road * road + w_obstacle * obstacle
    + w_water * water + w_vegetation * vegetation + w_forbidden * forbidden)``,
    each share between 0 and 1, with a floor of 0.1.

    The road share is the length of road inside the hexagon divided by
    ``hex_size`` (column ``road_length``, capped at 1): a road crossing the
    hexagon gives the full bonus whatever its width. Without ``road_length``
    the area share ``road_pct`` is used.

    A hexagon is impassable when it has no DEM data, when water, obstacles or
    forbidden zones cover at least the given percentage of it, or when its
    mean slope exceeds ``max_slope`` (if set). Hexagons without DEM data get
    ``move_cost`` = NaN.
    """
    result = hex_gdf.copy()
    index = result.index
    has_data = result["z_mean"].notna() if "z_mean" in result.columns else pd.Series(True, index=index)
    slope = result["slope_mean"].fillna(0.0) if "slope_mean" in result.columns else pd.Series(0.0, index=index)
    road = road_share(result, hex_size)
    obstacle = np.clip(_column(result, "obstacle_pct") / 100.0, 0.0, 1.0)
    water = np.clip(_column(result, "water_pct") / 100.0, 0.0, 1.0)
    vegetation = np.clip(_column(result, "vegetation_pct") / 100.0, 0.0, 1.0)
    forbidden = np.clip(_column(result, "forbidden_pct") / 100.0, 0.0, 1.0)

    cost = base_cost * (1.0 + w_slope * np.clip(slope / 45.0, 0.0, 1.0) + w_road * road
                        + w_obstacle * obstacle + w_water * water + w_vegetation * vegetation
                        + w_forbidden * forbidden)
    cost = np.maximum(cost, 0.1)

    passable = (has_data
                & (water * 100.0 < water_impassable_pct)
                & (obstacle * 100.0 < obstacle_impassable_pct)
                & (forbidden * 100.0 < forbidden_impassable_pct))
    if max_slope is not None:
        passable &= slope <= max_slope

    result["move_cost"] = cost.where(has_data)
    result["passable"] = passable.astype("int8")
    return result


def road_share(hex_gdf: pd.DataFrame, hex_size: Optional[float] = None) -> pd.Series:
    """Share (0-1) of a hexagon's crossing that can be done on a road."""
    if "road_length" in hex_gdf.columns and len(hex_gdf):
        spacing = hex_size or estimate_hex_size(hex_gdf)
        return np.clip(_column(hex_gdf, "road_length") / spacing, 0.0, 1.0)
    return np.clip(_column(hex_gdf, "road_pct") / 100.0, 0.0, 1.0)


def estimate_hex_size(hex_gdf: gpd.GeoDataFrame) -> float:
    """Centre spacing of a regular hexagon grid, from the median hexagon area."""
    area = float(np.median(hex_gdf.geometry.area))
    return math.sqrt(2.0 * area / SQRT3)


def hex_neighbour_pairs(hex_gdf: gpd.GeoDataFrame, hex_size: Optional[float] = None) -> np.ndarray:
    """(m, 2) array of positional index pairs (i < j) of neighbouring hexagons.

    Uses the ``row``/``col`` columns when present, otherwise centre distances.
    """
    n = len(hex_gdf)
    if n == 0:
        return np.empty((0, 2), dtype=np.int64)
    if {"row", "col"} <= set(hex_gdf.columns):
        rows = hex_gdf["row"].to_numpy(dtype=np.int64)
        cols = hex_gdf["col"].to_numpy(dtype=np.int64)
        k = int(cols.max()) + 2
        index = pd.Index(rows * k + cols)
        odd = rows % 2 == 1
        # Three "forward" neighbours per hexagon in the odd-r layout; the
        # other three are found from the neighbour's side.
        candidates = [
            (rows, cols + 1),
            (rows + 1, np.where(odd, cols, cols - 1)),
            (rows + 1, np.where(odd, cols + 1, cols)),
        ]
        src = np.arange(n)
        found = []
        for nr, nc in candidates:
            j = index.get_indexer(nr * k + nc)
            ok = (j >= 0) & (nc >= 0)
            found.append(np.stack([src[ok], j[ok]], axis=1))
        pairs = np.concatenate(found)
    else:
        centres = shapely.centroid(np.asarray(hex_gdf.geometry.array, dtype=object))
        spacing = hex_size or estimate_hex_size(hex_gdf)
        a, b = STRtree(centres).query(centres, predicate="dwithin", distance=spacing * 1.1)
        pairs = np.stack([a, b], axis=1)[a != b]
    pairs = np.sort(pairs, axis=1)
    return np.unique(pairs, axis=0)


def movement_edges(hex_gdf: gpd.GeoDataFrame, hex_size: Optional[float] = None) -> pd.DataFrame:
    """Edges between neighbouring passable hexagons: positions i, j, distance, weight.

    ``weight`` = mean move_cost of the two hexagons x centre distance (metres).
    """
    n = len(hex_gdf)
    pairs = hex_neighbour_pairs(hex_gdf, hex_size)
    xy = shapely.get_coordinates(shapely.centroid(np.asarray(hex_gdf.geometry.array, dtype=object)))
    cost = hex_gdf["move_cost"].to_numpy(dtype=float) if "move_cost" in hex_gdf.columns else np.ones(n)
    passable = hex_gdf["passable"].to_numpy() if "passable" in hex_gdf.columns else np.ones(n, dtype=int)
    i, j = pairs[:, 0], pairs[:, 1]
    ok = (passable[i] == 1) & (passable[j] == 1) & np.isfinite(cost[i]) & np.isfinite(cost[j])
    i, j = i[ok], j[ok]
    dist = np.hypot(xy[i, 0] - xy[j, 0], xy[i, 1] - xy[j, 1])
    return pd.DataFrame({"i": i, "j": j, "distance": dist, "weight": (cost[i] + cost[j]) / 2.0 * dist})


def build_movement_graph(hex_gdf: gpd.GeoDataFrame, hex_size: Optional[float] = None,
                         edges: Optional[pd.DataFrame] = None) -> nx.Graph:
    """Six-neighbour movement graph.

    Nodes are ``hex_id`` with attributes x, y, move_cost and passable. Edges
    join neighbouring passable hexagons (see :func:`movement_edges`).
    """
    if edges is None:
        edges = movement_edges(hex_gdf, hex_size)
    n = len(hex_gdf)
    xy = shapely.get_coordinates(shapely.centroid(np.asarray(hex_gdf.geometry.array, dtype=object)))
    ids = hex_gdf["hex_id"].to_numpy() if "hex_id" in hex_gdf.columns else np.arange(n)
    cost = hex_gdf["move_cost"].to_numpy(dtype=float) if "move_cost" in hex_gdf.columns else np.ones(n)
    passable = hex_gdf["passable"].to_numpy() if "passable" in hex_gdf.columns else np.ones(n, dtype=int)

    graph = nx.Graph()
    graph.add_nodes_from(
        (ids[k], {"x": float(xy[k, 0]), "y": float(xy[k, 1]),
                  "move_cost": float(cost[k]), "passable": int(passable[k])})
        for k in range(n)
    )
    graph.add_weighted_edges_from(
        (ids[a], ids[b], float(w)) for a, b, w in zip(edges["i"], edges["j"], edges["weight"])
    )
    return graph


def _edges_frame(hex_gdf: gpd.GeoDataFrame, edges: pd.DataFrame) -> gpd.GeoDataFrame:
    xy = shapely.get_coordinates(shapely.centroid(np.asarray(hex_gdf.geometry.array, dtype=object)))
    i, j = edges["i"].to_numpy(), edges["j"].to_numpy()
    ids = hex_gdf["hex_id"].to_numpy()
    return gpd.GeoDataFrame(
        {"from_id": ids[i], "to_id": ids[j],
         "distance": edges["distance"].to_numpy(), "weight": edges["weight"].to_numpy()},
        geometry=gpd.GeoSeries(shapely.linestrings(np.stack([xy[i], xy[j]], axis=1)), crs=hex_gdf.crs),
        crs=hex_gdf.crs,
    )


# ---------------------------------------------------------------------------
# Line of sight on the DEM
# ---------------------------------------------------------------------------

def compute_los(hex_center_a: Point,
                hex_center_b: Point,
                dem_path: str,
                observer_height: float = 1.7,
                target_height: float = 1.7,
                sample_distance: Optional[float] = None,
                source_crs=None) -> Tuple[bool, float]:
    """Line of sight between two points on the DEM.

    Points are in the DEM CRS unless ``source_crs`` is given. The terrain is
    sampled every ``sample_distance`` metres (default: one pixel), reading
    only the part of the DEM under the segment. Returns
    ``(is_visible, min_clearance)``: the smallest height of the sight line
    above the terrain, negative when the view is blocked.
    """
    with rasterio.open(dem_path) as src:
        ax, ay, bx, by = hex_center_a.x, hex_center_a.y, hex_center_b.x, hex_center_b.y
        if source_crs is not None and pyproj.CRS.from_user_input(source_crs) != pyproj.CRS.from_user_input(src.crs):
            transformer = pyproj.Transformer.from_crs(source_crs, src.crs, always_xy=True)
            ax, ay = transformer.transform(ax, ay)
            bx, by = transformer.transform(bx, by)

        total = math.hypot(bx - ax, by - ay)
        step = sample_distance or min(abs(src.transform.a), abs(src.transform.e))
        n = max(int(math.ceil(total / step)) + 1, 2)
        xs = np.linspace(ax, bx, n)
        ys = np.linspace(ay, by, n)

        rows, cols = rasterio.transform.rowcol(src.transform, xs, ys)
        rows = np.asarray(rows, dtype=int)
        cols = np.asarray(cols, dtype=int)
        r0, r1 = max(int(rows.min()), 0), min(int(rows.max()), src.height - 1)
        c0, c1 = max(int(cols.min()), 0), min(int(cols.max()), src.width - 1)
        heights = np.full(n, np.nan)
        if r0 <= r1 and c0 <= c1:
            block = _read_float(src, Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1))
            inside = (rows >= r0) & (rows <= r1) & (cols >= c0) & (cols <= c1)
            heights[inside] = block[rows[inside] - r0, cols[inside] - c0]

    if not (np.isfinite(heights[0]) and np.isfinite(heights[-1])):
        return False, 0.0
    obs = heights[0] + observer_height
    tgt = heights[-1] + target_height
    line = obs + (tgt - obs) * np.linspace(0.0, 1.0, n)
    clearance = line[1:-1] - heights[1:-1]
    clearance = clearance[np.isfinite(clearance)]
    if clearance.size == 0:
        return True, float(min(observer_height, target_height))
    min_clearance = float(clearance.min())
    return min_clearance >= 0.0, min_clearance


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def _stage_hook(progress_callback, stage: str) -> ProgressHook:
    if progress_callback is None:
        return None
    return lambda completed, total: progress_callback(stage, completed, total)


def _has_layer(layer: LayerInput) -> bool:
    if layer is None:
        return False
    if isinstance(layer, (str, os.PathLike)):
        return bool(str(layer))
    if isinstance(layer, gpd.GeoDataFrame):
        return True
    return any(_has_layer(item) for item in layer)


def process_hex_grid(dem_path: str,
                     hex_size: float,
                     output_path: str,
                     roads_path: LayerInput = None,
                     obstacles_path: LayerInput = None,
                     water_path: LayerInput = None,
                     vegetation_path: LayerInput = None,
                     forbidden_path: LayerInput = None,
                     base_cost: float = 1.0,
                     w_slope: float = 1.0,
                     w_road: float = -0.8,
                     w_obstacle: float = 5.0,
                     w_water: float = 50.0,
                     w_vegetation: float = 1.5,
                     w_forbidden: float = 20.0,
                     build_graph: bool = True,
                     progress_callback: Optional[Callable[[str, int, int], None]] = None,
                     road_width: float = 6.0,
                     line_width: float = 2.0,
                     water_impassable_pct: float = 90.0,
                     obstacle_impassable_pct: float = 90.0,
                     forbidden_impassable_pct: float = 50.0,
                     keep_empty_hexes: bool = False,
                     should_cancel: Optional[Callable[[], bool]] = None,
                     log: Optional[Callable[[str], None]] = None,
                     ) -> Tuple[gpd.GeoDataFrame, Optional[nx.Graph]]:
    """Full pipeline: grid, terrain, vector layers, cost, graph, export.

    Each ``*_path`` may be one path or a list of paths (merged). Hexagons
    with no DEM data are dropped unless ``keep_empty_hexes`` is True, in
    which case they are kept as impassable. When ``build_graph`` is True the
    movement graph is returned and saved as layer ``hex_edges`` (GeoPackage)
    or as ``<name>_edges.shp`` (Shapefile).

    ``should_cancel`` is polled regularly; when it returns True the run stops
    with :class:`ProcessingCancelled`. ``log`` receives progress messages
    (default: print).
    """
    _emit(log, "Step 1: reading the DEM and generating the hexagon grid...")
    with rasterio.open(dem_path) as src:
        bounds = src.bounds
        crs = src.crs
    ensure_projected_crs(crs)

    hex_gdf = generate_hexagonal_grid(bounds, hex_size, crs)
    _emit(log, f"  -> {len(hex_gdf)} hexagons")
    if len(hex_gdf) > 1_000_000:
        _emit(log, f"  Warning: {len(hex_gdf):,} hexagons; consider a larger hex_size.")
    _check_cancel(should_cancel)

    _emit(log, "Step 2: elevation and slope per hexagon...")
    hex_gdf = aggregate_terrain_attributes(hex_gdf, dem_path,
                                           progress_hook=_stage_hook(progress_callback, "DEM & slope"),
                                           should_cancel=should_cancel)
    empty = hex_gdf["z_mean"].isna()
    if empty.any() and not keep_empty_hexes:
        hex_gdf = hex_gdf.loc[~empty].reset_index(drop=True)
        _emit(log, f"  -> dropped {int(empty.sum())} hexagons with no DEM data")

    layers = [
        ("road_pct", roads_path, road_width, "roads"),
        ("obstacle_pct", obstacles_path, line_width, "obstacles"),
        ("water_pct", water_path, line_width, "water"),
        ("vegetation_pct", vegetation_path, line_width, "vegetation"),
        ("forbidden_pct", forbidden_path, line_width, "forbidden zones"),
    ]
    for step, (column, layer, width, label) in enumerate(layers, start=1):
        _check_cancel(should_cancel)
        if _has_layer(layer):
            _emit(log, f"Step 3.{step}: coverage of {label} ({column})...")
            hex_gdf = aggregate_vector_layer(hex_gdf, vector_path=layer, column_name=column,
                                             progress_hook=_stage_hook(progress_callback, column),
                                             line_width=width, should_cancel=should_cancel)
        else:
            hex_gdf[column] = 0.0

    if _has_layer(roads_path):
        hex_gdf["road_length"] = hex_gdf["road_pct"] / 100.0 * hex_gdf.geometry.area / road_width
        _emit(log, "Step 4: distance to the nearest road...")
        hex_gdf = compute_nearest_distance(hex_gdf, roads_path, column_name="dist_to_road")
    else:
        hex_gdf["road_length"] = 0.0
        hex_gdf["dist_to_road"] = np.nan

    hex_gdf = compute_visibility_index(hex_gdf)

    _emit(log, "Step 5: movement cost...")
    hex_gdf = compute_move_cost(
        hex_gdf, base_cost=base_cost, w_slope=w_slope, w_road=w_road, w_obstacle=w_obstacle,
        w_water=w_water, w_vegetation=w_vegetation, w_forbidden=w_forbidden,
        water_impassable_pct=water_impassable_pct, obstacle_impassable_pct=obstacle_impassable_pct,
        forbidden_impassable_pct=forbidden_impassable_pct, hex_size=hex_size,
    )
    _check_cancel(should_cancel)

    graph = None
    edges = None
    if build_graph:
        _emit(log, "Step 6: movement graph...")
        edges = movement_edges(hex_gdf, hex_size)
        graph = build_movement_graph(hex_gdf, hex_size, edges=edges)
        _emit(log, f"  -> {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    _emit(log, f"Step 7: writing {output_path}...")
    if os.path.exists(output_path):
        os.remove(output_path)
    if str(output_path).lower().endswith(".gpkg"):
        hex_gdf.to_file(output_path, driver="GPKG", layer="hex_grid")
        if edges is not None and len(edges):
            _edges_frame(hex_gdf, edges).to_file(output_path, driver="GPKG", layer="hex_edges")
    else:
        hex_gdf.to_file(output_path, driver="ESRI Shapefile")
        if edges is not None and len(edges):
            stem, _ = os.path.splitext(output_path)
            _edges_frame(hex_gdf, edges).to_file(f"{stem}_edges.shp", driver="ESRI Shapefile")
    _emit(log, "  -> done")
    return hex_gdf, graph


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Command line: ``hexterrain-build DEM HEX_SIZE OUTPUT [ROADS] [OBSTACLES] [options]``."""
    parser = argparse.ArgumentParser(
        prog="hexterrain-build",
        description="Build a hexagonal terrain grid (GeoPackage) from a DEM and vector layers.",
    )
    parser.add_argument("dem", help="DEM GeoTIFF in a projected CRS (metres)")
    parser.add_argument("hex_size", type=float, help="distance between hexagon centres, in metres")
    parser.add_argument("output", help="output .gpkg (or .shp)")
    parser.add_argument("roads", nargs="?", help="roads layer (optional)")
    parser.add_argument("obstacles", nargs="?", help="obstacles layer (optional)")
    parser.add_argument("--roads", dest="more_roads", nargs="+", default=[], metavar="PATH",
                        help="road layers (in addition to the positional one)")
    parser.add_argument("--obstacles", dest="more_obstacles", nargs="+", default=[], metavar="PATH")
    parser.add_argument("--water", nargs="+", default=[], metavar="PATH")
    parser.add_argument("--vegetation", nargs="+", default=[], metavar="PATH")
    parser.add_argument("--forbidden", nargs="+", default=[], metavar="PATH")
    parser.add_argument("--road-width", type=float, default=6.0, help="road width in metres (default 6)")
    parser.add_argument("--no-graph", action="store_true", help="do not build or save the movement graph")
    parser.add_argument("--keep-empty", action="store_true",
                        help="keep hexagons with no DEM data, marked impassable")
    args = parser.parse_args(argv)

    roads = [p for p in [args.roads, *args.more_roads] if p]
    obstacles = [p for p in [args.obstacles, *args.more_obstacles] if p]
    hex_gdf, graph = process_hex_grid(
        dem_path=args.dem, hex_size=args.hex_size, output_path=args.output,
        roads_path=roads or None, obstacles_path=obstacles or None,
        water_path=args.water or None, vegetation_path=args.vegetation or None,
        forbidden_path=args.forbidden or None, road_width=args.road_width,
        build_graph=not args.no_graph, keep_empty_hexes=args.keep_empty,
    )
    print(f"\nDone: {len(hex_gdf)} hexagons, {int(hex_gdf['passable'].sum())} passable")
    if graph is not None:
        print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")


if __name__ == "__main__":
    main()
