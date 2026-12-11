"""Checks for each problem found in the December 2026 audit (see AUDIT.md)."""

import math

import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import LineString, Point, box  # noqa: E402

from hexterrain import aggregator as agg  # noqa: E402
from hexterrain.simulation import PathfindingMode, SimulationModel  # noqa: E402

CRS = "EPSG:32631"
X0, Y0 = 500000.0, 4002000.0  # top-left corner of every test DEM


def write_dem(path, array, resolution=10.0, crs=CRS, nodata=-9999.0):
    array = np.asarray(array, dtype="float32")
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
                       count=1, dtype="float32", crs=crs, nodata=nodata,
                       transform=from_origin(X0, Y0, resolution, resolution)) as dst:
        dst.write(array, 1)
    return str(path)


def plane(size=200, resolution=10.0, gradient=0.1):
    """z = 300 + gradient * x (metres), slope = atan(gradient) everywhere."""
    x = (np.arange(size) + 0.5) * resolution
    return np.tile(300.0 + gradient * x, (size, 1))


def build(tmp_path, dem, hex_size=200.0, **kwargs):
    out = str(tmp_path / "grid.gpkg")
    grid, graph = agg.process_hex_grid(dem_path=dem, hex_size=hex_size, output_path=out,
                                       log=lambda message: None, **kwargs)
    return grid, graph, out


# --- 1. slope ---------------------------------------------------------------

def test_slope_matches_plane_everywhere(tmp_path):
    dem = write_dem(tmp_path / "plane.tif", plane())
    grid, _, _ = build(tmp_path, dem)
    expected = math.degrees(math.atan(0.1))
    assert np.allclose(grid["slope_mean"], expected, atol=0.01)
    assert np.allclose(grid["slope_max"], expected, atol=0.01)


def test_slope_ignores_nodata_border(tmp_path):
    z = plane()
    z[:, :20] = -9999.0  # nodata strip on the left
    dem = write_dem(tmp_path / "plane_nodata.tif", z)
    grid, _, _ = build(tmp_path, dem)
    assert grid["slope_max"].max() < math.degrees(math.atan(0.1)) + 0.01


# --- 2. hexagons without DEM data ------------------------------------------

def test_hexagons_without_data_are_dropped_or_impassable(tmp_path):
    z = plane()
    z[:, :100] = -9999.0  # left half has no data
    dem = write_dem(tmp_path / "half.tif", z)

    dropped, _, _ = build(tmp_path, dem)
    assert dropped["z_mean"].notna().all()

    kept, graph, _ = build(tmp_path, dem, keep_empty_hexes=True)
    empty = kept["z_mean"].isna()
    assert empty.any()
    assert (kept.loc[empty, "passable"] == 0).all()
    assert kept.loc[empty, "move_cost"].isna().all()
    for hex_id in kept.loc[empty, "hex_id"]:
        assert graph.degree(hex_id) == 0


def test_geographic_crs_is_rejected(tmp_path):
    dem = write_dem(tmp_path / "wgs84.tif", plane(20), resolution=0.001, crs="EPSG:4326")
    with pytest.raises(ValueError, match="geographic"):
        build(tmp_path, dem, hex_size=0.01)


# --- 3 & 4. vector coverage -------------------------------------------------

def test_coverage_is_exact_area_share(tmp_path):
    dem = write_dem(tmp_path / "plane.tif", plane())
    water = gpd.GeoDataFrame(geometry=[box(X0 + 900, Y0 - 2000, X0 + 1100, Y0)], crs=CRS)
    grid, _, _ = build(tmp_path, dem, water_path=[water])
    true_share = grid.geometry.intersection(water.geometry[0]).area / grid.geometry.area * 100
    assert np.allclose(grid["water_pct"], true_share, atol=1e-6)


def test_road_share_does_not_depend_on_dem_resolution(tmp_path):
    road = gpd.GeoDataFrame(geometry=[LineString([(X0, Y0 - 1000), (X0 + 2000, Y0 - 1000)])], crs=CRS)
    fine = write_dem(tmp_path / "fine.tif", plane(400, 5.0), resolution=5.0)
    coarse = write_dem(tmp_path / "coarse.tif", plane(100, 20.0), resolution=20.0)
    a, _, _ = build(tmp_path, fine, roads_path=road)
    b, _, _ = build(tmp_path, coarse, roads_path=road)
    assert np.allclose(a["road_pct"].to_numpy(), b["road_pct"].to_numpy(), atol=1e-6)
    crossed = a["road_length"] > 0
    assert crossed.any()
    # A 6 m road straight across a 200 m hexagon covers about 3.5 % of it.
    assert a.loc[crossed, "road_pct"].max() == pytest.approx(6 * 200 / (200 ** 2 * math.sqrt(3) / 2) * 100, rel=0.05)


def test_several_layers_of_one_type_are_merged(tmp_path):
    dem = write_dem(tmp_path / "plane.tif", plane())
    left = gpd.GeoDataFrame(geometry=[box(X0, Y0 - 2000, X0 + 500, Y0)], crs=CRS)
    right = gpd.GeoDataFrame(geometry=[box(X0 + 1500, Y0 - 2000, X0 + 2000, Y0)], crs=CRS)
    grid, _, _ = build(tmp_path, dem, vegetation_path=[left, right])
    union = left.geometry[0].union(right.geometry[0])
    true_share = grid.geometry.intersection(union).area / grid.geometry.area * 100
    assert np.allclose(grid["vegetation_pct"], true_share, atol=1e-6)


# --- 5. cost, impassable hexagons and graph ---------------------------------

def test_deep_water_and_forbidden_zones_are_impassable(tmp_path):
    dem = write_dem(tmp_path / "plane.tif", plane())
    lake = gpd.GeoDataFrame(geometry=[box(X0 + 300, Y0 - 700, X0 + 900, Y0 - 300)], crs=CRS)
    zone = gpd.GeoDataFrame(geometry=[box(X0 + 1200, Y0 - 1700, X0 + 1800, Y0 - 1300)], crs=CRS)
    grid, graph, out = build(tmp_path, dem, water_path=lake, forbidden_path=zone)

    blocked = (grid["water_pct"] >= 90) | (grid["forbidden_pct"] >= 50)
    assert blocked.any()
    assert (grid.loc[blocked, "passable"] == 0).all()
    assert (grid.loc[~blocked, "passable"] == 1).all()
    for hex_id in grid.loc[blocked, "hex_id"]:
        assert graph.degree(hex_id) == 0

    layers = set(gpd.list_layers(out)["name"])
    assert {"hex_grid", "hex_edges"} <= layers
    edges = gpd.read_file(out, layer="hex_edges")
    assert len(edges) == graph.number_of_edges()


def test_interior_hexagons_have_six_neighbours():
    grid = agg.generate_hexagonal_grid((0, 0, 2000, 2000), 100.0, CRS)
    pairs = agg.hex_neighbour_pairs(grid)
    degree = np.bincount(pairs.ravel(), minlength=len(grid))
    assert degree.max() == 6
    centres = np.column_stack([grid.geometry.centroid.x, grid.geometry.centroid.y])
    dist = np.hypot(*(centres[pairs[:, 0]] - centres[pairs[:, 1]]).T)
    assert np.allclose(dist, 100.0)
    interior = (grid["row"] > 0) & (grid["row"] < grid["row"].max()) & \
               (grid["col"] > 0) & (grid["col"] < grid["col"].max() - 1)
    assert (degree[interior.to_numpy()] == 6).all()


def test_cancel_stops_the_pipeline(tmp_path):
    dem = write_dem(tmp_path / "plane.tif", plane())
    with pytest.raises(agg.ProcessingCancelled):
        build(tmp_path, dem, should_cancel=lambda: True)


def test_command_line(tmp_path):
    dem = write_dem(tmp_path / "plane.tif", plane())
    water = tmp_path / "water.gpkg"
    gpd.GeoDataFrame(geometry=[box(X0 + 900, Y0 - 2000, X0 + 1100, Y0)], crs=CRS).to_file(water)
    out = tmp_path / "cli.gpkg"
    agg.main([dem, "200", str(out), "--water", str(water)])
    grid = gpd.read_file(out, layer="hex_grid")
    assert grid["water_pct"].max() > 0


# --- 6. line of sight on the DEM -------------------------------------------

def test_dem_line_of_sight(tmp_path):
    z = np.full((200, 200), 300.0)
    z[:, 95:105] = 400.0  # a 100 m wall in the middle
    dem = write_dem(tmp_path / "wall.tif", z)
    left, right = Point(X0 + 200, Y0 - 1000), Point(X0 + 1800, Y0 - 1000)
    above = Point(X0 + 200, Y0 - 1000)
    visible, clearance = agg.compute_los(left, right, dem)
    assert not visible and clearance < 0
    visible, _ = agg.compute_los(above, Point(X0 + 800, Y0 - 1000), dem)
    assert visible


# --- 7. simulator -----------------------------------------------------------

def _model(tmp_path, **kwargs):
    dem = write_dem(tmp_path / "plane.tif", np.full((200, 200), 300.0))
    _, _, out = build(tmp_path, dem, **kwargs)
    model = SimulationModel()
    model.load_data(out)
    return model


def _nearest(model, x, y):
    c = model.hex_centroids
    return int(np.argmin(np.hypot(c[:, 0] - x, c[:, 1] - y)))


def test_simulator_uses_grid_cost_and_avoids_water(tmp_path):
    # A pond in the middle of flat ground: going round it is cheaper than wading.
    pond = gpd.GeoDataFrame(geometry=[box(X0 + 700, Y0 - 1300, X0 + 1300, Y0 - 700)], crs=CRS)
    model = _model(tmp_path, water_path=pond)
    a, b = _nearest(model, X0 + 300, Y0 - 1000), _nearest(model, X0 + 1700, Y0 - 1000)
    path, cost = model.find_path(a, b, PathfindingMode.DIJKSTRA)
    assert (model.gdf.iloc[path]["water_pct"] == 0).all()
    assert cost == pytest.approx(model.path_cost(path))


def test_astar_matches_dijkstra(tmp_path):
    rng = np.random.default_rng(0)
    model = _model(tmp_path)
    model.gdf["move_cost"] = rng.uniform(0.5, 5.0, len(model.gdf))
    model.build_graph()
    n = len(model.gdf)
    for _ in range(25):
        a, b = map(int, rng.integers(0, n, 2))
        pa, ca = model.find_path(a, b, PathfindingMode.ASTAR)
        pd_, cd = model.find_path(a, b, PathfindingMode.DIJKSTRA)
        assert ca == pytest.approx(cd)


def test_fastest_ignores_threats_and_safest_avoids_them(tmp_path):
    model = _model(tmp_path)
    a, b = _nearest(model, X0 + 200, Y0 - 1000), _nearest(model, X0 + 1800, Y0 - 1000)
    _, base_cost = model.find_path(a, b, PathfindingMode.DIJKSTRA)
    model.add_threat_zone(Point(X0 + 1000, Y0 - 1000), 500.0, 1.0)
    _, fast_cost = model.find_path(a, b, PathfindingMode.FASTEST)
    assert fast_cost == pytest.approx(base_cost)

    def exposure(path):
        return sum(model.get_threat_at_point(model.centroid_points[i]) for i in path)

    safe, _ = model.find_path(a, b, PathfindingMode.SAFEST)
    direct, _ = model.find_path(a, b, PathfindingMode.FASTEST)
    assert exposure(safe) < exposure(direct)


def test_vehicle_profile_blocks_only_steep_hexagons(tmp_path):
    dem = write_dem(tmp_path / "plane.tif", plane(gradient=0.25))  # 14 degrees
    _, _, out = build(tmp_path, dem)
    model = SimulationModel()
    model.load_data(out)
    model.set_profile("Vehicle")       # limit 20 degrees
    assert np.isfinite(model.node_costs()).all()
    model.set_profile("Heavy Armor")   # limit 15 degrees
    assert np.isfinite(model.node_costs()).all()
    dem = write_dem(tmp_path / "steep.tif", plane(gradient=0.3))  # 16.7 degrees
    _, _, out = build(tmp_path, dem)
    model.load_data(out)
    assert np.isnan(model.node_costs()).all()


def test_simulator_los_and_viewshed(tmp_path):
    model = _model(tmp_path)
    a, b = _nearest(model, X0 + 200, Y0 - 1000), _nearest(model, X0 + 1800, Y0 - 1000)
    assert model.check_los(a, b)[0]
    wall = (model.hex_centroids[:, 0] > X0 + 900) & (model.hex_centroids[:, 0] < X0 + 1100)
    model._z = np.where(wall, 500.0, model._z)
    assert not model.check_los(a, b)[0]
    seen = model.compute_viewshed(a, radius=1000.0)
    assert a in seen and len(seen) > 1
    assert model.get_hex_at(*model.hex_centroids[a]) == a
    assert model.get_hex_at(0.0, 0.0) is None
