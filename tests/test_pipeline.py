"""End-to-end check: synthetic DEM -> hexagon grid -> GeoPackage."""

import pytest

gpd = pytest.importorskip("geopandas")
pytest.importorskip("rasterio")

from hexterrain.aggregator import generate_hexagonal_grid, process_hex_grid
from hexterrain.sample_data import make_sample_dem


def test_hex_grid_covers_bounds():
    grid = generate_hexagonal_grid((0.0, 0.0, 1000.0, 1000.0), 100.0, "EPSG:32631")
    assert len(grid) > 0
    minx, miny, maxx, maxy = grid.total_bounds
    assert minx <= 0.0 and miny <= 0.0 and maxx >= 1000.0 and maxy >= 1000.0


def test_pipeline_writes_geopackage(tmp_path):
    dem = make_sample_dem(str(tmp_path / "dem.tif"))
    out = tmp_path / "grid.gpkg"

    hex_gdf, graph = process_hex_grid(dem_path=dem, hex_size=200.0, output_path=str(out))

    assert out.exists()
    for column in ("z_mean", "z_min", "z_max", "slope_mean", "move_cost"):
        assert column in hex_gdf.columns
    assert hex_gdf["z_mean"].dropna().between(250.0, 450.0).all()
    assert graph is not None and graph.number_of_nodes() > 0

    reread = gpd.read_file(out, layer="hex_grid")
    assert len(reread) == len(hex_gdf)
