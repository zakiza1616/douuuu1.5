# hexterrain

[![tests](https://github.com/zakiza1616/douuuu1.5/actions/workflows/tests.yml/badge.svg)](https://github.com/zakiza1616/douuuu1.5/actions/workflows/tests.yml)

Hexagonal terrain analysis and tactical pathfinding.

`hexterrain` turns a digital elevation model (DEM) and optional vector layers
(roads, obstacles, water, vegetation, no-go zones) into a hexagon grid. Each
hexagon carries terrain attributes and a movement cost. The grid is saved as a
GeoPackage, which the tactical simulator opens to plan and compare routes.

```
DEM (.tif) + vector layers ──► hexterrain.aggregator ──► grid.gpkg ──► hexterrain.tactical_simulator
                               (CLI or Tkinter GUI)                     (PyQt5, A*, threats, unit profiles)
```

## Features

**Grid builder** (`hexterrain.aggregator`, `hexterrain.gui`)
- Hexagon grid over the DEM extent, at a size you choose in metres
- Elevation statistics per hexagon: `z_mean`, `z_min`, `z_max`, `z_std`
- Slope per hexagon: `slope_mean`, `slope_max`
- Coverage of each vector layer: `road_pct`, `obstacle_pct`, `water_pct`, `vegetation_pct`, `forbidden_pct`, and `dist_to_road`
- Heuristic `visibility_index` (0 to 100)
- Weighted composite `move_cost`
- Movement graph (NetworkX) and a simple line-of-sight check between hexagon centres
- Parallel processing with a progress bar for large grids

**Tactical simulator** (`hexterrain.tactical_simulator`)
- Opens a grid GeoPackage and colours it by any attribute
- Route modes: A*, Dijkstra, safest, fastest
- Unit profiles: infantry, vehicle, heavy armour, recon
- Threat zones and a weather modifier on movement cost
- Line-of-sight check and route profile

**Demo** (`hexterrain.hex_tactics_demo`): standalone A* on a generated hexagon map, no data needed.

## Installation

Python 3.9 or newer. The grid builder interface uses Tkinter, which comes with Python on
Windows and macOS (on Linux, install `python3-tk`). Rasterio and GeoPandas install most easily from conda-forge
on Windows; pip works on Linux and macOS.

```bash
git clone https://github.com/zakiza1616/douuuu1.5.git
cd douuuu1.5
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e .
```

Or with conda:

```bash
conda install -c conda-forge geopandas rasterio networkx joblib tqdm matplotlib pyqt
pip install -e . --no-deps
```

## Quick start

```bash
# 1. Make a small synthetic DEM (two hills and a valley, 2 km x 2 km)
python -m hexterrain.sample_data sample_dem.tif

# 2. Build a grid of 200 m hexagons
hexterrain-build sample_dem.tif 200 grid.gpkg

# 3. Open it in the simulator with "Load Map (GPKG)"
hexterrain-sim
```

Without installing the package, run the modules from the repository folder:
`python -m hexterrain.aggregator ...`, `python -m hexterrain.gui`,
`python -m hexterrain.tactical_simulator`, `python -m hexterrain.hex_tactics_demo`.

## Command line

```
hexterrain-build <dem_path> <hex_size_m> <output_path> [roads_path] [obstacles_path]
```

The output is a GeoPackage when the path ends in `.gpkg`, otherwise a Shapefile.
The DEM must use a projected CRS in metres (UTM, for example). Water, vegetation,
no-go layers and the cost weights are set in the GUI (`hexterrain-gui`) or by
calling `process_hex_grid()` from Python:

```python
from hexterrain.aggregator import process_hex_grid

grid, graph = process_hex_grid(
    dem_path="dem.tif",
    hex_size=200,
    output_path="grid.gpkg",
    roads_path="roads.shp",
    water_path="water.shp",
    w_slope=1.0, w_road=-0.8, w_water=50.0,
)
```

## Project layout

```
hexterrain/
    aggregator.py          grid generation, attributes, movement cost, graph, LOS, export
    gui.py                 Tkinter interface for the aggregator
    tactical_simulator.py  PyQt5 route planning on a grid GeoPackage
    hex_tactics_demo.py    standalone A* demo
    sample_data.py         synthetic DEM for tests and trials
tests/
    test_pipeline.py       synthetic DEM -> grid -> GeoPackage
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Notes

Code comments and log messages are in French.
