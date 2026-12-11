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
- Elevation statistics per hexagon: `z_mean`, `z_min`, `z_max`, `z_std`, and `dem_pct` (share of the hexagon with DEM data)
- Slope per hexagon: `slope_mean`, `slope_max`, computed once on the whole DEM, so hexagon borders and nodata do not distort it
- Exact coverage of each vector layer inside the hexagon shape: `road_pct`, `obstacle_pct`, `water_pct`, `vegetation_pct`, `forbidden_pct`; plus `road_length` and `dist_to_road`
- Several files per layer type (for example two water layers) are merged
- Heuristic `visibility_index` (0 to 100; an exposure score, not a viewshed)
- Weighted composite `move_cost` and a `passable` flag
- Six-neighbour movement graph, saved in the GeoPackage as layer `hex_edges`
- Line of sight on the DEM (`compute_los`)
- Reads large DEMs block by block; the GUI can cancel a run

**Tactical simulator** (`hexterrain.tactical_simulator`, model in `hexterrain.simulation`)
- Opens a grid GeoPackage and colours it by any attribute
- Uses the grid's `move_cost` and never enters `passable = 0` hexagons
- Route modes: A* and Dijkstra (same cheapest route), safest (avoids threats), fastest (ignores threats)
- Unit profiles: infantry, vehicle, heavy armour, recon (slope limit, vegetation and road modifiers)
- Threat zones and a weather modifier on movement cost
- Line-of-sight check and viewshed between hexagon centres (with earth curvature)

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
conda install -c conda-forge geopandas rasterio networkx matplotlib pyqt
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
hexterrain-build DEM HEX_SIZE_M OUTPUT [ROADS] [OBSTACLES]
                 [--roads PATH ...] [--obstacles PATH ...] [--water PATH ...]
                 [--vegetation PATH ...] [--forbidden PATH ...]
                 [--road-width M] [--no-graph] [--keep-empty]
```

The output is a GeoPackage when the path ends in `.gpkg` (layers `hex_grid` and
`hex_edges`), otherwise a Shapefile (plus `<name>_edges.shp`). The DEM must use a
projected CRS in metres (UTM, for example); a geographic CRS is refused with a
clear message. Cost weights are set in the GUI (`hexterrain-gui`) or from Python:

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

## How the movement cost works

```
move_cost = base * (1 + w_slope * slope/45 + w_road * road + w_obstacle * obstacle
                    + w_water * water + w_vegetation * vegetation + w_forbidden * forbidden)
```

Each share is between 0 and 1. `road` is the road length inside the hexagon divided
by the hexagon size, so a road crossing a hexagon gives the full bonus whatever its
width (roads are 6 m wide by default for `road_pct`). Lines and points in the other
layers count as 2 m wide.

A hexagon is **impassable** (`passable = 0`) when it has no DEM data, when water or
obstacles cover at least 90 % of it, or when forbidden zones cover at least 50 % of it.
These thresholds are parameters of `process_hex_grid()`. Hexagons with no DEM data
at all are dropped from the output unless `keep_empty_hexes=True`.

In the simulator, one step between two flat neighbours costs about their `move_cost`.
The unit profile multiplies it (vegetation, roads, time of day) and blocks hexagons
steeper than its slope limit; threat zones raise it in their radius.

## Project layout

```
hexterrain/
    aggregator.py          grid generation, attributes, movement cost, graph, LOS, export
    gui.py                 Tkinter interface for the aggregator
    simulation.py          pathfinding, line of sight and viewshed (no GUI)
    tactical_simulator.py  PyQt5 window around simulation.py
    hex_tactics_demo.py    standalone A* demo
    sample_data.py         synthetic DEM for tests and trials
tests/
    test_pipeline.py       synthetic DEM -> grid -> GeoPackage
    test_core.py           one check per problem found in docs/audit-2026-12.md
docs/
    audit-2026-12.md       audit of version 1.5 and what was fixed
CHANGELOG.md
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Notes

The core modules (`aggregator`, `simulation`) are documented and log in English;
some comments in the interfaces are still in French.
