# Changelog

## 1.6.0

Fixes from the audit in `docs/audit-2026-12.md`.

### Grid builder (`hexterrain.aggregator`)
- Slope is computed once on the whole DEM (block by block) instead of on each
  masked hexagon, which gave about 90 degrees at every hexagon border.
- Vector coverage is the exact area share inside the hexagon shape; it no longer
  uses the hexagon's bounding box or depends on the DEM resolution.
- Roads count as 6 m wide (`road_width`); the road bonus in `move_cost` uses
  `road_length`, the road length inside the hexagon.
- New `passable` column: no DEM data, water or obstacles >= 90 %, forbidden
  zones >= 50 % are impassable. `w_forbidden` default is now 20.
- Hexagons with no DEM data are dropped (or kept as impassable with
  `keep_empty_hexes=True`) instead of getting the cheapest cost.
- A DEM in a geographic CRS or in feet is refused with a clear message.
- Each `*_path` argument takes one file or a list of files.
- The movement graph uses row/column neighbours and is saved as layer `hex_edges`.
- `compute_los` reads only the DEM pixels under the segment and defaults to the DEM CRS.
- `process_hex_grid` accepts `should_cancel` and `log` callbacks.
- New command-line options: `--water`, `--vegetation`, `--forbidden`, `--road-width`, `--no-graph`, `--keep-empty`.
- joblib and tqdm are no longer needed.

### Simulator (`hexterrain.simulation`, `hexterrain.tactical_simulator`)
- The model moved to `hexterrain.simulation`, which has no GUI code.
- Routes use the grid's `move_cost` and `passable`, so water, obstacles and
  forbidden zones are respected.
- A* uses an admissible heuristic and returns the same cost as Dijkstra.
- "Fastest" ignores threats; "safest" adds a threat penalty on top.
- Hexagons without data never produce NaN costs.
- Path smoothing only takes shortcuts through passable, no-more-costly hexagons
  (the fixed 2 km rule is gone); clicking outside the grid selects nothing.
- Line of sight and viewshed are vectorised and use the grid spacing.

### Grid builder window (`hexterrain.gui`)
- The worker thread no longer touches Tk widgets or replaces `sys.stdout`.
- All layers of each type are used; layers left as "other" are reported.
- Cancel stops the run.
