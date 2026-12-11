"""
hexterrain.simulation

Pathfinding, line of sight and viewshed on a hexagon grid built by
:mod:`hexterrain.aggregator`. No GUI code here, so it can be used and tested
on its own; :mod:`hexterrain.tactical_simulator` is the window around it.

Costs
-----
The grid's ``move_cost`` (slope, water, obstacles, vegetation, forbidden
zones, roads) is the base. The unit profile adds its own vegetation and road
modifiers and its slope limit; ``passable == 0`` hexagons are never entered.
An edge between two neighbours costs the mean of their costs times the
centre distance divided by the hexagon spacing, so one flat step costs about
``move_cost``. Threat zones raise the cost in their radius (except in the
"fastest" mode).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from .aggregator import estimate_hex_size, hex_neighbour_pairs


class PathfindingMode(Enum):
    """Pathfinding modes. A* and Dijkstra return the same, cheapest route."""
    ASTAR = "A* (Optimal)"
    DIJKSTRA = "Dijkstra (Shortest)"
    SAFEST = "Safest Path"
    FASTEST = "Fastest Path"


@dataclass
class UnitProfile:
    """Unit movement profile."""
    name: str
    max_slope: float = 45.0           # degrees; steeper hexagons are impassable
    vegetation_penalty: float = 1.0   # cost multiplier in full vegetation
    road_bonus: float = 0.5           # cost multiplier on a road
    base_move_cost: float = 1.0
    threat_sensitivity: float = 1.0   # how strongly threats raise the cost
    stealth_factor: float = 1.0


@dataclass
class ThreatZone:
    """Circular threat zone; threat falls linearly to 0 at ``radius``."""
    center: Point
    radius: float
    threat_level: float  # 0.0 to 1.0
    name: str = ""


PROFILES: Dict[str, UnitProfile] = {
    "Infantry": UnitProfile("Infantry", max_slope=45.0, vegetation_penalty=1.2,
                            road_bonus=0.8, threat_sensitivity=0.8, stealth_factor=0.7),
    "Vehicle": UnitProfile("Vehicle", max_slope=20.0, vegetation_penalty=5.0,
                           road_bonus=0.2, threat_sensitivity=0.5, stealth_factor=0.3),
    "Heavy Armor": UnitProfile("Heavy Armor", max_slope=15.0, vegetation_penalty=10.0,
                               road_bonus=0.3, threat_sensitivity=0.3, stealth_factor=0.1),
    "Recon": UnitProfile("Recon", max_slope=50.0, vegetation_penalty=0.8,
                         road_bonus=0.9, threat_sensitivity=1.0, stealth_factor=0.9),
}

TIME_OF_DAY_FACTOR = {"day": 1.0, "dawn": 1.1, "dusk": 1.1, "night": 1.3}

#: Above this many hexagons the NetworkX graph (``model.graph``) is not built;
#: pathfinding works the same either way.
LARGE_MAP = 100_000

EARTH_RADIUS_EFFECTIVE = 6371000.0 * 4.0 / 3.0


class SimulationModel:
    """Hexagon grid with unit profiles, threat zones, pathfinding and line of sight."""

    def __init__(self):
        self.gdf: Optional[gpd.GeoDataFrame] = None
        self.graph: Optional[nx.Graph] = None
        self.sindex: Optional[STRtree] = None
        self.hex_centroids: Optional[np.ndarray] = None
        self.centroid_points: List[Point] = []
        self.hex_size: Optional[float] = None
        self.current_profile: UnitProfile = PROFILES["Infantry"]
        self.threat_zones: List[ThreatZone] = []
        self.weather_modifier: float = 1.0
        self.time_of_day: str = "day"

        self._pairs = np.empty((0, 2), dtype=np.int64)
        self._pair_steps = np.empty(0)       # centre distance / hex spacing
        self._indptr = np.zeros(1, dtype=np.int64)
        self._nbr = np.empty(0, dtype=np.int64)
        self._nbr_edge = np.empty(0, dtype=np.int64)
        self._node_cost = np.empty(0)       # NaN = impassable for the current profile
        self._edge_terrain = np.empty(0)
        self._edge_threat = np.empty(0)
        self._z = np.empty(0)

    # ------------------------------------------------------------------ data

    def load_data(self, gpkg_path: str, progress_callback: Optional[Callable[[str, int], None]] = None,
                  layer: Optional[str] = None):
        """Load a hexagon grid (layer ``hex_grid`` when present)."""
        self._progress(progress_callback, "Loading GeoPackage...", 10)
        if layer is None:
            try:
                names = list(gpd.list_layers(gpkg_path)["name"])
            except Exception:
                names = []
            layer = "hex_grid" if "hex_grid" in names else None
        gdf = gpd.read_file(gpkg_path, layer=layer) if layer else gpd.read_file(gpkg_path)
        self.set_grid(gdf, progress_callback)

    def set_grid(self, gdf: gpd.GeoDataFrame, progress_callback=None):
        """Use an in-memory hexagon grid."""
        self.gdf = gdf.reset_index(drop=True)
        self._progress(progress_callback, "Building spatial index...", 30)
        geoms = np.asarray(self.gdf.geometry.array, dtype=object)
        centres = shapely.centroid(geoms)
        self.centroid_points = list(centres)
        self.hex_centroids = shapely.get_coordinates(centres)
        self.sindex = STRtree(geoms)
        self.hex_size = estimate_hex_size(self.gdf)
        self._z = self._col("z_mean", np.nan)

        self._progress(progress_callback, "Finding neighbours...", 45)
        pairs = hex_neighbour_pairs(self.gdf, self.hex_size)
        self._pairs = pairs
        d = self.hex_centroids[pairs[:, 0]] - self.hex_centroids[pairs[:, 1]]
        self._pair_steps = np.hypot(d[:, 0], d[:, 1]) / self.hex_size

        # Adjacency in CSR form: for node u, neighbours _nbr[_indptr[u]:_indptr[u+1]].
        n = len(self.gdf)
        m = len(pairs)
        src = np.concatenate([pairs[:, 0], pairs[:, 1]])
        dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
        eid = np.concatenate([np.arange(m), np.arange(m)])
        order = np.argsort(src, kind="stable")
        self._nbr = dst[order]
        self._nbr_edge = eid[order]
        self._indptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=n))])

        self._progress(progress_callback, "Building movement costs...", 60)
        self.build_graph(progress_callback)
        self._progress(progress_callback, "Ready", 100)

    def _col(self, name: str, default: float) -> np.ndarray:
        if self.gdf is not None and name in self.gdf.columns:
            return pd.to_numeric(self.gdf[name], errors="coerce").to_numpy(dtype=float)
        return np.full(len(self.gdf) if self.gdf is not None else 0, default, dtype=float)

    @staticmethod
    def _progress(callback, message: str, value: int):
        if callback:
            callback(message, value)

    # -------------------------------------------------------------- profile

    def set_profile(self, profile_name: str, progress_callback=None):
        """Switch unit profile and recompute costs."""
        if profile_name in PROFILES:
            self.current_profile = PROFILES[profile_name]
            if self.gdf is not None:
                self.build_graph(progress_callback)

    def add_threat_zone(self, center: Point, radius: float, threat_level: float, name: str = ""):
        self.threat_zones.append(ThreatZone(center, radius, threat_level, name))
        if self.gdf is not None:
            self.build_graph()

    def clear_threat_zones(self):
        self.threat_zones.clear()
        if self.gdf is not None:
            self.build_graph()

    def get_threat_at_point(self, point: Point) -> float:
        """Threat level at ``point`` (0.0 to 1.0)."""
        return float(self._threat_at(np.array([[point.x, point.y]]))[0])

    def _threat_at(self, xy: np.ndarray) -> np.ndarray:
        total = np.zeros(len(xy))
        for zone in self.threat_zones:
            if zone.radius <= 0:
                continue
            dist = np.hypot(xy[:, 0] - zone.center.x, xy[:, 1] - zone.center.y)
            total += zone.threat_level * np.clip(1.0 - dist / zone.radius, 0.0, None)
        return np.minimum(total, 1.0)

    def node_costs(self) -> np.ndarray:
        """Cost of entering each hexagon for the current profile (NaN = impassable)."""
        p = self.current_profile
        n = len(self.gdf)
        slope = self._col("slope_mean", 0.0)
        veg = np.clip(np.nan_to_num(self._col("vegetation_pct", 0.0)) / 100.0, 0.0, 1.0)

        if "road_length" in self.gdf.columns:
            road = np.clip(np.nan_to_num(self._col("road_length", 0.0)) / self.hex_size, 0.0, 1.0)
        else:
            road = np.clip(np.nan_to_num(self._col("road_pct", 0.0)) / 100.0, 0.0, 1.0)

        if "move_cost" in self.gdf.columns:
            base = self._col("move_cost", np.nan)
        else:  # older grids: slope only
            base = 1.0 + np.clip(np.nan_to_num(slope), 0.0, 45.0) / 45.0

        veg_mod = 1.0 + veg * (p.vegetation_penalty - 1.0)
        terrain_mod = road * p.road_bonus + (1.0 - road) * veg_mod
        cost = base * p.base_move_cost * terrain_mod * TIME_OF_DAY_FACTOR.get(self.time_of_day, 1.0)

        passable = np.isfinite(cost) & (cost > 0)
        if "passable" in self.gdf.columns:
            passable &= self.gdf["passable"].fillna(0).to_numpy() == 1
        passable &= ~(np.nan_to_num(slope, nan=0.0) > p.max_slope)
        cost = np.where(passable, cost, np.nan)
        return cost if n else np.empty(0)

    def build_graph(self, progress_callback=None):
        """Recompute edge costs for the current profile and threats.

        Also builds ``self.graph`` (NetworkX, nodes = row positions, edge
        attribute ``weight``) for maps up to :data:`LARGE_MAP` hexagons.
        """
        self._progress(progress_callback, f"Building graph for {self.current_profile.name}...", 70)
        self._node_cost = self.node_costs()
        u, v = self._pairs[:, 0], self._pairs[:, 1]
        self._edge_terrain = (self._node_cost[u] + self._node_cost[v]) / 2.0 * self._pair_steps \
            * self.weather_modifier
        threat = self._threat_at(self.hex_centroids) if self.threat_zones else np.zeros(len(self.gdf))
        self._edge_threat = (threat[u] + threat[v]) / 2.0

        if len(self.gdf) <= LARGE_MAP:
            weights = self._edge_weights(PathfindingMode.DIJKSTRA)
            ok = np.isfinite(weights)
            graph = nx.Graph()
            graph.add_nodes_from(range(len(self.gdf)))
            graph.add_weighted_edges_from(zip(u[ok].tolist(), v[ok].tolist(), weights[ok].tolist()))
            self.graph = graph
        else:
            self.graph = None
        self._progress(progress_callback, f"Graph built: {int(np.isfinite(self._edge_terrain).sum())} edges", 100)

    def _edge_weights(self, mode: PathfindingMode) -> np.ndarray:
        if mode == PathfindingMode.FASTEST:
            return self._edge_terrain
        penalty = 1.0 + self._edge_threat * self.current_profile.threat_sensitivity * 2.0
        weights = self._edge_terrain * penalty
        if mode == PathfindingMode.SAFEST:
            weights = weights * (1.0 + self._edge_threat * 5.0)
        return weights

    # ---------------------------------------------------------- pathfinding

    def get_hex_at(self, x: float, y: float) -> Optional[int]:
        """Index of the hexagon containing (x, y), or None."""
        if self.sindex is None:
            return None
        hits = self.sindex.query(Point(x, y), predicate="intersects")
        return int(hits.min()) if len(hits) else None

    def find_path(self, start_idx: int, end_idx: int,
                  mode: PathfindingMode = PathfindingMode.ASTAR) -> Optional[Tuple[List[int], float]]:
        """Cheapest route for ``mode``: (list of hexagon indices, total cost), or None.

        A* uses an admissible heuristic, so it returns the same cost as
        Dijkstra while exploring fewer hexagons.
        """
        if self.gdf is None:
            return None
        weights = self._edge_weights(mode)
        return self._search(int(start_idx), int(end_idx), weights, use_heuristic=(mode == PathfindingMode.ASTAR))

    def find_path_implicit(self, start_idx: int, end_idx: int,
                           mode: PathfindingMode = PathfindingMode.ASTAR) -> Optional[Tuple[List[int], float]]:
        """Kept for compatibility; same as :meth:`find_path`."""
        return self.find_path(start_idx, end_idx, mode)

    def _search(self, start: int, goal: int, weights: np.ndarray,
                use_heuristic: bool) -> Optional[Tuple[List[int], float]]:
        n = len(self.gdf)
        if not (0 <= start < n and 0 <= goal < n):
            return None
        if not (np.isfinite(self._node_cost[start]) and np.isfinite(self._node_cost[goal])):
            return None
        if start == goal:
            return [start], 0.0

        h_scale = 0.0
        if use_heuristic:
            finite = np.isfinite(weights) & (self._pair_steps > 0)
            if finite.any():
                # Cheapest cost per unit of straight-line distance on the map.
                h_scale = float(np.min(weights[finite] / (self._pair_steps[finite] * self.hex_size)))
        goal_xy = self.hex_centroids[goal]

        def h(node: int) -> float:
            if h_scale == 0.0:
                return 0.0
            dx, dy = self.hex_centroids[node] - goal_xy
            return h_scale * math.hypot(dx, dy)

        g = {start: 0.0}
        came_from: Dict[int, int] = {}
        closed = set()
        heap = [(h(start), 0.0, start)]
        indptr, nbr, nbr_edge = self._indptr, self._nbr, self._nbr_edge
        while heap:
            _, g_cur, cur = heapq.heappop(heap)
            if cur in closed:
                continue
            if cur == goal:
                path = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                path.reverse()
                return path, g_cur
            closed.add(cur)
            for k in range(indptr[cur], indptr[cur + 1]):
                w = weights[nbr_edge[k]]
                if not np.isfinite(w):
                    continue
                nxt = int(nbr[k])
                if nxt in closed:
                    continue
                cand = g_cur + float(w)
                if cand < g.get(nxt, math.inf):
                    g[nxt] = cand
                    came_from[nxt] = cur
                    heapq.heappush(heap, (cand + h(nxt), cand, nxt))
        return None

    def path_cost(self, path: List[int], mode: PathfindingMode = PathfindingMode.DIJKSTRA) -> float:
        """Cost of following ``path`` (consecutive neighbours) in ``mode``."""
        weights = self._edge_weights(mode)
        lookup = {(int(a), int(b)): k for k, (a, b) in enumerate(self._pairs)}
        total = 0.0
        for a, b in zip(path[:-1], path[1:]):
            k = lookup.get((min(a, b), max(a, b)))
            if k is None or not np.isfinite(weights[k]):
                return math.inf
            total += float(weights[k])
        return total

    def smooth_path(self, path: List[int]) -> List[int]:
        """Drop waypoints where a straight line is no worse.

        A shortcut from waypoint i to j is taken only if every hexagon the
        straight line crosses is passable and no more costly than the most
        costly hexagon of the original route between i and j.
        """
        if len(path) <= 2:
            return list(path)
        smoothed = [path[0]]
        i = 0
        while i < len(path) - 1:
            for j in range(len(path) - 1, i, -1):
                if j == i + 1 or self._has_direct_path(path[i], path[j], path[i:j + 1]):
                    smoothed.append(path[j])
                    i = j
                    break
        return smoothed

    def _has_direct_path(self, start_idx: int, end_idx: int, route: Optional[List[int]] = None) -> bool:
        if start_idx == end_idx:
            return True
        line = LineString([self.hex_centroids[start_idx], self.hex_centroids[end_idx]])
        crossed = self.sindex.query(line, predicate="intersects")
        costs = self._node_cost[crossed]
        if not np.all(np.isfinite(costs)):
            return False
        limit = np.nanmax(self._node_cost[route]) if route else np.nanmax(self._node_cost[[start_idx, end_idx]])
        return bool(np.all(costs <= limit + 1e-9))

    # ------------------------------------------------------- line of sight

    def _hex_index_of_points(self, xy: np.ndarray) -> np.ndarray:
        """Hexagon index for each point (-1 outside the grid)."""
        out = np.full(len(xy), -1, dtype=np.int64)
        if len(xy) == 0:
            return out
        pts = shapely.points(xy)
        p_idx, h_idx = self.sindex.query(pts, predicate="intersects")
        # A point on a shared edge may hit two hexagons; keep the first.
        first = np.unique(p_idx, return_index=True)[1]
        out[p_idx[first]] = h_idx[first]
        return out

    def _blocked(self, observer: int, targets: np.ndarray, observer_height: float,
                 target_height: float) -> np.ndarray:
        """True where the sight line from ``observer`` to each target is blocked."""
        obs_xy = self.hex_centroids[observer]
        tgt_xy = self.hex_centroids[targets]
        dist = np.hypot(*(tgt_xy - obs_xy).T)
        n_samples = max(int(math.ceil(dist.max() / (self.hex_size / 4.0))) + 1, 2) if len(dist) else 2
        t = np.linspace(0.0, 1.0, n_samples)[1:-1]
        if t.size == 0:
            return np.zeros(len(targets), dtype=bool)

        xs = obs_xy[0] + (tgt_xy[:, 0:1] - obs_xy[0]) * t[None, :]
        ys = obs_xy[1] + (tgt_xy[:, 1:2] - obs_xy[1]) * t[None, :]
        hexes = self._hex_index_of_points(np.column_stack([xs.ravel(), ys.ravel()])).reshape(xs.shape)
        terrain = np.where(hexes >= 0, self._z[np.clip(hexes, 0, None)], np.nan)
        ignore = (hexes == observer) | (hexes == targets[:, None]) | (hexes < 0)
        terrain = np.where(ignore, np.nan, terrain)

        start_z = self._z[observer] + observer_height
        end_z = self._z[targets] + target_height
        d = dist[:, None] * t[None, :]
        drop_target = dist ** 2 / (2.0 * EARTH_RADIUS_EFFECTIVE)
        drop = d ** 2 / (2.0 * EARTH_RADIUS_EFFECTIVE)
        ray = start_z + (end_z - drop_target - start_z)[:, None] * t[None, :]
        with np.errstate(invalid="ignore"):
            return np.any((terrain - drop) > ray, axis=1)

    def check_los(self, start_idx: int, end_idx: int, observer_height: float = 2.0,
                  target_height: float = 1.0) -> Tuple[bool, List[Tuple[float, float]]]:
        """Line of sight between two hexagon centres, using hexagon mean elevations.

        Accounts for earth curvature (4/3 earth radius). Returns
        ``(is_visible, ray_points)``. For pixel-level accuracy use
        :func:`hexterrain.aggregator.compute_los` on the DEM.
        """
        p1, p2 = self.hex_centroids[start_idx], self.hex_centroids[end_idx]
        n = max(int(math.hypot(*(p2 - p1)) / 10.0) + 2, 2)
        ray = list(zip(np.linspace(p1[0], p2[0], n), np.linspace(p1[1], p2[1], n)))
        if start_idx == end_idx or not (np.isfinite(self._z[start_idx]) and np.isfinite(self._z[end_idx])):
            return start_idx == end_idx, ray
        blocked = self._blocked(int(start_idx), np.array([int(end_idx)]), observer_height, target_height)
        return (not bool(blocked[0])), ray

    def compute_viewshed(self, observer_idx: int, radius: Optional[float] = None,
                         observer_height: float = 2.0, target_height: float = 1.0) -> List[int]:
        """Indices of hexagons visible from ``observer_idx`` within ``radius`` metres.

        Default radius: 10 hexagons. All sight lines are checked together.
        """
        if radius is None:
            radius = 10.0 * self.hex_size
        observer_idx = int(observer_idx)
        centre = self.centroid_points[observer_idx]
        candidates = self.sindex.query(centre.buffer(radius), predicate="intersects")
        candidates = candidates[candidates != observer_idx]
        candidates = candidates[np.isfinite(self._z[candidates])]
        visible = [observer_idx]
        if len(candidates) and np.isfinite(self._z[observer_idx]):
            # Process in chunks to bound memory on large radii.
            for chunk in np.array_split(candidates, max(1, len(candidates) // 2000 + 1)):
                blocked = self._blocked(observer_idx, chunk, observer_height, target_height)
                visible.extend(int(i) for i in chunk[~blocked])
        return visible
