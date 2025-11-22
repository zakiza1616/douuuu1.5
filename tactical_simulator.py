"""
Professional Tactical Pathfinding Simulator
Enhanced with advanced pathfinding algorithms, threat modeling, and modern UI.
"""

import sys
import os
import time
import heapq
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass
from enum import Enum
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString, Polygon
from shapely.strtree import STRtree
import networkx as nx

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QComboBox, QDockWidget, QFileDialog,
    QMessageBox, QGroupBox, QProgressBar, QTextEdit, QSpinBox,
    QSlider, QCheckBox, QDoubleSpinBox, QFrame
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import QColor, QPalette, QFont, QIcon

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.collections import PatchCollection, PolyCollection
import matplotlib.cm as cm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ==========================================
# 1. Enhanced Simulation Model
# ==========================================


class PathfindingMode(Enum):
    """Pathfinding algorithm modes."""
    ASTAR = "A* (Optimal)"
    DIJKSTRA = "Dijkstra (Shortest)"
    SAFEST = "Safest Path"
    FASTEST = "Fastest Path"


@dataclass
class UnitProfile:
    """Enhanced unit movement profile with terrain modifiers."""
    name: str
    max_slope: float = 45.0
    vegetation_penalty: float = 1.0
    road_bonus: float = 0.5
    base_move_cost: float = 1.0
    threat_sensitivity: float = 1.0  # How much to avoid threats
    stealth_factor: float = 1.0  # Stealth capability


@dataclass
class ThreatZone:
    """Threat zone definition."""
    center: Point
    radius: float
    threat_level: float  # 0.0 to 1.0
    name: str = ""


PROFILES = {
    "Infantry": UnitProfile("Infantry", max_slope=45.0, vegetation_penalty=1.2, 
                           road_bonus=0.8, threat_sensitivity=0.8, stealth_factor=0.7),
    "Vehicle": UnitProfile("Vehicle", max_slope=20.0, vegetation_penalty=5.0, 
                          road_bonus=0.2, threat_sensitivity=0.5, stealth_factor=0.3),
    "Heavy Armor": UnitProfile("Heavy Armor", max_slope=15.0, vegetation_penalty=10.0, 
                               road_bonus=0.3, threat_sensitivity=0.3, stealth_factor=0.1),
    "Recon": UnitProfile("Recon", max_slope=50.0, vegetation_penalty=0.8, 
                        road_bonus=0.9, threat_sensitivity=1.0, stealth_factor=0.9)
}


class SimulationModel:
    """Enhanced simulation model with advanced pathfinding and threat modeling."""
    
    def __init__(self):
        self.gdf: Optional[gpd.GeoDataFrame] = None
        self.graph: Optional[nx.Graph] = None
        self.sindex: Optional[STRtree] = None
        self.hex_centroids: np.ndarray = None
        self.centroid_points: List[Point] = []
        self.current_profile: UnitProfile = PROFILES["Infantry"]
        
        # Cached attribute arrays
        self._slope_cache: Optional[np.ndarray] = None
        self._veg_cache: Optional[np.ndarray] = None
        self._road_cache: Optional[np.ndarray] = None
        
        # Threat zones
        self.threat_zones: List[ThreatZone] = []
        
        # Weather/time modifiers
        self.weather_modifier: float = 1.0
        self.time_of_day: str = "day"  # day, night, dawn, dusk
        
    def set_profile(self, profile_name: str, progress_callback=None):
        """Switch unit profile and rebuild graph if needed."""
        if profile_name in PROFILES:
            self.current_profile = PROFILES[profile_name]
            if self.gdf is not None:
                self.build_graph(progress_callback)
    
    def add_threat_zone(self, center: Point, radius: float, threat_level: float, name: str = ""):
        """Add a threat zone to the simulation."""
        self.threat_zones.append(ThreatZone(center, radius, threat_level, name))
    
    def clear_threat_zones(self):
        """Clear all threat zones."""
        self.threat_zones.clear()
    
    def get_threat_at_point(self, point: Point) -> float:
        """Get threat level at a given point (0.0 to 1.0)."""
        total_threat = 0.0
        for zone in self.threat_zones:
            distance = point.distance(zone.center)
            if distance <= zone.radius:
                # Linear falloff
                threat_factor = 1.0 - (distance / zone.radius)
                total_threat += zone.threat_level * threat_factor
        
        return min(total_threat, 1.0)
    
    def load_data(self, gpkg_path: str, progress_callback=None):
        """Load hex grid from GeoPackage with optimized I/O."""
        if progress_callback:
            progress_callback("Loading GeoPackage...", 10)
        
        try:
            import pyogrio
            engine = 'pyogrio'
        except ImportError:
            engine = 'fiona'
        
        try:
            self.gdf = gpd.read_file(gpkg_path, engine=engine)
        except Exception as e:
            if engine == 'pyogrio':
                self.gdf = gpd.read_file(gpkg_path)
            else:
                raise e
        
        if progress_callback:
            progress_callback("Building Spatial Index...", 30)
        
        centroids = self.gdf.geometry.centroid
        self.centroid_points = list(centroids)
        self.hex_centroids = np.array([[p.x, p.y] for p in centroids])
        self.sindex = STRtree(self.gdf.geometry)
        
        # Cache attributes
        self._slope_cache = self.gdf.get('slope_mean', pd.Series(0, index=self.gdf.index)).values
        self._veg_cache = self.gdf.get('vegetation_pct', pd.Series(0, index=self.gdf.index)).values
        self._road_cache = self.gdf.get('road_pct', pd.Series(0, index=self.gdf.index)).values
        
        if len(self.gdf) > 100000:
            if progress_callback:
                progress_callback("Large map detected. Skipping initial graph build.", 100)
        else:
            if progress_callback:
                progress_callback("Building Movement Graph...", 50)
            self.build_graph(progress_callback)
        
        if progress_callback:
            progress_callback("Ready", 100)
    
    def build_graph(self, progress_callback=None):
        """Optimized graph building with threat awareness."""
        self.graph = nx.Graph()
        
        if progress_callback:
            progress_callback(f"Building Graph for {self.current_profile.name}...", 20)
        
        num_nodes = len(self.gdf)
        node_data = {
            idx: {
                'z_mean': self.gdf.iloc[idx].get('z_mean', 0.0),
                'geometry': self.gdf.iloc[idx].geometry
            }
            for idx in range(num_nodes)
        }
        self.graph.add_nodes_from(node_data.items())
        
        if progress_callback:
            progress_callback(f"Building Graph for {self.current_profile.name}...", 50)
        
        pairs = self.sindex.query(self.gdf.geometry, predicate='touches')
        
        if progress_callback:
            progress_callback(f"Building Graph for {self.current_profile.name}...", 70)
        
        costs = np.array([self._calculate_cost_fast(idx) for idx in range(num_nodes)])
        
        edges_to_add = []
        num_pairs = pairs.shape[1]
        for i in range(num_pairs):
            u = pairs[0, i]
            v = pairs[1, i]
            if u < v:
                cost_u = costs[u]
                cost_v = costs[v]
                
                if cost_u is not None and cost_v is not None:
                    # Include threat in edge weight
                    threat_u = self.get_threat_at_point(self.centroid_points[u])
                    threat_v = self.get_threat_at_point(self.centroid_points[v])
                    avg_threat = (threat_u + threat_v) / 2.0
                    
                    # Threat penalty based on unit sensitivity
                    threat_penalty = 1.0 + (avg_threat * self.current_profile.threat_sensitivity * 2.0)
                    
                    weight = (cost_u + cost_v) / 2.0 * threat_penalty * self.weather_modifier
                    edges_to_add.append((u, v, {'weight': weight}))
        
        self.graph.add_edges_from(edges_to_add)
        
        if progress_callback:
            progress_callback(f"Graph built: {len(edges_to_add)} edges", 100)
    
    def _calculate_cost_fast(self, idx: int) -> Optional[float]:
        """Fast cost calculation with weather/time modifiers."""
        slope = self._slope_cache[idx] if self._slope_cache is not None else 0
        veg = self._veg_cache[idx] if self._veg_cache is not None else 0
        road = self._road_cache[idx] if self._road_cache is not None else 0
        
        if slope > self.current_profile.max_slope:
            return None
        
        cost = self.current_profile.base_move_cost
        
        if road > 50:
            cost *= self.current_profile.road_bonus
        else:
            cost *= (1.0 + (veg / 100.0) * (self.current_profile.vegetation_penalty - 1.0))
        
        cost *= (1.0 + (slope / 45.0))
        
        # Time of day modifier (night is harder)
        if self.time_of_day == "night":
            cost *= 1.3
        elif self.time_of_day == "dawn" or self.time_of_day == "dusk":
            cost *= 1.1
        
        return cost
    
    def get_hex_at(self, x: float, y: float) -> Optional[int]:
        """Fast hex lookup using spatial index."""
        if self.sindex is None:
            return None
        
        point = Point(x, y)
        result = self.sindex.query_nearest([point])
        
        if result.shape[1] == 0:
            return None
        
        idx = result[1][0]
        geom = self.gdf.geometry.iloc[idx]
        
        if geom.distance(point) < 1000.0:
            return idx
        return None
    
    def find_path(self, start_idx: int, end_idx: int, 
                  mode: PathfindingMode = PathfindingMode.ASTAR) -> Optional[Tuple[List[int], float]]:
        """Find path using selected algorithm."""
        if self.graph is None:
            return self.find_path_implicit(start_idx, end_idx, mode)
        
        try:
            if mode == PathfindingMode.ASTAR:
                def heuristic(u, v):
                    p1 = self.centroid_points[u]
                    p2 = self.centroid_points[v]
                    return p1.distance(p2)
                
                path = nx.astar_path(self.graph, start_idx, end_idx, 
                                    heuristic=heuristic, weight='weight')
                cost = nx.path_weight(self.graph, path, weight='weight')
                return path, cost
            
            elif mode == PathfindingMode.DIJKSTRA:
                path = nx.shortest_path(self.graph, start_idx, end_idx, weight='weight')
                cost = nx.path_weight(self.graph, path, weight='weight')
                return path, cost
            
            elif mode == PathfindingMode.SAFEST:
                # Modify graph temporarily to prioritize low-threat paths
                return self._find_safest_path(start_idx, end_idx)
            
            elif mode == PathfindingMode.FASTEST:
                # Prioritize speed over safety
                return self._find_fastest_path(start_idx, end_idx)
            
        except nx.NetworkXNoPath:
            return None
    
    def _find_safest_path(self, start_idx: int, end_idx: int) -> Optional[Tuple[List[int], float]]:
        """Find path that minimizes threat exposure."""
        # Create temporary graph with threat-weighted edges
        temp_graph = self.graph.copy()
        
        for u, v, data in temp_graph.edges(data=True):
            threat_u = self.get_threat_at_point(self.centroid_points[u])
            threat_v = self.get_threat_at_point(self.centroid_points[v])
            avg_threat = (threat_u + threat_v) / 2.0
            
            # Heavily penalize high-threat areas
            threat_multiplier = 1.0 + (avg_threat * 5.0)
            data['weight'] = data.get('weight', 1.0) * threat_multiplier
        
        try:
            path = nx.shortest_path(temp_graph, start_idx, end_idx, weight='weight')
            cost = nx.path_weight(temp_graph, path, weight='weight')
            return path, cost
        except nx.NetworkXNoPath:
            return None
    
    def _find_fastest_path(self, start_idx: int, end_idx: int) -> Optional[Tuple[List[int], float]]:
        """Find path that minimizes time (ignores threat)."""
        # Create temporary graph without threat penalties
        temp_graph = nx.Graph()
        temp_graph.add_nodes_from(self.graph.nodes(data=True))
        
        for u, v, data in self.graph.edges(data=True):
            # Remove threat component, keep only terrain cost
            base_weight = data.get('weight', 1.0) / (1.0 + self.current_profile.threat_sensitivity)
            temp_graph.add_edge(u, v, weight=base_weight)
        
        try:
            path = nx.shortest_path(temp_graph, start_idx, end_idx, weight='weight')
            cost = nx.path_weight(temp_graph, path, weight='weight')
            return path, cost
        except nx.NetworkXNoPath:
            return None
    
    def find_path_implicit(self, start_idx: int, end_idx: int, 
                          mode: PathfindingMode = PathfindingMode.ASTAR) -> Optional[Tuple[List[int], float]]:
        """Optimized implicit A* for large maps."""
        start_node = start_idx
        goal_node = end_idx
        
        open_set = []
        heapq.heappush(open_set, (0, start_node))
        
        came_from = {}
        g_score = {start_node: 0.0}
        
        goal_point = self.centroid_points[goal_node]
        goal_coords = self.hex_centroids[goal_node]
        
        max_iterations = 50000
        iterations = 0
        
        while open_set:
            iterations += 1
            if iterations > max_iterations:
                return None
            
            current_f, current = heapq.heappop(open_set)
            
            if current == goal_node:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path, g_score[goal_node]
            
            current_geom = self.gdf.geometry.iloc[current]
            neighbors_result = self.sindex.query([current_geom], predicate='touches')
            neighbor_indices = neighbors_result[1]
            
            for neighbor in neighbor_indices:
                if neighbor == current:
                    continue
                
                cost_u = self._calculate_cost_fast(current)
                cost_v = self._calculate_cost_fast(neighbor)
                
                if cost_u is None or cost_v is None:
                    continue
                
                move_cost = (cost_u + cost_v) / 2.0
                
                # Add threat penalty
                threat_u = self.get_threat_at_point(self.centroid_points[current])
                threat_v = self.get_threat_at_point(self.centroid_points[neighbor])
                avg_threat = (threat_u + threat_v) / 2.0
                threat_penalty = 1.0 + (avg_threat * self.current_profile.threat_sensitivity * 2.0)
                move_cost *= threat_penalty * self.weather_modifier
                
                tentative_g_score = g_score[current] + move_cost
                
                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    
                    neighbor_coords = self.hex_centroids[neighbor]
                    h_score = np.sqrt(np.sum((neighbor_coords - goal_coords) ** 2))
                    f_score = tentative_g_score + h_score
                    
                    heapq.heappush(open_set, (f_score, neighbor))
        
        return None
    
    def smooth_path(self, path: List[int]) -> List[int]:
        """Smooth path by removing unnecessary waypoints."""
        if len(path) <= 2:
            return path
        
        smoothed = [path[0]]
        i = 0
        
        while i < len(path) - 1:
            # Try to skip ahead as far as possible
            for j in range(len(path) - 1, i, -1):
                if self._has_direct_path(path[i], path[j]):
                    smoothed.append(path[j])
                    i = j
                    break
            else:
                smoothed.append(path[i + 1])
                i += 1
        
        return smoothed
    
    def _has_direct_path(self, start_idx: int, end_idx: int) -> bool:
        """Check if there's a direct path between two hexes."""
        # Simple check: if they're neighbors or very close
        if start_idx == end_idx:
            return True
        
        start_geom = self.gdf.geometry.iloc[start_idx]
        end_geom = self.gdf.geometry.iloc[end_idx]
        
        # Check if they touch
        if start_geom.touches(end_geom):
            return True
        
        # Check distance
        if start_geom.centroid.distance(end_geom.centroid) < 2000.0:
            return True
        
        return False
    
    def check_los(self, start_idx: int, end_idx: int) -> Tuple[bool, List[Tuple[float, float]]]:
        """Optimized LOS check with earth curvature correction."""
        p1 = self.centroid_points[start_idx]
        p2 = self.centroid_points[end_idx]
        
        total_dist = p1.distance(p2)
        if total_dist == 0:
            return True, [(p1.x, p1.y)]
        
        num_samples = max(int(total_dist / 10.0) + 2, 2)
        xs = np.linspace(p1.x, p2.x, num_samples)
        ys = np.linspace(p1.y, p2.y, num_samples)
        ray_points = list(zip(xs, ys))
        
        start_z = self.gdf.iloc[start_idx].get('z_mean', 0) + 2.0
        end_z = self.gdf.iloc[end_idx].get('z_mean', 0) + 1.0
        
        line = LineString([p1, p2])
        result = self.sindex.query([line], predicate='intersects')
        intersecting_indices = result[1]
        
        intersections = []
        for idx in intersecting_indices:
            poly = self.gdf.geometry.iloc[idx]
            proj_dist = line.project(poly.centroid)
            z = self.gdf.iloc[idx].get('z_mean', 0)
            intersections.append((proj_dist, z))
        
        intersections.sort(key=lambda x: x[0])
        
        R_eff = 6371000.0 * (4/3)
        drop_target = (total_dist ** 2) / (2 * R_eff)
        end_z_adj = end_z - drop_target
        slope = (end_z_adj - start_z) / total_dist
        
        is_visible = True
        for dist, terrain_z in intersections:
            drop_terrain = (dist ** 2) / (2 * R_eff)
            terrain_z_adj = terrain_z - drop_terrain
            ray_z = start_z + slope * dist
            
            if terrain_z_adj > ray_z:
                is_visible = False
                break
        
        return is_visible, ray_points
    
    def compute_viewshed(self, observer_idx: int, radius: float = 2000.0) -> List[int]:
        """Compute viewshed with optimized candidate filtering."""
        observer_centroid = self.centroid_points[observer_idx]
        
        buffer = observer_centroid.buffer(radius)
        candidates_result = self.sindex.query([buffer], predicate='intersects')
        candidate_indices = candidates_result[1]
        
        visible_indices = []
        
        for target_idx in candidate_indices:
            if target_idx == observer_idx:
                visible_indices.append(target_idx)
                continue
            
            is_visible, _ = self.check_los(observer_idx, target_idx)
            if is_visible:
                visible_indices.append(target_idx)
        
        return visible_indices


# ==========================================
# 2. Enhanced Visualization
# ==========================================


class SimulationView(QWidget):
    """Enhanced visualization widget with modern styling."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(10, 8), facecolor='#1a1a1a', edgecolor='#333')
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        self.setLayout(layout)
        
        self.ax = self.figure.add_subplot(111, facecolor='#1a1a1a')
        self.ax.set_aspect('equal')
        self.ax.axis('off')
        
        self.collection = None
        self.colorbar = None
        self._overlay_patches = []
        self._threat_overlays = []
    
    def plot_map(self, gdf: gpd.GeoDataFrame, column: str = 'z_mean', show_threats: bool = False):
        """Enhanced map plotting with threat visualization."""
        self.figure.clear()
        self.ax = self.figure.add_subplot(111, facecolor='#1a1a1a')
        self.ax.set_aspect('equal')
        self.ax.axis('off')
        self._overlay_patches.clear()
        self._threat_overlays.clear()
        
        if column not in gdf.columns:
            vals = np.zeros(len(gdf))
        else:
            vals = gdf[column].fillna(0).values
        
        geoms = gdf.geometry
        verts = [
            np.array(g.exterior.coords)
            for g in geoms
            if g.geom_type == 'Polygon'
        ]
        
        cmap_map = {
            'move_cost': 'RdYlGn_r',
            'z_mean': 'terrain',
            'visibility_index': 'plasma',
        }
        cmap_name = cmap_map.get(column, 'viridis')
        try:
            cmap = plt.get_cmap(cmap_name)
        except Exception:
            cmap = cm.get_cmap('viridis')
        
        self.collection = PolyCollection(verts, cmap=cmap, alpha=0.85, edgecolors='#333333', linewidths=0.3)
        self.collection.set_array(vals)
        
        self.ax.add_collection(self.collection)
        self.ax.autoscale_view()
        
        self.colorbar = self.figure.colorbar(
            self.collection, ax=self.ax, fraction=0.046, pad=0.04
        )
        self.colorbar.set_label(column, color='white', fontsize=10, fontweight='bold')
        self.colorbar.ax.yaxis.set_tick_params(color='white', labelsize=9)
        self.colorbar.outline.set_edgecolor('#666666')
        plt.setp(plt.getp(self.colorbar.ax.axes, 'yticklabels'), color='white')
        
        self.canvas.draw()
    
    def draw_threat_zones(self, threat_zones: List[ThreatZone]):
        """Draw threat zones as semi-transparent overlays."""
        for zone in threat_zones:
            circle = plt.Circle(
                (zone.center.x, zone.center.y), zone.radius,
                color='red', alpha=0.2 * zone.threat_level,
                edgecolor='red', linewidth=2, zorder=4
            )
            self.ax.add_patch(circle)
            self._threat_overlays.append(circle)
        
        self.canvas.draw()
    
    def draw_path(self, path_geoms: List[Point], color='#00ff88', width=3.5, animated=False):
        """Draw path with enhanced styling."""
        xs = [p.x for p in path_geoms]
        ys = [p.y for p in path_geoms]
        
        # Main path line
        line = self.ax.plot(
            xs, ys, color=color, linewidth=width,
            marker='o', markersize=5, markeredgecolor='white',
            markeredgewidth=1, zorder=10, alpha=0.9
        )[0]
        self._overlay_patches.append(line)
        
        # Start marker
        if len(path_geoms) > 0:
            start_marker = self.ax.plot(
                xs[0], ys[0], marker='s', markersize=12,
                color='#00ff00', markeredgecolor='white',
                markeredgewidth=2, zorder=11
            )[0]
            self._overlay_patches.append(start_marker)
        
        # End marker
        if len(path_geoms) > 1:
            end_marker = self.ax.plot(
                xs[-1], ys[-1], marker='X', markersize=12,
                color='#ff4444', markeredgecolor='white',
                markeredgewidth=2, zorder=11
            )[0]
            self._overlay_patches.append(end_marker)
        
        self.canvas.draw()
    
    def draw_los(self, points: List[Tuple[float, float]], is_visible: bool):
        """Draw LOS line with enhanced styling."""
        color = '#00ff00' if is_visible else '#ff0000'
        xs, ys = zip(*points)
        line = self.ax.plot(
            xs, ys, color=color, linestyle='--', linewidth=2.5,
            alpha=0.8, zorder=10, marker='.', markersize=3
        )[0]
        self._overlay_patches.append(line)
        self.canvas.draw()
    
    def highlight_hex(self, geom, color='#ffff00', width=3):
        """Highlight hex with enhanced styling."""
        coords = np.array(geom.exterior.coords)
        patch = mpatches.Polygon(
            coords, facecolor='none', edgecolor=color,
            linewidth=width, zorder=11, linestyle='-', alpha=0.9
        )
        self.ax.add_patch(patch)
        self._overlay_patches.append(patch)
        self.canvas.draw()
        return patch
    
    def draw_viewshed(self, visible_indices: List[int], gdf: gpd.GeoDataFrame):
        """Draw viewshed with enhanced styling."""
        patches = []
        for idx in visible_indices:
            geom = gdf.geometry.iloc[idx]
            if geom.geom_type == 'Polygon':
                coords = np.array(geom.exterior.coords)
                patches.append(mpatches.Polygon(coords))
        
        if patches:
            collection = PatchCollection(
                patches, facecolor='#ffff00', alpha=0.25,
                edgecolor='#ffff00', linewidth=0.5, zorder=5
            )
            self.ax.add_collection(collection)
            self._overlay_patches.append(collection)
            self.canvas.draw()
    
    def clear_overlays(self):
        """Remove all overlay patches."""
        for patch in self._overlay_patches + self._threat_overlays:
            try:
                if hasattr(patch, 'remove'):
                    patch.remove()
                elif hasattr(patch, 'set_visible'):
                    patch.set_visible(False)
            except Exception:
                pass
        self._overlay_patches.clear()
        self._threat_overlays.clear()
        self.canvas.draw()


# ==========================================
# 3. Enhanced Main Window
# ==========================================


class LoadingWorker(QThread):
    progress = pyqtSignal(str, int)
    finished = pyqtSignal()
    error = pyqtSignal(str)
    
    def __init__(self, model, path):
        super().__init__()
        self.model = model
        self.path = path
    
    def run(self):
        try:
            self.model.load_data(self.path, self.progress.emit)
            self.finished.emit()
        except Exception as e:
            self.error.emit(str(e))


class ProfileWorker(QThread):
    finished = pyqtSignal()
    error = pyqtSignal(str)
    
    def __init__(self, model, name):
        super().__init__()
        self.model = model
        self.name = name
    
    def run(self):
        try:
            self.model.set_profile(self.name)
            self.finished.emit()
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """Enhanced main window with modern UI."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("⚔️ Professional Tactical Simulator v2.0")
        self.resize(1600, 1000)
        self._apply_modern_stylesheet()
        
        self.model = SimulationModel()
        self.view = SimulationView()
        self.setCentralWidget(self.view)
        
        self.create_docks()
        self.create_menu()
        
        # State
        self.start_hex_idx = None
        self.end_hex_idx = None
        self.mode = "inspect"
        self.progress = None
        self.pathfinding_mode = PathfindingMode.ASTAR
        self.smooth_path_enabled = True
        
        # Connections
        self.view.canvas.mpl_connect('button_press_event', self.on_canvas_click)
    
    def _apply_modern_stylesheet(self):
        """Apply modern, professional stylesheet."""
        self.setStyleSheet("""
            QMainWindow {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #1e1e1e, stop:1 #2b2b2b);
                color: #ffffff;
            }
            QDockWidget {
                background: #252525;
                color: #ffffff;
                border: 2px solid #3a3a3a;
                border-radius: 5px;
                titlebar-close-icon: url(close.png);
                titlebar-normal-icon: url(float.png);
            }
            QDockWidget::title {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #3a3a3a, stop:1 #2a2a2a);
                padding: 8px;
                border-bottom: 2px solid #4a4a4a;
                font-weight: bold;
                font-size: 11pt;
            }
            QLabel {
                color: #e0e0e0;
                font-size: 10pt;
            }
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #0078d4, stop:1 #005a9e);
                color: white;
                border: none;
                padding: 10px 15px;
                border-radius: 6px;
                font-weight: bold;
                font-size: 10pt;
                min-height: 30px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #0098ff, stop:1 #0078d4);
                transform: scale(1.05);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #005a9e, stop:1 #004080);
            }
            QPushButton:disabled {
                background: #404040;
                color: #808080;
            }
            QComboBox {
                background: #2a2a2a;
                color: white;
                padding: 8px;
                border: 2px solid #4a4a4a;
                border-radius: 5px;
                font-size: 10pt;
                min-height: 25px;
            }
            QComboBox:hover {
                border: 2px solid #5a5a5a;
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 8px solid white;
                width: 0;
                height: 0;
            }
            QSpinBox, QDoubleSpinBox {
                background: #2a2a2a;
                color: white;
                padding: 5px;
                border: 2px solid #4a4a4a;
                border-radius: 4px;
                font-size: 10pt;
            }
            QTextEdit {
                background: #1a1a1a;
                color: #e0e0e0;
                border: 2px solid #3a3a3a;
                border-radius: 5px;
                padding: 5px;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 9pt;
            }
            QGroupBox {
                border: 2px solid #4a4a4a;
                border-radius: 8px;
                margin-top: 15px;
                padding-top: 15px;
                font-weight: bold;
                font-size: 11pt;
                color: #b0b0b0;
                background: #2a2a2a;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 8px;
                background: #252525;
                border-radius: 4px;
            }
            QCheckBox {
                color: #e0e0e0;
                font-size: 10pt;
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 2px solid #5a5a5a;
                border-radius: 3px;
                background: #2a2a2a;
            }
            QCheckBox::indicator:checked {
                background: #0078d4;
                border: 2px solid #0098ff;
            }
            QProgressBar {
                border: 2px solid #4a4a4a;
                border-radius: 5px;
                text-align: center;
                background: #1a1a1a;
                color: white;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #0078d4, stop:1 #00a0ff);
                border-radius: 3px;
            }
        """)
    
    def create_docks(self):
        """Create enhanced dock widgets."""
        # Left Dock: Mission Control
        self.dock_control = QDockWidget("🎯 Mission Control", self)
        self.dock_control.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        
        control_widget = QWidget()
        layout = QVBoxLayout(control_widget)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)
        
        # Map Data
        gb_map = QGroupBox("🗺️ Map Data")
        l_map = QVBoxLayout(gb_map)
        self.btn_load = QPushButton("📂 Load Map (GPKG)")
        self.btn_load.clicked.connect(self.load_map)
        l_map.addWidget(self.btn_load)
        
        l_map.addWidget(QLabel("Unit Profile:"))
        self.combo_profile = QComboBox()
        self.combo_profile.addItems(list(PROFILES.keys()))
        self.combo_profile.currentTextChanged.connect(self.change_profile)
        l_map.addWidget(self.combo_profile)
        
        layout.addWidget(gb_map)
        
        # Pathfinding Settings
        gb_pathfinding = QGroupBox("🛤️ Pathfinding")
        l_path = QVBoxLayout(gb_pathfinding)
        
        l_path.addWidget(QLabel("Algorithm:"))
        self.combo_pathfinding = QComboBox()
        self.combo_pathfinding.addItems([mode.value for mode in PathfindingMode])
        self.combo_pathfinding.currentIndexChanged.connect(self.change_pathfinding_mode)
        l_path.addWidget(self.combo_pathfinding)
        
        self.check_smooth = QCheckBox("Smooth Path")
        self.check_smooth.setChecked(True)
        self.check_smooth.toggled.connect(lambda v: setattr(self, 'smooth_path_enabled', v))
        l_path.addWidget(self.check_smooth)
        
        layout.addWidget(gb_pathfinding)
        
        # Layer Selection
        gb_layers = QGroupBox("🎨 Visualization")
        l_layers = QVBoxLayout(gb_layers)
        self.combo_layers = QComboBox()
        self.combo_layers.addItems([
            "z_mean", "move_cost", "slope_mean", "road_pct",
            "visibility_index", "dist_to_road"
        ])
        self.combo_layers.currentTextChanged.connect(self.update_layer)
        l_layers.addWidget(QLabel("Active Layer:"))
        l_layers.addWidget(self.combo_layers)
        
        self.check_show_threats = QCheckBox("Show Threat Zones")
        self.check_show_threats.toggled.connect(self.toggle_threat_display)
        l_layers.addWidget(self.check_show_threats)
        
        layout.addWidget(gb_layers)
        
        # Tools
        gb_tools = QGroupBox("🔧 Tools")
        l_tools = QVBoxLayout(gb_tools)
        
        self.btn_inspect = QPushButton("🔍 Inspect Mode")
        self.btn_inspect.clicked.connect(lambda: self.set_mode("inspect"))
        l_tools.addWidget(self.btn_inspect)
        
        self.btn_path = QPushButton("🚩 Pathfinding")
        self.btn_path.clicked.connect(lambda: self.set_mode("path"))
        l_tools.addWidget(self.btn_path)
        
        self.btn_los = QPushButton("👁️ Line of Sight")
        self.btn_los.clicked.connect(lambda: self.set_mode("los"))
        l_tools.addWidget(self.btn_los)
        
        self.btn_viewshed = QPushButton("📡 Viewshed")
        self.btn_viewshed.clicked.connect(lambda: self.set_mode("viewshed"))
        l_tools.addWidget(self.btn_viewshed)
        
        l_tools.addWidget(QLabel("Viewshed Radius:"))
        self.spin_radius = QSpinBox()
        self.spin_radius.setRange(100, 50000)
        self.spin_radius.setValue(2000)
        self.spin_radius.setSingleStep(100)
        self.spin_radius.setSuffix(" m")
        l_tools.addWidget(self.spin_radius)
        
        self.lbl_mode = QLabel("Current Mode: Inspect")
        self.lbl_mode.setStyleSheet("color: #888; font-style: italic; margin-top: 10px; padding: 5px; background: #1a1a1a; border-radius: 3px;")
        l_tools.addWidget(self.lbl_mode)
        
        layout.addWidget(gb_tools)
        
        # Actions
        gb_actions = QGroupBox("⚡ Actions")
        l_actions = QVBoxLayout(gb_actions)
        self.btn_clear = QPushButton("🗑️ Clear Overlays")
        self.btn_clear.clicked.connect(self.clear_overlays)
        l_actions.addWidget(self.btn_clear)
        layout.addWidget(gb_actions)
        
        layout.addStretch()
        self.dock_control.setWidget(control_widget)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dock_control)
        
        # Right Dock: Intel
        self.dock_intel = QDockWidget("📊 Intel & Logs", self)
        self.dock_intel.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        
        intel_widget = QWidget()
        intel_layout = QVBoxLayout(intel_widget)
        intel_layout.setContentsMargins(10, 10, 10, 10)
        
        self.txt_info = QTextEdit()
        self.txt_info.setReadOnly(True)
        self.txt_info.setPlaceholderText("Select a hex to view details...")
        intel_layout.addWidget(QLabel("📍 Hex Details:"))
        intel_layout.addWidget(self.txt_info)
        
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumHeight(200)
        intel_layout.addWidget(QLabel("📝 Mission Log:"))
        intel_layout.addWidget(self.txt_log)
        
        self.dock_intel.setWidget(intel_widget)
        self.addDockWidget(Qt.RightDockWidgetArea, self.dock_intel)
    
    def create_menu(self):
        """Create menu bar."""
        menubar = self.menuBar()
        file_menu = menubar.addMenu('📁 File')
        
        load_action = file_menu.addAction('📂 Load Map (GPKG)')
        load_action.triggered.connect(self.load_map)
        
        file_menu.addSeparator()
        exit_action = file_menu.addAction('❌ Exit')
        exit_action.triggered.connect(self.close)
    
    def log(self, message: str):
        """Add message to log."""
        self.txt_log.append(f"[{time.strftime('%H:%M:%S')}] {message}")
        # Auto-scroll to bottom
        scrollbar = self.txt_log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def change_pathfinding_mode(self, index: int):
        """Change pathfinding algorithm."""
        self.pathfinding_mode = list(PathfindingMode)[index]
        self.log(f"Pathfinding mode: {self.pathfinding_mode.value}")
    
    def toggle_threat_display(self, show: bool):
        """Toggle threat zone display."""
        if self.model.gdf is not None:
            self.update_layer(self.combo_layers.currentText())
            if show and self.model.threat_zones:
                self.view.draw_threat_zones(self.model.threat_zones)
    
    def set_mode(self, mode: str):
        """Set interaction mode."""
        self.mode = mode
        self.lbl_mode.setText(f"Current Mode: {mode.capitalize()}")
        self.log(f"Switched to {mode.capitalize()} mode")
        self.start_hex_idx = None
        self.end_hex_idx = None
    
    def load_map(self):
        """Load map from file."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Hex Grid", "", "GeoPackage (*.gpkg)"
        )
        if path:
            self.log(f"Loading map: {os.path.basename(path)}")
            
            self.progress = QProgressBar()
            self.statusBar().addPermanentWidget(self.progress)
            self.progress.show()
            
            self.worker = LoadingWorker(self.model, path)
            self.worker.progress.connect(self.update_loading_progress)
            self.worker.finished.connect(self.on_loading_finished)
            self.worker.error.connect(self.on_loading_error)
            self.worker.start()
    
    def change_profile(self, profile_name: str):
        """Change unit profile."""
        self.log(f"Switching profile to {profile_name}...")
        
        self.progress = QProgressBar()
        self.statusBar().addPermanentWidget(self.progress)
        self.progress.show()
        
        self.p_worker = ProfileWorker(self.model, profile_name)
        self.p_worker.finished.connect(self.on_profile_changed)
        self.p_worker.error.connect(self.on_profile_error)
        self.p_worker.start()
    
    def on_profile_changed(self):
        """Handle profile change completion."""
        self._remove_progress()
        self.log(f"Profile switched to {self.model.current_profile.name}")
        self.start_hex_idx = None
        self.end_hex_idx = None
        self.clear_overlays()
    
    def on_profile_error(self, error_msg: str):
        """Handle profile change error."""
        self._remove_progress()
        QMessageBox.critical(self, "Profile Error", f"Failed to switch profile:\n{error_msg}")
        self.log(f"Profile switch error: {error_msg}")
    
    def update_loading_progress(self, msg: str, val: int):
        """Update loading progress."""
        self.statusBar().showMessage(msg)
        if self.progress:
            self.progress.setValue(val)
    
    def on_loading_finished(self):
        """Handle loading completion."""
        self._remove_progress()
        self.statusBar().showMessage("✅ Map Loaded", 5000)
        self.log("Map loaded successfully")
        self.update_layer(self.combo_layers.currentText())
        if self.check_show_threats.isChecked() and self.model.threat_zones:
            self.view.draw_threat_zones(self.model.threat_zones)
    
    def on_loading_error(self, error_msg: str):
        """Handle loading error."""
        self._remove_progress()
        QMessageBox.critical(self, "Loading Error", f"Failed to load map:\n{error_msg}")
        self.log(f"Loading error: {error_msg}")
    
    def _remove_progress(self):
        """Remove progress bar from status bar."""
        if self.progress:
            self.statusBar().removeWidget(self.progress)
            self.progress = None
    
    def update_layer(self, layer_name: str):
        """Update visualization layer."""
        if self.model.gdf is not None:
            show_threats = self.check_show_threats.isChecked()
            self.view.plot_map(self.model.gdf, layer_name, show_threats)
            if show_threats and self.model.threat_zones:
                self.view.draw_threat_zones(self.model.threat_zones)
            self.log(f"Visualizing layer: {layer_name}")
    
    def on_canvas_click(self, event):
        """Handle canvas click events."""
        if event.inaxes != self.view.ax or self.model.gdf is None:
            return
        
        idx = self.model.get_hex_at(event.xdata, event.ydata)
        if idx is not None:
            self.handle_hex_click(idx)
    
    def handle_hex_click(self, idx: int):
        """Handle hex click based on current mode."""
        try:
            row = self.model.gdf.iloc[idx]
            
            # Enhanced info display
            info = f"<b>Hex ID:</b> {row.get('hex_id', idx)}<br>"
            info += f"<b>Elevation:</b> {row.get('z_mean', 0):.2f} m<br>"
            info += f"<b>Slope:</b> {row.get('slope_mean', 0):.1f}°<br>"
            info += f"<b>Move Cost:</b> {row.get('move_cost', 0):.2f}<br>"
            info += f"<b>Road Coverage:</b> {row.get('road_pct', 0):.1f}%<br>"
            info += f"<b>Visibility Index:</b> {row.get('visibility_index', 0):.1f}<br>"
            
            # Add threat level if available
            threat = self.model.get_threat_at_point(self.model.centroid_points[idx])
            if threat > 0:
                info += f"<b>Threat Level:</b> <span style='color:red'>{threat:.2f}</span><br>"
            
            self.txt_info.setHtml(info)
            
            if self.mode == "inspect":
                self.view.highlight_hex(row.geometry, color='#00ffff')
                self.log(f"Inspected Hex {idx}")
            
            elif self.mode == "path":
                if self.start_hex_idx is None:
                    self.start_hex_idx = idx
                    self.view.highlight_hex(row.geometry, color='#0088ff')
                    self.log("Start point set")
                else:
                    self.end_hex_idx = idx
                    self.view.highlight_hex(row.geometry, color='#ff0088')
                    self.log("End point set. Calculating path...")
                    self.calculate_path()
                    self.start_hex_idx = None
                    self.end_hex_idx = None
            
            elif self.mode == "los":
                if self.start_hex_idx is None:
                    self.start_hex_idx = idx
                    self.view.highlight_hex(row.geometry, color='#ff8800')
                    self.log("Observer set")
                else:
                    self.end_hex_idx = idx
                    self.view.highlight_hex(row.geometry, color='#ff0000')
                    self.log("Target set. Checking LOS...")
                    self.check_los()
                    self.start_hex_idx = None
                    self.end_hex_idx = None
            
            elif self.mode == "viewshed":
                self.view.highlight_hex(row.geometry, color='#ff8800')
                self.log(f"Calculating viewshed from Hex {idx}...")
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    radius = self.spin_radius.value()
                    visible_indices = self.model.compute_viewshed(idx, radius=radius)
                    self.view.draw_viewshed(visible_indices, self.model.gdf)
                    self.log(f"Viewshed complete. {len(visible_indices)} visible hexes.")
                except Exception as e:
                    self.log(f"Error in viewshed: {str(e)}")
                    import traceback
                    traceback.print_exc()
                finally:
                    QApplication.restoreOverrideCursor()
        
        except Exception as e:
            self.log(f"Error handling click: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def calculate_path(self):
        """Calculate path with selected algorithm."""
        result = self.model.find_path(self.start_hex_idx, self.end_hex_idx, self.pathfinding_mode)
        if result:
            path_indices, cost = result
            
            # Smooth path if enabled
            if self.smooth_path_enabled:
                path_indices = self.model.smooth_path(path_indices)
            
            points = [self.model.gdf.geometry.iloc[i].centroid for i in path_indices]
            self.view.draw_path(points)
            
            # Calculate threat exposure
            total_threat = sum(
                self.model.get_threat_at_point(self.model.centroid_points[i])
                for i in path_indices
            ) / len(path_indices)
            
            self.log(f"Path found! Cost: {cost:.2f}, Steps: {len(path_indices)}, "
                    f"Avg Threat: {total_threat:.2f}")
        else:
            self.log("Path not found (unreachable or timed out)")
            QMessageBox.warning(self, "Pathfinding", "No path found between selected points.")
    
    def check_los(self):
        """Check line of sight."""
        is_visible, ray = self.model.check_los(self.start_hex_idx, self.end_hex_idx)
        self.view.draw_los(ray, is_visible)
        status = "VISIBLE" if is_visible else "BLOCKED"
        self.log(f"LOS Check: {status}")
        QMessageBox.information(self, "LOS Check", f"Target is {status}")
    
    def clear_overlays(self):
        """Clear all overlays."""
        self.view.clear_overlays()
        self.log("Overlays cleared")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Modern style
    
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
