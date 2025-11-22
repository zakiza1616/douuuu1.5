import sys
import math
import random
import heapq
from typing import List, Tuple, Dict, Optional, Set
from dataclasses import dataclass, field

import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QSlider, QSplitter, QFrame)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import RegularPolygon
from matplotlib.collections import PatchCollection
import matplotlib.cm as cm
import matplotlib.colors as mcolors

# ==========================================
# 1. Mathematical Core (The Model)
# ==========================================

@dataclass(frozen=True)
class Hex:
    """
    Represents a hexagon in Cube Coordinates (q, r, s).
    Constraint: q + r + s = 0
    """
    q: int
    r: int
    s: int

    def __post_init__(self):
        if self.q + self.r + self.s != 0:
            raise ValueError("Hex coordinates must sum to 0")

    def __add__(self, other: 'Hex') -> 'Hex':
        return Hex(self.q + other.q, self.r + other.r, self.s + other.s)

    def __sub__(self, other: 'Hex') -> 'Hex':
        return Hex(self.q - other.q, self.r - other.r, self.s - other.s)

    def distance(self, other: 'Hex') -> int:
        """Calculates Manhattan distance on the hex grid."""
        vec = self - other
        return (abs(vec.q) + abs(vec.r) + abs(vec.s)) // 2

    def neighbors(self) -> List['Hex']:
        """Returns the 6 immediate neighbors."""
        directions = [
            Hex(1, 0, -1), Hex(1, -1, 0), Hex(0, -1, 1),
            Hex(-1, 0, 1), Hex(-1, 1, 0), Hex(0, 1, -1)
        ]
        return [self + d for d in directions]


class GridModel:
    """
    Manages the grid of Hex objects and their terrain weights.
    """
    def __init__(self, radius: int = 10):
        self.radius = radius
        self.hexes: Dict[Hex, int] = {}  # Maps Hex -> Weight
        self.layout_size = 1.0  # Size of hex for rendering/picking
        self.generate_grid()

    def generate_grid(self, obstacle_density: float = 0.3):
        """
        Generates a hexagonal grid with random weights.
        Weights range from 1 (Road) to 20 (Mountain).
        """
        self.hexes.clear()
        for q in range(-self.radius, self.radius + 1):
            r1 = max(-self.radius, -q - self.radius)
            r2 = min(self.radius, -q + self.radius)
            for r in range(r1, r2 + 1):
                s = -q - r
                # Assign weight: mostly low cost, some high cost based on density
                if random.random() < obstacle_density:
                    weight = random.randint(10, 20) # Hard terrain
                else:
                    weight = random.randint(1, 5)   # Easy terrain
                self.hexes[Hex(q, r, s)] = weight

    def get_weight(self, h: Hex) -> int:
        return self.hexes.get(h, float('inf'))

    def pixel_to_hex(self, x: float, y: float) -> Hex:
        """
        Converts screen pixel coordinates (relative to center) to Hex coordinates.
        Using Pointy-topped orientation.
        """
        # Invert y because screen coordinates often have y going down, 
        # but math usually has y going up. However, for matplotlib interaction,
        # we get data coordinates directly.
        
        q = (math.sqrt(3)/3 * x - 1/3 * y) / self.layout_size
        r = (2/3 * y) / self.layout_size
        return self._hex_round(q, r)

    def _hex_round(self, frac_q: float, frac_r: float) -> Hex:
        """Rounds floating point cube coordinates to the nearest integer hex."""
        frac_s = -frac_q - frac_r
        q = round(frac_q)
        r = round(frac_r)
        s = round(frac_s)

        q_diff = abs(q - frac_q)
        r_diff = abs(r - frac_r)
        s_diff = abs(s - frac_s)

        if q_diff > r_diff and q_diff > s_diff:
            q = -r - s
        elif r_diff > s_diff:
            r = -q - s
        else:
            s = -q - r
        return Hex(q, r, s)
    
    def hex_to_pixel(self, h: Hex) -> Tuple[float, float]:
        """Returns the center (x, y) of the hex."""
        x = self.layout_size * (math.sqrt(3) * h.q + math.sqrt(3)/2 * h.r)
        y = self.layout_size * (3/2 * h.r)
        return x, y


# ==========================================
# 2. The Algorithm (The Logic)
# ==========================================

class AStarPathfinder:
    """
    Implements the A* pathfinding algorithm for the Hex grid.
    """
    def find_path(self, start: Hex, end: Hex, model: GridModel) -> Optional[Tuple[List[Hex], int]]:
        """
        Returns a tuple (path, total_cost) or None if no path found.
        Path is a list of Hexes from start to end.
        """
        if start not in model.hexes or end not in model.hexes:
            return None

        frontier = []
        heapq.heappush(frontier, (0, id(start), start)) # Priority, tie-breaker, item
        
        came_from: Dict[Hex, Optional[Hex]] = {start: None}
        cost_so_far: Dict[Hex, int] = {start: 0}

        while frontier:
            _, _, current = heapq.heappop(frontier)

            if current == end:
                break

            for next_hex in current.neighbors():
                if next_hex not in model.hexes:
                    continue
                
                # Cost to move to next_hex is the weight of next_hex
                new_cost = cost_so_far[current] + model.get_weight(next_hex)
                
                if next_hex not in cost_so_far or new_cost < cost_so_far[next_hex]:
                    cost_so_far[next_hex] = new_cost
                    priority = new_cost + self._heuristic(next_hex, end)
                    heapq.heappush(frontier, (priority, id(next_hex), next_hex))
                    came_from[next_hex] = current

        if end not in came_from:
            return None

        # Reconstruct path
        path = []
        current = end
        while current is not None:
            path.append(current)
            current = came_from[current]
        path.reverse()
        
        return path, cost_so_far[end]

    def _heuristic(self, a: Hex, b: Hex) -> int:
        """Manhattan distance heuristic."""
        return a.distance(b)


# ==========================================
# 3. Visualization & GUI (The View)
# ==========================================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HexTactics: Pathfinding Simulator")
        self.resize(1200, 800)

        # Model
        self.grid_model = GridModel(radius=15)
        self.pathfinder = AStarPathfinder()
        self.start_hex: Optional[Hex] = None
        self.end_hex: Optional[Hex] = None
        self.current_path: List[Hex] = []

        # Main Layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)

        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter)

        # Left: Map Canvas
        self.figure = Figure(figsize=(8, 8), facecolor='#2b2b2b')
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_aspect('equal')
        self.ax.axis('off')
        splitter.addWidget(self.canvas)

        # Right: Control Panel
        controls_panel = QFrame()
        controls_panel.setFrameShape(QFrame.StyledPanel)
        controls_panel.setStyleSheet("background-color: #333; color: white;")
        controls_layout = QVBoxLayout(controls_panel)
        controls_layout.setAlignment(Qt.AlignTop)
        splitter.addWidget(controls_panel)

        # Controls Widgets
        title_label = QLabel("HexTactics Control")
        title_label.setStyleSheet("font-size: 18px; font-weight: bold; margin-bottom: 10px;")
        controls_layout.addWidget(title_label)

        self.btn_gen_terrain = QPushButton("Generate New Terrain")
        self.btn_gen_terrain.setStyleSheet("padding: 8px; background-color: #555;")
        self.btn_gen_terrain.clicked.connect(self.regenerate_terrain)
        controls_layout.addWidget(self.btn_gen_terrain)

        controls_layout.addWidget(QLabel("Obstacle Density:"))
        self.slider_density = QSlider(Qt.Horizontal)
        self.slider_density.setRange(0, 100)
        self.slider_density.setValue(30)
        controls_layout.addWidget(self.slider_density)

        self.btn_find_path = QPushButton("Find Path")
        self.btn_find_path.setStyleSheet("padding: 8px; background-color: #4CAF50; font-weight: bold;")
        self.btn_find_path.clicked.connect(self.calculate_path)
        controls_layout.addWidget(self.btn_find_path)

        self.lbl_status = QLabel("Status: Ready")
        self.lbl_status.setStyleSheet("margin-top: 20px; font-size: 14px; color: #AAA;")
        self.lbl_status.setWordWrap(True)
        controls_layout.addWidget(self.lbl_status)
        
        controls_layout.addStretch()
        
        instructions = QLabel("Instructions:\nLeft Click: Set Start\nRight Click: Set End")
        instructions.setStyleSheet("color: #888;")
        controls_layout.addWidget(instructions)

        # Events
        self.canvas.mpl_connect('button_press_event', self.on_click)

        # Initial Draw
        self.draw_grid()

    def regenerate_terrain(self):
        density = self.slider_density.value() / 100.0
        self.grid_model.generate_grid(obstacle_density=density)
        self.start_hex = None
        self.end_hex = None
        self.current_path = []
        self.lbl_status.setText("Status: Terrain Regenerated")
        self.draw_grid()

    def on_click(self, event):
        if event.inaxes != self.ax:
            return

        clicked_hex = self.grid_model.pixel_to_hex(event.xdata, event.ydata)
        
        if clicked_hex not in self.grid_model.hexes:
            return

        if event.button == 1:  # Left Click
            self.start_hex = clicked_hex
            self.lbl_status.setText(f"Start set at {clicked_hex}")
        elif event.button == 3:  # Right Click
            self.end_hex = clicked_hex
            self.lbl_status.setText(f"End set at {clicked_hex}")
        
        # Clear path if endpoints change
        self.current_path = []
        self.draw_grid()

    def calculate_path(self):
        if not self.start_hex or not self.end_hex:
            self.lbl_status.setText("Error: Please select Start and End points.")
            return

        result = self.pathfinder.find_path(self.start_hex, self.end_hex, self.grid_model)
        
        if result:
            self.current_path, cost = result
            self.lbl_status.setText(f"Path Found!\nCost: {cost}\nSteps: {len(self.current_path)}")
        else:
            self.current_path = []
            self.lbl_status.setText("Path Not Found (Unreachable)")
        
        self.draw_grid()

    def draw_grid(self):
        self.ax.clear()
        self.ax.set_aspect('equal')
        self.ax.axis('off')

        # Create patches for hexes
        patches = []
        colors = []
        
        # Colormap for terrain cost
        cmap = cm.get_cmap('RdYlGn_r') # Green (low) to Red (high)
        norm = mcolors.Normalize(vmin=1, vmax=20)

        for h, weight in self.grid_model.hexes.items():
            x, y = self.grid_model.hex_to_pixel(h)
            # Pointy topped hex
            polygon = RegularPolygon((x, y), numVertices=6, radius=self.grid_model.layout_size, 
                                     orientation=np.pi/6)
            patches.append(polygon)
            colors.append(cmap(norm(weight)))

        # Add collection
        p = PatchCollection(patches, match_original=True)
        p.set_facecolor(colors)
        p.set_edgecolor('#444')
        p.set_linewidth(0.5)
        self.ax.add_collection(p)

        # Draw Start and End
        if self.start_hex:
            sx, sy = self.grid_model.hex_to_pixel(self.start_hex)
            self.ax.text(sx, sy, 'S', ha='center', va='center', color='white', fontweight='bold', fontsize=12)
            # Highlight start
            self.ax.add_patch(RegularPolygon((sx, sy), numVertices=6, radius=self.grid_model.layout_size*0.8, 
                                             facecolor='blue', alpha=0.5))

        if self.end_hex:
            ex, ey = self.grid_model.hex_to_pixel(self.end_hex)
            self.ax.text(ex, ey, 'E', ha='center', va='center', color='white', fontweight='bold', fontsize=12)
            # Highlight end
            self.ax.add_patch(RegularPolygon((ex, ey), numVertices=6, radius=self.grid_model.layout_size*0.8, 
                                             facecolor='purple', alpha=0.5))

        # Draw Path
        if self.current_path:
            path_x = []
            path_y = []
            for h in self.current_path:
                px, py = self.grid_model.hex_to_pixel(h)
                path_x.append(px)
                path_y.append(py)
            
            self.ax.plot(path_x, path_y, color='white', linewidth=3, linestyle='-', marker='o', markersize=4)

        # Auto-scale to fit
        self.ax.autoscale_view()
        self.canvas.draw()


from PyQt5.QtGui import QColor

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Dark theme for the app
    app.setStyle('Fusion')
    palette = app.palette()
    palette.setColor(palette.Window, QColor('#2b2b2b'))
    palette.setColor(palette.WindowText, Qt.white)
    app.setPalette(palette)

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
