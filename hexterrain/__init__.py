"""hexterrain: hexagonal terrain analysis and tactical pathfinding.

Modules
-------
aggregator          DEM + vector layers -> hexagon grid with terrain attributes (GeoPackage)
gui                 Tkinter interface for the aggregator
simulation          Pathfinding, line of sight and viewshed on a grid (no GUI)
tactical_simulator  PyQt5 window around hexterrain.simulation
hex_tactics_demo    Standalone PyQt5 A* demo on a generated hexagon map
"""

__version__ = "1.6.0"
