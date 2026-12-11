"""hexterrain: hexagonal terrain analysis and tactical pathfinding.

Modules
-------
aggregator          DEM + vector layers -> hexagon grid with terrain attributes (GeoPackage)
gui                 Tkinter interface for the aggregator
tactical_simulator  PyQt5 pathfinding simulator that opens the GeoPackage
hex_tactics_demo    Standalone PyQt5 A* demo on a generated hexagon map
"""

__version__ = "1.5.0"
