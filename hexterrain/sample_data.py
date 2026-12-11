"""Small synthetic DEM for trying the pipeline without real data.

Usage:
    python -m hexterrain.sample_data sample_dem.tif
"""

import sys

import numpy as np


def make_sample_dem(path, size=200, resolution=10.0, crs="EPSG:32631",
                    origin=(500000.0, 4000000.0)):
    """Write a GeoTIFF with two hills and a valley.

    Parameters
    ----------
    path : str
        Output GeoTIFF path.
    size : int
        Number of pixels per side.
    resolution : float
        Pixel size in metres (the CRS must be projected, in metres).
    crs : str
        Coordinate reference system.
    origin : tuple
        (x, y) of the top-left corner.
    """
    import rasterio
    from rasterio.transform import from_origin

    y, x = np.mgrid[0:size, 0:size].astype("float32") / size
    hill_a = 120.0 * np.exp(-((x - 0.3) ** 2 + (y - 0.35) ** 2) / 0.02)
    hill_b = 80.0 * np.exp(-((x - 0.72) ** 2 + (y - 0.65) ** 2) / 0.03)
    valley = -25.0 * np.exp(-((x - y) ** 2) / 0.01)
    dem = (300.0 + hill_a + hill_b + valley).astype("float32")

    transform = from_origin(origin[0], origin[1], resolution, resolution)
    with rasterio.open(
        path, "w", driver="GTiff", height=size, width=size, count=1,
        dtype="float32", crs=crs, transform=transform, nodata=-9999.0,
    ) as dst:
        dst.write(dem, 1)
    return path


def main(argv=None):
    argv = sys.argv if argv is None else argv
    if len(argv) < 2:
        print("Usage: python -m hexterrain.sample_data <output.tif>")
        sys.exit(1)
    print(f"Sample DEM written to {make_sample_dem(argv[1])}")


if __name__ == "__main__":
    main()
