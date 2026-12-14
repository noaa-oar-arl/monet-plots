"""
Hero map
========

**What it's for:**
``mp.hero`` renders a single gridded field as a dark, presentation-scale
hero image: curved-Earth satellite view, auto-sized header card, pill
colorbar along the bottom, place labels and an attribution line. It is the
generic form of the GFSv17 hero-image notebook -- no model, variable or
place is hardcoded.

**How to read:**
*   **Map:** NearsidePerspective centred on the view (pass
    ``projection=ccrs.EqualEarth()`` for global fields). Coastlines and
    state borders are drawn above the field so they stay visible.
*   **Colorbar:** The field's scale; values below ``mask_below`` are hidden
    and the most intense values extend to white.
*   **Header:** Title plus an init/valid subtitle, formatted by the caller.

The data here is synthetic (deterministic Gaussian blobs on a regular
lat/lon grid) so the example runs offline; swap in any 2D xarray field.
"""

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

import monet_plots as mp


def radar_cmap():
    """Continuous reflectivity-style colormap from the hero notebook."""
    anchors = [2, 8, 15, 22, 28, 34, 40, 46, 52, 58, 65]
    colors = [
        "#04e9e7",
        "#019ff4",
        "#0300f4",
        "#02fd02",
        "#01c501",
        "#008e00",
        "#fdf802",
        "#fd9500",
        "#fd0000",
        "#bc0000",
        "#f800fd",
    ]
    positions = [(v - 2.0) / 63.0 for v in anchors]
    rgba = [
        (*mcolors.to_rgb(c), np.clip((v - 2.0) / 12.0, 0.0, 0.92))
        for v, c in zip(anchors, colors)
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "hero_radar", list(zip(positions, rgba)), N=256
    )
    cmap.set_over("#ffffff")
    return cmap


lon = np.linspace(-150, -70, 161)
lat = np.linspace(20, 60, 81)
xx, yy = np.meshgrid(lon, lat)
values = np.zeros_like(xx)
for clon, clat, amp, sx, sy in [
    (-138, 52, 42, 10, 5),
    (-124, 43, 60, 7, 4),
    (-117, 34, 36, 8, 4),
    (-132, 29, 24, 12, 4),
    (-95, 38, 28, 10, 5),
]:
    values += amp * np.exp(-(((xx - clon) / sx) ** 2 + ((yy - clat) / sy) ** 2))
field = xr.DataArray(
    values,
    dims=("lat", "lon"),
    coords={"lat": lat, "lon": lon},
    name="refc",
    attrs={"long_name": "Composite Reflectivity", "units": "dBZ"},
)

init_ts = pd.Timestamp("2026-11-24 00:00")
valid_ts = init_ts + pd.Timedelta(hours=6)


def ams(ts):
    return f"{ts:%H%M} UTC {ts.day} {ts:%b %Y}"


cities = [
    {"name": "Anchorage", "lon": -149.90, "lat": 61.22, "dx": 0.5, "dy": -0.15},
    {"name": "Vancouver", "lon": -123.12, "lat": 49.28, "dx": 0.45, "dy": 0.15},
    {"name": "Seattle", "lon": -122.33, "lat": 47.61, "dx": 0.45, "dy": -0.15},
    {"name": "Portland", "lon": -122.68, "lat": 45.52, "dx": 0.45, "dy": -0.15},
    {
        "name": "San Francisco",
        "lon": -122.42,
        "lat": 37.77,
        "dx": -0.5,
        "dy": -0.25,
        "ha": "right",
    },
    {"name": "Los Angeles", "lon": -118.24, "lat": 34.05, "dx": 0.45, "dy": -0.15},
    {"name": "San Diego", "lon": -117.16, "lat": 32.72, "dx": 0.45, "dy": -0.20},
    {"name": "Denver", "lon": -104.99, "lat": 39.74, "dx": 0.45, "dy": 0.15},
    {
        "name": "Chicago",
        "lon": -87.63,
        "lat": 41.88,
        "dx": -0.45,
        "dy": 0.15,
        "ha": "right",
    },
]

result = mp.hero(
    field,
    title="Composite Reflectivity Forecast",
    subtitle=f"Init.: {ams(init_ts)} | Valid: {ams(valid_ts)} (F006)",
    attribution="Data: NOAA/NWS/Office of Modeling and Development (OMD)",
    labels=cities,
    center=(-136, 39),  # satellite subpoint of the NearsidePerspective view
    extent=(-152, -68, 18, 62),
    cmap=radar_cmap(),
    vmin=2,
    vmax=65,
    mask_below=5,
    upsample=3,  # cosmetic only: display smoothing, like the notebook
    smooth_sigma=0.8,
    cbar_ticks=[5, 15, 25, 35, 45, 55, 65],
    cbar_extend="max",
    figsize=(15, 13),
    resolution="50m",
)
plt.show()
# Export with result.save("hero.png", dpi=300).
