"""Presentation-scale ("hero") maps: one field on a dark, curved-Earth canvas.

This generalizes the GFSv17 hero-image notebook (dark basemap, satellite
perspective, header card, pill colorbar, place labels) to any 2D gridded
field. Nothing about a particular model, variable, or place is hardcoded:
titles, color scales, labels, masking, projection and extent are parameters.
"""

from __future__ import annotations

from typing import Any

import cartopy.crs as ccrs
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.patches import FancyBboxPatch, Rectangle

from ..geo import grid_data, identify_coords, validate_data_crs, variable_label
from ..plot_utils import _update_history, compute, get_plot_kwargs, normalize_data
from .spatial import SpatialPlot

_UNSET = object()

#: Default dark hero palette (from the GFSv17 hero-image notebook).
#: Pass ``theme={...}`` to HeroPlot/hero() to override individual keys;
#: unknown keys raise ``ValueError`` so typos fail fast.
DEFAULT_HERO_THEME: dict[str, Any] = {
    "figure": "#04060a",
    "axes": "#04060a",
    "ocean": "#091526",
    "land": "#161e29",
    "lake_edge": "#3f546e",
    "coastline": "#8ba2bf",
    "borders": "#8ba2bf",
    "states": "#45556b",
    "gridline": "#ffffff",
    "gridline_alpha": 0.10,
    "rim": "#4da3ff",
    "rim_width": 1.4,
    "card": "#070b12",
    "card_edge": "#2d3b4e",
    "card_alpha": 0.90,
    "accent": "#38bdf8",
    "title": "#38bdf8",
    "subtitle": "#e2e8f0",
    "text": "#cbd5e1",
    "muted": "#94a3b8",
    "halo": "#080c12",
    "label_marker": "#e2e8f0",
}

_LINE_FEATURES = ("coastlines", "countries", "borders", "states", "gridlines")
_BASEMAP_FEATURES = ("ocean", "land", "lakes", "rivers", "counties")


def _is_platecarree(crs: Any) -> bool:
    return crs is None or isinstance(crs, ccrs.PlateCarree)


def _normalize_lon(lon: float) -> float:
    return float(((float(lon) + 180.0) % 360.0) - 180.0)


def _is_global_extent(extent: Any) -> bool:
    """True for extents spanning essentially the whole globe (lon/lat)."""
    try:
        lon0, lon1, lat0, lat1 = (float(v) for v in extent)
    except (TypeError, ValueError):
        return False
    return abs(lon1 - lon0) >= 355.0 and abs(lat1 - lat0) >= 170.0


def _extent_center(extent: Any) -> tuple[float, float]:
    lon0, lon1, lat0, lat1 = (float(v) for v in extent)
    return (_normalize_lon(0.5 * (lon0 + lon1)), 0.5 * (lat0 + lat1))


def _coord_extent(field: xr.DataArray, lon_name: str, lat_name: str) -> list[float]:
    lon_min, lon_max, lat_min, lat_max = compute(
        field[lon_name].min(),
        field[lon_name].max(),
        field[lat_name].min(),
        field[lat_name].max(),
    )
    return [float(lon_min), float(lon_max), float(lat_min), float(lat_max)]


def _normalize_labels(labels: Any) -> list[dict[str, Any]]:
    """Normalize DataFrame / mapping / tuple place labels to plain dicts."""
    rows: list[dict[str, Any]] = []

    def entry(name, lon, lat, dx=0.45, dy=0.15, ha="left"):
        if name is None or lon is None or lat is None:
            raise ValueError("Each hero label needs a name, longitude and latitude.")
        return {
            "name": str(name),
            "lon": float(lon),
            "lat": float(lat),
            "dx": float(dx),
            "dy": float(dy),
            "ha": str(ha),
        }

    if isinstance(labels, pd.DataFrame):
        if labels.empty:
            return rows
        lon_name, lat_name = identify_coords(labels)
        lower = {str(c).lower(): c for c in labels.columns}
        name_col = next(
            (lower[k] for k in ("name", "label", "city", "station") if k in lower),
            None,
        )
        if name_col is None:
            raise ValueError(
                "labels DataFrame needs a name/label/city column plus lon/lat columns."
            )

        def col(row, *names, default=None):
            for key in names:
                actual = lower.get(key)
                if actual is not None and actual in row and not pd.isna(row[actual]):
                    return row[actual]
            return default

        for _, row in labels.iterrows():
            rows.append(
                entry(
                    row[name_col],
                    row[lon_name],
                    row[lat_name],
                    col(row, "dx", default=0.45),
                    col(row, "dy", default=0.15),
                    col(row, "ha", default="left"),
                )
            )
        return rows

    if isinstance(labels, (str, bytes, dict)) or not hasattr(labels, "__iter__"):
        raise TypeError(
            "labels must be a DataFrame, an iterable of mappings, or an iterable "
            "of (name, lon, lat[, dx, dy, ha]) tuples."
        )
    for item in labels:
        if isinstance(item, dict):
            lon = item.get("lon", item.get("longitude"))
            lat = item.get("lat", item.get("latitude"))
            rows.append(
                entry(
                    item.get("name", item.get("label")),
                    lon,
                    lat,
                    item.get("dx", 0.45),
                    item.get("dy", 0.15),
                    item.get("ha", "left"),
                )
            )
        elif isinstance(item, (tuple, list)) and len(item) >= 3:
            rows.append(
                entry(
                    item[0],
                    item[1],
                    item[2],
                    item[3] if len(item) > 3 else 0.45,
                    item[4] if len(item) > 4 else 0.15,
                    item[5] if len(item) > 5 else "left",
                )
            )
        else:
            raise TypeError(
                "Each hero label must be a mapping with name/lon/lat keys or a "
                "(name, lon, lat) tuple."
            )
    return rows


class HeroPlot(SpatialPlot):
    """Render one gridded field as a dark presentation ("hero") map.

    The basemap (ocean/land/lakes) is drawn below the field and the
    coastline/border/state/gridline features above it, so they stay visible
    under opaque fields. A header card (title/subtitle), an optional pill
    colorbar along the bottom, place labels and an attribution line can be
    added on top. everything is parameterized; see ``mp.hero`` for the
    convenience wrapper with identical options.
    """

    def __init__(
        self,
        data: Any = None,
        *,
        var_name: str | None = None,
        lon_coord: str | None = None,
        lat_coord: str | None = None,
        x: str | None = None,
        y: str | None = None,
        title: str | None = None,
        subtitle: str | None = None,
        attribution: str | None = None,
        labels: Any = None,
        label_kwargs: dict[str, Any] | None = None,
        projection: ccrs.Projection | None = None,
        center: tuple[float, float] | None = None,
        satellite_height: float = 3_400_000,
        extent: Any = None,
        extent_crs: ccrs.CRS | None = None,
        data_crs: ccrs.CRS | None = None,
        theme: dict[str, Any] | None = None,
        mask_below: float | None = None,
        upsample: int = 1,
        smooth_sigma: float = 0.0,
        colorbar: bool | dict[str, Any] = True,
        cbar_label: str | None = None,
        cbar_ticks: Any = None,
        cbar_extend: str | None = None,
        cbar_rect: tuple[float, float, float, float] | None = None,
        cbar_kwargs: dict[str, Any] | None = None,
        header: bool = True,
        header_loc: str = "upper right",
        title_fontsize: float = 18.5,
        subtitle_fontsize: float = 11.5,
        attribution_fontsize: float = 10.0,
        figsize: tuple[float, float] | None = None,
        style: str | None = "wiley",
        fig: Any = None,
        ax: Any = None,
        **kwargs: Any,
    ) -> None:
        """Initialize a hero map for one 2D field.

        Parameters
        ----------
        data : xarray.DataArray or xarray.Dataset
            The field to plot. Extra dimensions must be selected by the
            caller (there is no faceting in a hero image); a Dataset needs
            ``var_name`` unless it holds a single variable.
        var_name : str, optional
            Variable to plot from a Dataset.
        lon_coord, lat_coord, x, y : str, optional
            Explicit coordinate names (``x``/``y`` are aliases); otherwise
            CF metadata and exact names apply, as in other MONET maps.
        title, subtitle : str, optional
            Header-card lines, drawn top-right by default. ``subtitle`` is
            typically an init/valid-time line; callers format dates.
        attribution : str, optional
            Credit line drawn at the lower right, e.g.
            ``"Data: NOAA/NWS/Office of Modeling and Development (OMD)"``.
        labels : DataFrame, iterable of mappings, or iterable of tuples
            Place markers. DataFrame columns: a name column
            (``name``/``label``/``city``/``station``) plus lon/lat columns
            (``dx``/``dy``/``ha`` optional). Mappings use
            ``name``/``lon``/``lat`` (``longitude``/``latitude`` accepted,
            ``dx``/``dy``/``ha`` optional). Tuples are
            ``(name, lon, lat[, dx, dy, ha])`` with offsets in degrees.
        label_kwargs : dict, optional
            Extra ``ax.text`` options for labels; also accepts ``uppercase``
            (default True), ``marker``, ``marker_color`` and ``marker_size``.
        projection : cartopy.crs.Projection, optional
            Display projection. Default: ``NearsidePerspective`` centred on
            ``center``/the extent/the data (regional views), switching to
            ``EqualEarth`` for global extents. Pass e.g.
            ``ccrs.EqualEarth()`` explicitly for a global map.
        center : tuple[float, float], optional
            ``(central_longitude, central_latitude)`` for the default
            NearsidePerspective view (ignored when ``projection`` is given
            or an existing ``ax`` is supplied).
        satellite_height : float
            Satellite height in metres for the default
            NearsidePerspective. Default 3_400_000 (the notebook value).
        extent : tuple[float, float, float, float], optional
            Viewport ``(lon_min, lon_max, lat_min, lat_max)`` in
            ``extent_crs`` (PlateCarree by default). For a
            NearsidePerspective view the box is projected before use, so
            lon/lat extents frame the data tightly. Defaults to the data
            extent (not applied to a caller-supplied ``ax``).
        extent_crs : cartopy.crs.CRS, optional
            CRS of ``extent``; combine with ``extent`` in projection metres
            for notebook-style Nearside extents.
        data_crs : cartopy.crs.CRS, optional
            CRS of the plotted coordinates; PlateCarree by default.
            Projected coordinates require an explicit value.
        theme : dict, optional
            Hero palette overrides; keys are those of ``DEFAULT_HERO_THEME``.
        mask_below : float, optional
            Hide values below this threshold (e.g. reflectivity < 2 dBZ).
            Display only; the input field is never modified.
        upsample : int
            Cosmetic zoom factor for display (default 1 = off). Requires
            independent 1D lon/lat coordinates.
        smooth_sigma : float
            Cosmetic Gaussian ``sigma`` (in upsampled pixels) applied after
            upsampling; 0 disables. Smoothing changes displayed values, so
            keep it off for quantitative maps.
        colorbar : bool or dict
            Draw the bottom pill colorbar. A dict is treated as extra
            colorbar keyword arguments.
        cbar_label : str, optional
            Colorbar label; defaults to the field's ``long_name``/name plus
            units, as in other MONET maps.
        cbar_ticks : sequence of float, optional
            Explicit colorbar tick locations.
        cbar_extend : str, optional
            Colorbar ``extend`` ('neither', 'min', 'max', 'both').
        cbar_rect : tuple[float, float, float, float], optional
            Figure-fraction ``(left, bottom, width, height)`` of the pill
            colorbar axes; the dark backing pill is derived from it.
        cbar_kwargs : dict, optional
            Extra arguments for ``Figure.colorbar`` (horizontal pills only;
            ``orientation``/``cax`` are not accepted here).
        header : bool
            Draw the auto-sized header card behind ``title``/``subtitle``.
        header_loc : {'upper right', 'upper left'}
            Header card corner.
        title_fontsize, subtitle_fontsize, attribution_fontsize : float
            Font sizes for the header/attribution text.
        figsize, style, fig, ax : optional
            Figure size, MONET style name, and existing figure/axes (the
            axes must already carry a Cartopy projection). ``figsize``
            defaults to (15, 13), the notebook hero size, when MONET
            creates the figure.
        **kwargs
            Map features and rendering defaults forwarded to
            :class:`SpatialPlot` (e.g. ``states``, ``coastlines``,
            ``resolution``, ``extent``-style feature dicts) whose remaining
            entries (``cmap``, ``vmin``...) are remembered for ``plot()``
            exactly as in other MONET spatial plots.
        """
        if data is None:
            raise TypeError("HeroPlot requires data (an xarray DataArray or Dataset).")
        if header_loc not in ("upper right", "upper left"):
            raise ValueError("header_loc must be 'upper right' or 'upper left'.")
        if int(upsample) != upsample or int(upsample) < 1:
            raise ValueError("upsample must be a positive integer.")
        if float(smooth_sigma) < 0:
            raise ValueError("smooth_sigma must be >= 0.")
        theme_overrides = dict(theme or {})
        unknown = sorted(set(theme_overrides) - set(DEFAULT_HERO_THEME))
        if unknown:
            raise ValueError(
                f"Unknown hero theme keys {unknown}; valid keys are "
                f"{sorted(DEFAULT_HERO_THEME)}."
            )
        self.theme: dict[str, Any] = {**DEFAULT_HERO_THEME, **theme_overrides}
        if "accent" in theme_overrides and "title" not in theme_overrides:
            self.theme["title"] = theme_overrides["accent"]

        lon_coord = lon_coord or x
        lat_coord = lat_coord or y

        # --- resolve the field before creating any axes -------------------
        if isinstance(data, xr.Dataset):
            if var_name is not None:
                if var_name not in data.data_vars:
                    raise ValueError(f"var_name {var_name!r} not in Dataset.")
                field = data[var_name]
            elif len(data.data_vars) == 1:
                field = data[next(iter(data.data_vars))]
            else:
                raise ValueError(
                    "Specify var_name for a Dataset with multiple variables."
                )
        elif isinstance(data, xr.DataArray):
            if var_name is not None and data.name is not None and data.name != var_name:
                raise ValueError(
                    f"var_name {var_name!r} does not match DataArray name {data.name!r}."
                )
            field = data
        else:
            raise TypeError(
                "HeroPlot requires an xarray DataArray or Dataset; "
                "use mp.spatial for tabular/scatter data."
            )

        lon_name, lat_name = identify_coords(field, lon_coord, lat_coord)
        geographic_data = _is_platecarree(data_crs)

        # Data extent is only needed to centre/frame the default view; it
        # touches coordinates only, never the (possibly lazy) field values.
        data_extent = None
        if projection is None and ax is None and geographic_data:
            data_extent = _coord_extent(field, lon_name, lat_name)

        if center is not None:
            if len(center) != 2:
                raise ValueError("center must be a (longitude, latitude) pair.")
            center_lonlat = (float(center[0]), float(center[1]))
        elif extent is not None and _is_platecarree(extent_crs):
            center_lonlat = _extent_center(extent)
        elif data_extent is not None:
            center_lonlat = _extent_center(data_extent)
        else:
            center_lonlat = None
        self.center = center_lonlat
        self.satellite_height = float(satellite_height)

        # --- resolve the display projection -------------------------------
        global_extent = (
            extent is not None
            and _is_platecarree(extent_crs)
            and _is_global_extent(extent)
        ) or (
            extent is None
            and data_extent is not None
            and _is_global_extent(data_extent)
        )
        if ax is not None:
            resolved_projection = getattr(ax, "projection", None) or ccrs.PlateCarree()
        elif projection is not None:
            resolved_projection = projection
        elif global_extent:
            clon = center_lonlat[0] if center_lonlat is not None else 0.0
            if extent is not None and abs(float(extent[1]) - float(extent[0])) >= 355:
                clon = _normalize_lon(clon) if abs(clon) > 180 else clon
            resolved_projection = ccrs.EqualEarth(central_longitude=clon)
        elif center_lonlat is not None:
            resolved_projection = ccrs.NearsidePerspective(
                central_longitude=center_lonlat[0],
                central_latitude=center_lonlat[1],
                satellite_height=float(satellite_height),
            )
        else:
            # Projected data without an explicit projection: MONET's usual
            # flat default; callers should pass projection= for hero views.
            resolved_projection = ccrs.PlateCarree()

        # --- features: basemap below the field (now), lines above (plot) --
        deferred_lines = {}
        for key in _LINE_FEATURES:
            if key in kwargs:
                deferred_lines[key] = kwargs.pop(key)
        self._line_features = deferred_lines

        basemap_styles = {
            "ocean": {"facecolor": self.theme["ocean"], "zorder": 0},
            "land": {"facecolor": self.theme["land"], "zorder": 1},
            "lakes": {
                "facecolor": self.theme["ocean"],
                "edgecolor": self.theme["lake_edge"],
                "linewidth": 0.45,
                "zorder": 2,
            },
        }
        for key, style_dict in basemap_styles.items():
            kwargs.setdefault(key, style_dict)
        kwargs["coastlines"] = False  # drawn above the field in plot()

        if figsize is None and ax is None and fig is None:
            figsize = (15, 13)

        self._user_ax = ax is not None
        self._hero_extent = extent
        self._hero_extent_crs = extent_crs or ccrs.PlateCarree()
        self._hero_options: dict[str, Any] = {
            "title": title,
            "subtitle": subtitle,
            "attribution": attribution,
            "labels": labels,
            "label_kwargs": label_kwargs,
            "mask_below": mask_below,
            "upsample": int(upsample),
            "smooth_sigma": float(smooth_sigma),
            "colorbar": colorbar,
            "cbar_label": cbar_label,
            "cbar_ticks": cbar_ticks,
            "cbar_extend": cbar_extend,
            "cbar_rect": cbar_rect,
            "cbar_kwargs": cbar_kwargs,
            "header": header,
            "header_loc": header_loc,
            "title_fontsize": title_fontsize,
            "subtitle_fontsize": subtitle_fontsize,
            "attribution_fontsize": attribution_fontsize,
        }
        self.header_card = None
        self.header_texts: list[Any] = []
        self.label_artists: list[Any] = []
        self.attribution_text = None

        super().__init__(
            projection=resolved_projection,
            data_crs=data_crs,
            extent_crs=extent_crs,
            fig=fig,
            ax=ax,
            figsize=figsize,
            style=style,
            **kwargs,
        )

        # --- own the field copy (history lives on the copy) ---------------
        self.modelvar = normalize_data(field)
        self.lon_coord = lon_name
        self.lat_coord = lat_name
        validate_data_crs(
            self.modelvar,
            self.lon_coord,
            self.lat_coord,
            self.data_crs if self._data_crs_explicit else None,
        )
        if (
            isinstance(self.modelvar, xr.DataArray)
            and self.lon_coord in self.modelvar.coords
            and self.lat_coord in self.modelvar.coords
        ):
            self.modelvar = self._ensure_monotonic(
                self.modelvar, self.lon_coord, self.lat_coord
            )
        self.data = self.modelvar
        _update_history(self.modelvar, "Initialized monet-plots.HeroPlot")

        self.fig.set_facecolor(self.theme["figure"])
        self.ax.set_facecolor(self.theme["axes"])

    # ------------------------------------------------------------------ #
    # extent handling
    # ------------------------------------------------------------------ #
    def _apply_extent(self, extent: Any, extent_crs: Any) -> None:
        """Set the viewport, projecting lon/lat boxes for Nearside views."""
        projection = getattr(self.ax, "projection", None)
        if isinstance(projection, ccrs.NearsidePerspective) and _is_platecarree(
            extent_crs
        ):
            lon0, lon1, lat0, lat1 = (float(v) for v in extent)
            xs = np.linspace(lon0, lon1, 33)
            ys = np.linspace(lat0, lat1, 33)
            edge_lon = np.concatenate(
                [xs, xs, np.full_like(ys, lon0), np.full_like(ys, lon1)]
            )
            edge_lat = np.concatenate(
                [np.full_like(xs, lat0), np.full_like(xs, lat1), ys, ys]
            )
            points = projection.transform_points(ccrs.PlateCarree(), edge_lon, edge_lat)
            finite = points[np.isfinite(points[:, :2]).all(axis=1)]
            if len(finite):
                bbox = [
                    finite[:, 0].min(),
                    finite[:, 0].max(),
                    finite[:, 1].min(),
                    finite[:, 1].max(),
                ]
                self.ax.set_extent(bbox, crs=projection)
                return
        self.ax.set_extent(extent, crs=extent_crs)

    # ------------------------------------------------------------------ #
    # rendering
    # ------------------------------------------------------------------ #
    def plot(
        self,
        *,
        kind: str = "pcolormesh",
        title: Any = _UNSET,
        subtitle: Any = _UNSET,
        attribution: Any = _UNSET,
        labels: Any = _UNSET,
        label_kwargs: Any = _UNSET,
        mask_below: Any = _UNSET,
        upsample: Any = _UNSET,
        smooth_sigma: Any = _UNSET,
        colorbar: Any = _UNSET,
        cbar_label: Any = _UNSET,
        cbar_ticks: Any = _UNSET,
        cbar_extend: Any = _UNSET,
        cbar_rect: Any = _UNSET,
        header: Any = _UNSET,
        header_loc: Any = _UNSET,
        title_fontsize: Any = _UNSET,
        subtitle_fontsize: Any = _UNSET,
        attribution_fontsize: Any = _UNSET,
        **kwargs: Any,
    ) -> Any:
        """Render the field and hero annotations; returns the GeoAxes.

        Options default to the constructor values and can be overridden
        here (pass ``None`` to clear a constructor title/labels/...).
        Remaining keywords go to ``pcolormesh``/``contourf`` (``cmap``,
        ``norm``, ``vmin``/``vmax``, ``levels``, ``shading``,
        ``rasterized``...), plus map features (``states``, ``gridlines``,
        ``extent``...) with the same meaning as in the constructor.
        """
        if kind not in ("pcolormesh", "contourf"):
            raise ValueError(
                "kind must be 'pcolormesh' or 'contourf' for a hero map; "
                "use mp.spatial for imshow/scatter hero-style fields."
            )

        def pick(name, override):
            return self._hero_options[name] if override is _UNSET else override

        title = pick("title", title)
        subtitle = pick("subtitle", subtitle)
        attribution = pick("attribution", attribution)
        labels = pick("labels", labels)
        label_kwargs = pick("label_kwargs", label_kwargs)
        mask_below = pick("mask_below", mask_below)
        upsample = int(pick("upsample", upsample))
        smooth_sigma = float(pick("smooth_sigma", smooth_sigma))
        colorbar = pick("colorbar", colorbar)
        cbar_label = pick("cbar_label", cbar_label)
        cbar_ticks = pick("cbar_ticks", cbar_ticks)
        cbar_extend = pick("cbar_extend", cbar_extend)
        cbar_rect = pick("cbar_rect", cbar_rect)
        header = pick("header", header)
        header_loc = pick("header_loc", header_loc)
        title_fontsize = pick("title_fontsize", title_fontsize)
        subtitle_fontsize = pick("subtitle_fontsize", subtitle_fontsize)
        attribution_fontsize = pick("attribution_fontsize", attribution_fontsize)
        if header_loc not in ("upper right", "upper left"):
            raise ValueError("header_loc must be 'upper right' or 'upper left'.")
        if upsample < 1:
            raise ValueError("upsample must be a positive integer.")
        if smooth_sigma < 0:
            raise ValueError("smooth_sigma must be >= 0.")

        options = {**self._plot_defaults, **kwargs}
        legacy_colorbar = options.pop("add_colorbar", _UNSET)
        if legacy_colorbar is not _UNSET:
            colorbar = bool(legacy_colorbar)
        cbar_kwargs = dict(
            options.pop("cbar_kwargs", None) or pick("cbar_kwargs", _UNSET) or {}
        )
        if isinstance(colorbar, dict):
            cbar_kwargs = {**colorbar, **cbar_kwargs}
            colorbar = True

        plot_lines = {}
        for key in _LINE_FEATURES:
            if key in options:
                plot_lines[key] = options.pop(key)
        extent_override = options.pop("extent", _UNSET)
        extent_crs_override = options.pop("extent_crs", None)

        # --- field values --------------------------------------------------
        field = grid_data(self.modelvar, self.lon_coord, self.lat_coord)
        field = self._spatial_render_data(field, self.lon_coord, self.lat_coord)
        lon_da, lat_da = field[self.lon_coord], field[self.lat_coord]
        regular = lon_da.ndim == lat_da.ndim == 1 and lon_da.dims != lat_da.dims
        values = np.asarray(field.values, dtype=float)
        lon_plot: Any = lon_da.values
        lat_plot: Any = lat_da.values

        smoothing = upsample > 1 or smooth_sigma > 0
        if smoothing:
            if not regular:
                raise ValueError(
                    "upsample/smooth_sigma require independent 1D lon/lat "
                    "coordinates; curvilinear grids are plotted unsmoothed."
                )
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                raise ValueError("Smoothing requires at least one finite value.")
            if mask_below is not None:
                fill = float(mask_below) - 1.0
            elif options.get("vmin") is not None:
                fill = float(options["vmin"])
            else:
                fill = float(finite.min())
            filled = np.where(np.isfinite(values), values, fill)
            if upsample > 1:
                from scipy.ndimage import gaussian_filter, zoom

                filled = zoom(filled, upsample, order=1)
                lon_plot = np.linspace(
                    float(lon_da.values[0]), float(lon_da.values[-1]), filled.shape[1]
                )
                lat_plot = np.linspace(
                    float(lat_da.values[0]), float(lat_da.values[-1]), filled.shape[0]
                )
            if smooth_sigma > 0:
                from scipy.ndimage import gaussian_filter

                filled = gaussian_filter(filled, sigma=smooth_sigma)
            values = filled

        if mask_below is not None:
            values = np.ma.masked_where(
                ~np.isfinite(values) | (values < float(mask_below)), values
            )

        # --- viewport --------------------------------------------------------
        extent = self._hero_extent if extent_override is _UNSET else extent_override
        extent_crs = extent_crs_override or self._hero_extent_crs
        if extent is not None:
            self._apply_extent(extent, extent_crs)
        elif not self._user_ax and _is_platecarree(self.data_crs):
            auto = [
                float(np.nanmin(lon_plot)),
                float(np.nanmax(lon_plot)),
                float(np.nanmin(lat_plot)),
                float(np.nanmax(lat_plot)),
            ]
            self._apply_extent(auto, ccrs.PlateCarree())

        # Basemap features supplied only to plot() draw below the field.
        basemap_options = {
            key: options.pop(key) for key in _BASEMAP_FEATURES if key in options
        }
        if basemap_options:
            self.add_features(**basemap_options)

        # --- the field -------------------------------------------------------
        options.setdefault("cmap", "viridis")
        options.setdefault("zorder", 5)
        if kind == "pcolormesh":
            options.setdefault("shading", "gouraud" if smoothing else "auto")
            options.setdefault("transform", self.data_crs)
            self.mappable = self.ax.pcolormesh(
                lon_plot, lat_plot, values, **get_plot_kwargs(**options)
            )
        else:
            options.setdefault("levels", 20)
            options.setdefault("transform", self.data_crs)
            self.mappable = self.ax.contourf(
                lon_plot, lat_plot, values, **get_plot_kwargs(**options)
            )

        # --- line features above the field ----------------------------------
        self._draw_line_features(plot_lines)

        # --- place labels -----------------------------------------------------
        if labels is not None:
            self._draw_labels(labels, label_kwargs or {})

        # --- pill colorbar ------------------------------------------------------
        if colorbar:
            self._draw_colorbar(
                field,
                cbar_label=cbar_label,
                cbar_ticks=cbar_ticks,
                cbar_extend=cbar_extend,
                cbar_rect=cbar_rect,
                cbar_kwargs=cbar_kwargs,
            )

        # --- header card and attribution ---------------------------------------
        if header and (title or subtitle):
            self._draw_header_card(
                title, subtitle, header_loc, title_fontsize, subtitle_fontsize
            )
        if attribution:
            halo = [pe.withStroke(linewidth=2.3, foreground=self.theme["halo"])]
            self.attribution_text = self.ax.text(
                0.985,
                0.015,
                attribution,
                transform=self.ax.transAxes,
                color=self.theme["muted"],
                fontsize=attribution_fontsize,
                fontweight="medium",
                va="bottom",
                ha="right",
                zorder=10,
                path_effects=halo,
            )

        # Atmospheric rim around the map outline.
        spine = self.ax.spines["geo"]
        spine.set_edgecolor(self.theme["rim"])
        spine.set_linewidth(self.theme["rim_width"])
        return self.ax

    def _draw_line_features(self, plot_lines: dict[str, Any]) -> None:
        """Draw coastline/border/state/gridline features above the field."""
        theme = self.theme
        defaults: dict[str, Any] = {
            "coastlines": {
                "edgecolor": theme["coastline"],
                "linewidth": 0.8,
                "zorder": 6,
            },
            "borders": {"edgecolor": theme["borders"], "linewidth": 0.8, "zorder": 6},
            "states": {"edgecolor": theme["states"], "linewidth": 0.5, "zorder": 6},
            "gridlines": {
                "draw_labels": False,
                "color": theme["gridline"],
                "alpha": theme["gridline_alpha"],
                "linestyle": "--",
                "linewidth": 0.55,
                "x_inline": False,
                "y_inline": False,
                "rotate_labels": False,
            },
        }
        if "countries" in self._line_features or "countries" in plot_lines:
            defaults["countries"] = dict(defaults["borders"])

        merged: dict[str, Any] = dict(defaults)
        for source in (self._line_features, plot_lines):
            for key in ("coastlines", "countries", "borders", "states", "gridlines"):
                if key not in source:
                    continue
                value = source[key]
                if value is False or value is None:
                    merged[key] = False
                elif value is True:
                    merged[key] = dict(defaults.get(key, defaults["borders"]))
                elif isinstance(value, dict):
                    merged[key] = {**defaults.get(key, defaults["borders"]), **value}
                else:
                    raise TypeError(f"{key} must be True, False, or a style dict.")

        registry = self._get_feature_registry(self.resolution)
        # borders/countries draw the same Natural Earth feature; avoid doubles.
        explicit_borders = "borders" in self._line_features or "borders" in plot_lines
        if merged.get("countries", False) is False:
            merged.pop("countries", None)
        elif explicit_borders:
            merged.pop("countries", None)
        else:
            merged.pop("borders", None)
        for key, style in merged.items():
            if style is False:
                continue
            if key == "gridlines":
                self._draw_gridlines(style)
            else:
                self.ax.add_feature(registry[key]["feature"], **style)

    def _draw_labels(self, labels: Any, label_kwargs: dict[str, Any]) -> None:
        options = dict(label_kwargs)
        uppercase = bool(options.pop("uppercase", True))
        marker = options.pop("marker", "o")
        marker_color = options.pop("marker_color", self.theme["label_marker"])
        marker_size = options.pop("marker_size", 3.5)
        text_kwargs: dict[str, Any] = {
            "fontsize": 8.2,
            "fontweight": "bold",
            "color": self.theme["text"],
            "va": "center",
            "zorder": 7,
        }
        text_kwargs.update(options)
        text_kwargs.setdefault(
            "path_effects",
            [pe.withStroke(linewidth=2.3, foreground=self.theme["halo"])],
        )
        for item in _normalize_labels(labels):
            (line,) = self.ax.plot(
                item["lon"],
                item["lat"],
                marker=marker,
                markersize=marker_size,
                color=marker_color,
                linestyle="none",
                transform=self.data_crs,
                zorder=7,
            )
            text = self.ax.text(
                item["lon"] + item["dx"],
                item["lat"] + item["dy"],
                item["name"].upper() if uppercase else item["name"],
                transform=self.data_crs,
                ha=item["ha"],
                **text_kwargs,
            )
            self.label_artists.extend([line, text])

    def _draw_colorbar(
        self, field, *, cbar_label, cbar_ticks, cbar_extend, cbar_rect, cbar_kwargs
    ) -> None:
        if "orientation" in cbar_kwargs or "cax" in cbar_kwargs:
            raise ValueError(
                "The hero pill colorbar is horizontal with its own axes; "
                "remove orientation/cax from cbar_kwargs."
            )
        kwargs = dict(cbar_kwargs)
        label = kwargs.pop("label", None) or cbar_label or variable_label(field)
        if cbar_ticks is not None:
            kwargs.setdefault("ticks", cbar_ticks)
        if cbar_extend is not None:
            kwargs.setdefault("extend", cbar_extend)

        rect = tuple(cbar_rect) if cbar_rect is not None else (0.25, 0.065, 0.50, 0.017)
        if len(rect) != 4 or rect[2] <= 0 or rect[3] <= 0:
            raise ValueError(
                "cbar_rect must be (left, bottom, width, height) with positive size."
            )
        left, bottom, width, height = (float(v) for v in rect)

        pill = FancyBboxPatch(
            (left - 0.03, bottom - 0.035),
            width + 0.06,
            height + 0.043,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            transform=self.fig.transFigure,
            facecolor=self.theme["card"],
            edgecolor=self.theme["card_edge"],
            linewidth=1.0,
            alpha=self.theme["card_alpha"],
            zorder=8,
        )
        self.fig.patches.append(pill)

        cax = self.fig.add_axes([left, bottom, width, height], zorder=10)
        cbar = self.fig.colorbar(
            self.mappable, cax=cax, orientation="horizontal", **kwargs
        )
        if label:
            cbar.set_label(
                label,
                color=self.theme["subtitle"],
                fontsize=10.5,
                fontweight="bold",
                labelpad=6,
            )
        cbar.ax.tick_params(
            colors=self.theme["text"], labelsize=9.5, length=3.5, width=0.9
        )
        cbar.outline.set_edgecolor(self.theme["card_edge"])
        cbar.outline.set_linewidth(0.8)
        self.colorbars.append(cbar)

    def _draw_header_card(
        self, title, subtitle, header_loc, title_fontsize, subtitle_fontsize
    ):
        theme = self.theme
        right = header_loc == "upper right"
        anchor_x = 0.964 if right else 0.036
        ha = "right" if right else "left"
        texts = []
        title_text = subtitle_text = None
        if title:
            title_text = self.ax.text(
                anchor_x,
                0.968,
                title,
                transform=self.ax.transAxes,
                color=theme["title"],
                fontsize=title_fontsize,
                fontweight="bold",
                va="top",
                ha=ha,
                zorder=11,
            )
            texts.append(title_text)
        if subtitle:
            subtitle_text = self.ax.text(
                anchor_x,
                0.927,
                subtitle,
                transform=self.ax.transAxes,
                color=theme["subtitle"],
                fontsize=subtitle_fontsize,
                fontweight="medium",
                va="top",
                ha=ha,
                zorder=11,
            )
            texts.append(subtitle_text)

        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        inv_axes = self.ax.transAxes.inverted()

        def bbox_of(text):
            return inv_axes.transform_bbox(text.get_window_extent(renderer))

        if title_text is not None and subtitle_text is not None:
            # Stack the subtitle under the measured title (wrapping-safe).
            subtitle_text.set_position((anchor_x, bbox_of(title_text).y0 - 0.012))
            self.fig.canvas.draw()
            renderer = self.fig.canvas.get_renderer()

        boxes = [bbox_of(t) for t in texts]
        pad_x, pad_y = 0.022, 0.018
        card_y = min(b.y0 for b in boxes) - pad_y
        card_h = max(b.y1 for b in boxes) + pad_y - card_y
        if right:
            card_x = min(b.x0 for b in boxes) - pad_x
            card_w = 0.982 - card_x
            accent_x = card_x + card_w - 0.005
        else:
            card_x = 0.018
            card_w = max(b.x1 for b in boxes) + pad_x - card_x
            accent_x = card_x

        card = FancyBboxPatch(
            (card_x, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.0,rounding_size=0.014",
            transform=self.ax.transAxes,
            facecolor=theme["card"],
            edgecolor=theme["card_edge"],
            linewidth=1.1,
            alpha=theme["card_alpha"],
            zorder=9,
        )
        self.ax.add_patch(card)
        accent = Rectangle(
            (accent_x, card_y + 0.006),
            0.005,
            card_h - 0.012,
            transform=self.ax.transAxes,
            facecolor=theme["accent"],
            edgecolor="none",
            alpha=0.95,
            zorder=10,
        )
        self.ax.add_patch(accent)
        self.header_card = card
        self.header_texts = texts
        return card
