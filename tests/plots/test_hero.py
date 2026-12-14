"""HeroPlot/mp.hero: dark presentation maps for any single field."""

import cartopy.crs as ccrs
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import monet_plots as mp
from monet_plots.plots.hero import HeroPlot


@pytest.fixture(autouse=True)
def clean_figures():
    yield
    plt.close("all")


@pytest.fixture
def field():
    return xr.DataArray(
        np.arange(60.0).reshape(6, 10),
        dims=("lat", "lon"),
        coords={
            "lat": np.linspace(25, 50, 6),
            "lon": np.linspace(-125, -66, 10),
        },
        name="refc",
        attrs={"long_name": "Composite Reflectivity", "units": "dBZ"},
    )


@pytest.fixture
def global_field():
    return xr.DataArray(
        np.sin(np.deg2rad(np.linspace(-180, 180, 18)))[None, :] * np.ones((9, 18)),
        dims=("lat", "lon"),
        coords={
            "lat": np.linspace(-88, 88, 9),
            "lon": np.linspace(-180, 180, 18),
        },
        name="temp",
        attrs={"long_name": "Temperature", "units": "K"},
    )


def test_hero_renders_field_header_and_pill_colorbar(field):
    result = HeroPlot(
        field,
        title="Composite Reflectivity Forecast",
        subtitle="Init.: 0000 UTC 24 Nov 2026 | Valid: 0600 UTC 24 Nov 2026 (F006)",
        attribution="Data: NOAA/NWS/OMD",
        resolution="110m",
    )
    result.plot(vmin=0, vmax=60, cmap="turbo")
    assert result.mappable.norm.vmin == 0
    assert result.mappable.norm.vmax == 60
    assert result.mappable.cmap.name == "turbo"
    # Dark hero theme is applied to the figure and axes.
    assert result.fig.get_facecolor()[:3] == pytest.approx(mcolors.to_rgb("#04060a"))
    assert result.ax.get_facecolor()[:3] == pytest.approx(mcolors.to_rgb("#04060a"))
    texts = [t.get_text() for t in result.ax.texts]
    assert "Composite Reflectivity Forecast" in texts
    assert any(t.startswith("Init.:") for t in texts)
    assert "Data: NOAA/NWS/OMD" in texts
    assert result.header_card is not None
    assert result.header_card in result.ax.patches
    assert len(result.colorbars) == 1
    # Horizontal colorbars label the x-axis.
    assert result.colorbars[0].ax.get_xlabel() == "Composite Reflectivity (dBZ)"
    assert result.colorbars[0].orientation == "horizontal"


def test_hero_function_dataset_var_name_and_save(field, tmp_path):
    result = mp.hero(
        field.to_dataset(),
        var_name="refc",
        title="Reflectivity",
        cbar_ticks=[0, 20, 40, 59],
        resolution="110m",
        figsize=(8, 6),
    )
    assert isinstance(result, HeroPlot)
    assert result.mappable is not None
    np.testing.assert_allclose(result.colorbars[0].get_ticks(), [0, 20, 40, 59])
    path = tmp_path / "hero.png"
    result.save(path, dpi=50)
    assert path.stat().st_size > 1000


def test_default_projection_is_nearsidep_centered_on_extent(field):
    result = mp.hero(
        field,
        extent=(-125, -66, 24, 51),
        resolution="110m",
        colorbar=False,
    )
    assert isinstance(result.ax.projection, ccrs.NearsidePerspective)
    params = result.ax.projection.proj4_params
    assert params["lon_0"] == pytest.approx(-95.5)
    assert params["lat_0"] == pytest.approx(37.5)
    assert params["h"] == pytest.approx(3_400_000)


def test_center_override_and_explicit_global_projection(field, global_field):
    result = mp.hero(field, center=(-136, 39), resolution="110m", colorbar=False)
    params = result.ax.projection.proj4_params
    assert params["lon_0"] == pytest.approx(-136)
    assert params["lat_0"] == pytest.approx(39)
    result.close()

    # Global extents switch to EqualEarth by default...
    result = mp.hero(
        global_field,
        extent=(-180, 180, -90, 90),
        resolution="110m",
        colorbar=False,
    )
    assert isinstance(result.ax.projection, ccrs.EqualEarth)
    result.close()

    # ...unless the caller says otherwise.
    result = mp.hero(
        global_field,
        extent=(0, 360, -85, 85),
        projection=ccrs.PlateCarree(central_longitude=180),
        resolution="110m",
        colorbar=False,
    )
    assert isinstance(result.ax.projection, ccrs.PlateCarree)
    assert not isinstance(result.ax.projection, ccrs.EqualEarth)


def test_labels_mask_and_smoothing(field):
    labels = [
        {"name": "Seattle", "lon": -122.33, "lat": 47.61},
        ("Los Angeles", -118.24, 34.05, 0.45, -0.20, "left"),
    ]
    result = mp.hero(
        field,
        labels=labels,
        mask_below=30,
        upsample=2,
        smooth_sigma=0.8,
        resolution="110m",
        colorbar=False,
    )
    texts = [t.get_text() for t in result.ax.texts]
    assert "SEATTLE" in texts and "LOS ANGELES" in texts
    assert len(result.label_artists) == 4
    array = result.mappable.get_array()
    # 2x upsampled in both dimensions, smoothed values masked below 30.
    assert array.shape == (12, 20)
    assert np.ma.count_masked(array) > 0
    assert np.nanmin(array) >= 29.0  # masked values excluded from the min


def test_labels_dataframe(field):
    labels = pd.DataFrame(
        {
            "city": ["Denver"],
            "longitude": [-104.99],
            "latitude": [39.74],
            "dx": [-0.5],
            "ha": ["right"],
        }
    )
    result = mp.hero(
        field,
        labels=labels,
        resolution="110m",
        colorbar=False,
        label_kwargs={"uppercase": False},
    )
    assert "Denver" in [t.get_text() for t in result.ax.texts]


def test_contourf_kind_and_no_colorbar(field):
    result = mp.hero(
        field,
        kind="contourf",
        levels=[0, 20, 40, 59],
        resolution="110m",
        states=False,
        gridlines=False,
    )
    np.testing.assert_equal(result.mappable.levels, [0, 20, 40, 59])
    np.testing.assert_equal(result.colorbars[0].boundaries, [0, 20, 40, 59])
    result.close()

    result = mp.hero(field, colorbar=False, resolution="110m")
    assert result.colorbars == []
    assert result.header_card is None  # no title/subtitle given


def test_theme_override_and_header_locations(field):
    result = mp.hero(
        field,
        title="Left Title",
        header_loc="upper left",
        theme={"figure": "#101010", "accent": "#ff0000"},
        resolution="110m",
        colorbar=False,
    )
    assert result.fig.get_facecolor()[:3] == pytest.approx(mcolors.to_rgb("#101010"))
    assert result.header_card is not None
    assert result.header_card.get_facecolor()[0] > 0  # card face color set
    title_text = result.header_texts[0]
    assert title_text.get_color() == "#ff0000"
    result.close()

    result = mp.hero(
        field, title="No Card", header=False, resolution="110m", colorbar=False
    )
    assert result.header_card is None
    assert "No Card" not in [t.get_text() for t in result.ax.texts]
    result.close()

    with pytest.raises(ValueError, match="theme"):
        mp.hero(field, theme={"bogus": "#ffffff"})


def test_existing_axes_are_reused(field):
    fig, ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
    ax.set_extent([-120, -70, 20, 55])
    result = mp.hero(
        field, ax=ax, title="Existing axes", resolution="110m", colorbar=False
    )
    assert result.ax is ax
    assert result.fig is fig
    # Caller-set viewport is preserved (lon bounds unchanged by hero).
    assert result.ax.get_extent()[:2] == pytest.approx([-120, -70])


def test_input_field_is_not_modified(field):
    before = field.copy(deep=True)
    mp.hero(field, title="Copy", resolution="110m", colorbar=False)
    xr.testing.assert_identical(field, before)


def test_hero_errors(field):
    with pytest.raises(ValueError, match="2D DataArray"):
        mp.hero(xr.concat([field, field], dim="time"), resolution="110m")
    with pytest.raises(ValueError, match="var_name"):
        mp.hero(field.to_dataset().assign(other=field), resolution="110m")
    with pytest.raises(ValueError, match="kind must be"):
        mp.hero(field, kind="imshow", resolution="110m")
    with pytest.raises(ValueError, match="header_loc"):
        mp.hero(field, header_loc="center", resolution="110m")
    with pytest.raises(TypeError, match="xarray"):
        mp.hero(np.zeros((3, 3)), resolution="110m")

    lon2d, lat2d = np.meshgrid(field.lon.values, field.lat.values)
    curvilinear = xr.DataArray(
        field.values,
        dims=("j", "i"),
        coords={
            "longitude": (("j", "i"), lon2d),
            "latitude": (("j", "i"), lat2d),
        },
    )
    with pytest.raises(ValueError, match="1D lon/lat"):
        mp.hero(curvilinear, smooth_sigma=1.0, resolution="110m")
