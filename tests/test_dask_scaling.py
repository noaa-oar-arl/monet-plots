"""Dask scaling guards: lazy paths must match eager results exactly.

Each test compares a chunked (irregular chunks) lazy computation against
the eager NumPy/pandas reference and asserts identical plotted/reduced
values. Sizes are kept small (<1M elements); benchmarks/bench_dask_scaling.py
covers representative large-array timing/memory.
"""

import matplotlib

matplotlib.use("Agg")

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from monet_plots.plot_utils import coarsen_for_display, is_lazy
from monet_plots.plots.rank_histogram import RankHistogramPlot
from monet_plots.plots.windrose import Windrose
from monet_plots.verification_metrics import (
    compute_binned_quantiles,
    compute_radar_metrics,
)


def _bars_and_expected(plot):
    bars = [tuple(float(v) for v in c.datavalues) for c in plot.ax.containers]
    expected = [float(ln.get_ydata()[0]) for ln in plot.ax.lines]
    return bars, expected


def test_rank_histogram_lazy_matches_eager_plain_and_counts():
    rng = np.random.default_rng(0)
    ranks = rng.integers(0, 21, 200_000).astype(float)
    ranks[::10007] = np.nan
    ranks[5] = 25  # out of range for n_members=20
    ranks[6] = 1.5  # non-integer rank
    data = xr.DataArray(ranks.reshape(400, 500), dims=("t", "x"), name="rank")

    for normalize in (True, False):
        eager = RankHistogramPlot()
        eager.plot(data, rank_col="rank", n_members=20, normalize=normalize)
        lazy = RankHistogramPlot()
        lazy.plot(
            data.chunk({"t": 7, "x": 13}),
            rank_col="rank",
            n_members=20,
            normalize=normalize,
        )
        assert _bars_and_expected(lazy) == _bars_and_expected(eager)


def test_rank_histogram_lazy_matches_eager_grouped():
    rng = np.random.default_rng(1)
    ranks = rng.integers(0, 11, 200_000).astype(float)
    labels = rng.integers(0, 3, 200_000).astype(float)
    labels[::99991] = np.nan
    ds = xr.Dataset(
        {
            "rank": (("t", "x"), ranks.reshape(400, 500)),
            "lead": (("t", "x"), labels.reshape(400, 500)),
        }
    )
    eager = RankHistogramPlot()
    eager.plot(ds, rank_col="rank", n_members=10, label_col="lead")
    lazy = RankHistogramPlot()
    lazy.plot(
        ds.chunk({"t": 17, "x": 53}),
        rank_col="rank",
        n_members=10,
        label_col="lead",
    )
    assert _bars_and_expected(lazy) == _bars_and_expected(eager)


def test_radar_metrics_lazy_matches_eager():
    rng = np.random.default_rng(7)
    obs = rng.random(200_000) * 10
    mod = obs + rng.random(200_000)
    obs[::997] = np.nan
    mod[::613] = np.inf
    expected = compute_radar_metrics(obs, mod)
    lazy = compute_radar_metrics(
        xr.DataArray(da.from_array(obs, chunks=10_000)),
        xr.DataArray(da.from_array(mod, chunks=7_777)),
    )
    for var in expected.data_vars:
        assert float(lazy[var]) == pytest.approx(float(expected[var]), abs=1e-8)


def test_binned_quantiles_chunked_matches_eager():
    rng = np.random.default_rng(3)
    shape = (20, 4000)
    values = xr.DataArray(rng.random(shape) * 300, dims=("t", "x"))
    heights = xr.DataArray(rng.random(shape) * 1000, dims=("t", "x"))
    heights.values[::997] = np.nan
    expected = compute_binned_quantiles(values, heights, bins=10).compute()
    lazy = compute_binned_quantiles(
        values.chunk({"t": 4, "x": 999}), heights.chunk({"t": 4, "x": 999}), bins=10
    )
    for var in expected.data_vars:
        np.testing.assert_allclose(
            lazy[var].values, expected[var].values, equal_nan=True
        )


def test_windrose_lazy_histogram_matches_eager():
    rng = np.random.default_rng(5)
    shape = (101, 100)
    wd = xr.DataArray(rng.random(shape) * 360, dims=("y", "x"))
    ws = xr.DataArray(rng.random(shape) * 30, dims=("y", "x"))
    eager = Windrose(wd=wd, ws=ws)
    lazy = Windrose(wd=wd.chunk({"y": 7, "x": 13}), ws=ws.chunk({"y": 29, "x": 3}))
    for percentage in (False, True):
        h_eager, dir_e, speed_e = eager._compute_windrose_histogram(
            bins=8, rose_bins=4, percentage=percentage
        )
        h_lazy, dir_l, speed_l = lazy._compute_windrose_histogram(
            bins=8, rose_bins=4, percentage=percentage
        )
        np.testing.assert_array_equal(h_lazy, h_eager)
        np.testing.assert_array_equal(dir_l, dir_e)
        np.testing.assert_array_equal(speed_l, speed_e)


def test_coarsen_for_display_caps_dims_and_stays_lazy():
    field = xr.DataArray(
        da.random.default_rng(0).random((2100, 100), chunks=(128, 100)),
        dims=("lat", "lon"),
        coords={"lat": np.linspace(0, 21, 2100), "lon": np.linspace(0, 1, 100)},
    )
    display = coarsen_for_display(field)
    assert display.sizes["lat"] <= 2048
    assert is_lazy(display)
    small = field.isel(lat=slice(0, 10))
    assert coarsen_for_display(small) is small


def test_kde_sample_cap_identity_and_selection(monkeypatch):
    from monet_plots.plots import kde as kde_mod

    values = np.linspace(0, 1, 100_000)
    capped, _ = kde_mod._limit_sample(values)
    assert capped is values

    monkeypatch.setattr(kde_mod, "_KDE_MAX_SAMPLES", 1_000)
    weights = np.ones(100_000)
    capped, capped_w = kde_mod._limit_sample(values, weights)
    assert len(capped) == 1_000
    assert len(capped_w) == 1_000
    # Selection is deterministic across calls and, for increasing input,
    # strictly increasing (sorted indices drawn without replacement).
    capped_again, _ = kde_mod._limit_sample(values)
    np.testing.assert_array_equal(capped, capped_again)
    assert np.all(np.diff(capped) > 0)


def test_kde_sample_cap_does_not_alias_periodic_values(monkeypatch):
    from monet_plots.plots import kde as kde_mod
    from monet_plots.plots.kde import KDEPlot

    monkeypatch.setattr(kde_mod, "_KDE_MAX_SAMPLES", 1_000)
    # Alternating two-value pattern: a stride-10 subsample (the old
    # selection for 10000 samples capped at 1000) is identically zero.
    values = np.tile([0.0, 1.0], 5_000)
    capped, _ = kde_mod._limit_sample(values.reshape(1, -1))
    assert np.ptp(capped) == np.ptp(values)

    plot = KDEPlot()
    plot.plot(x=values.copy())
    assert len(plot.ax.get_lines()) >= 1


def _assert_radar_parity(obs, mod):
    expected = compute_radar_metrics(
        np.asarray(obs, dtype=float), np.asarray(mod, dtype=float)
    )
    lazy = compute_radar_metrics(
        xr.DataArray(da.from_array(np.asarray(obs, dtype=float), chunks=3)),
        xr.DataArray(da.from_array(np.asarray(mod, dtype=float), chunks=2)),
    )
    for var in expected.data_vars:
        exp = float(expected[var])
        got = float(lazy[var])
        if np.isnan(exp):
            assert np.isnan(got), f"{var}: expected NaN, got {got}"
        else:
            assert got == pytest.approx(exp, abs=1e-8), var


def test_radar_metrics_lazy_matches_eager_degenerate():
    cases = [
        ([2.0], [2.0]),  # n=1 identical
        ([2.0], [5.0]),  # n=1 different
        ([2.0] * 6, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),  # constant obs
        ([2.0] * 6, [2.0] * 6),  # constant both, identical
        ([2.0] * 6, [5.0] * 6),  # constant both, different
        ([0.0] * 6, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),  # zero obs
        ([-2.0, -1.0, 0.0, 1.0, 2.0], [-1.0, -1.0, 0.0, 1.0, 1.0]),  # mean(obs)=0
    ]
    for obs, mod in cases:
        _assert_radar_parity(obs, mod)


def test_radar_metrics_lazy_empty_raises():
    with pytest.raises(ValueError, match="cannot be empty"):
        compute_radar_metrics(
            xr.DataArray(da.from_array(np.array([np.nan, np.nan]), chunks=1)),
            xr.DataArray(da.from_array(np.array([1.0, np.nan]), chunks=1)),
        )


def test_radar_metrics_lazy_matches_eager_large_offset():
    rng = np.random.default_rng(11)
    obs = 1e9 + rng.normal(0, 1, 2_000)
    mod = obs + rng.normal(0, 0.5, 2_000)
    expected = compute_radar_metrics(obs, mod)
    lazy = compute_radar_metrics(
        xr.DataArray(da.from_array(obs, chunks=333)),
        xr.DataArray(da.from_array(mod, chunks=271)),
    )
    for var in expected.data_vars:
        assert float(lazy[var]) == pytest.approx(float(expected[var]), abs=1e-6), var


def test_rank_histogram_lazy_matches_eager_mixed_backends():
    rng = np.random.default_rng(12)
    ranks = rng.integers(0, 4, 600).astype(float)
    labels = np.tile(np.array([1.0, 2.0]), 300)
    # Rank is Dask-backed; the group variable stays eager NumPy.
    ds = xr.Dataset(
        {
            "rank": (("t", "x"), da.from_array(ranks.reshape(20, 30), chunks=(3, 7))),
            "lead": (("t", "x"), labels.reshape(20, 30)),
        }
    )
    eager_ds = xr.Dataset(
        {
            "rank": (("t", "x"), ranks.reshape(20, 30)),
            "lead": (("t", "x"), labels.reshape(20, 30)),
        }
    )
    for label_col in ("lead",):
        eager = RankHistogramPlot()
        eager.plot(eager_ds, rank_col="rank", n_members=3, label_col=label_col)
        lazy = RankHistogramPlot()
        lazy.plot(ds, rank_col="rank", n_members=3, label_col=label_col)
        assert _bars_and_expected(lazy) == _bars_and_expected(eager)


def test_windrose_broadcast_shapes_match_eager():
    rng = np.random.default_rng(13)
    shape = (50, 20)
    wd_full = rng.random(shape) * 360
    ws_full = rng.random(shape) * 30
    cases = [
        (wd_full[:, :1], ws_full),  # (50, 1) x (50, 20)
        (wd_full[:1, :], ws_full),  # (1, 20) x (50, 20)
        (wd_full[:1, :1], ws_full),  # (1, 1) x (50, 20)
    ]
    for wd_np, ws_np in cases:
        eager = Windrose(wd=xr.DataArray(wd_np), ws=xr.DataArray(ws_np))
        lazy = Windrose(
            wd=xr.DataArray(da.from_array(wd_np, chunks=(7, 20))),
            ws=xr.DataArray(da.from_array(ws_np, chunks=(11, 3))),
        )
        h_eager, _, _ = eager._compute_windrose_histogram(bins=8, rose_bins=4)
        h_lazy, _, _ = lazy._compute_windrose_histogram(bins=8, rose_bins=4)
        np.testing.assert_array_equal(h_lazy, h_eager)


def test_windrose_incompatible_shapes_raise_clear_error():
    wd = xr.DataArray(np.zeros((50, 2)))
    ws = xr.DataArray(da.from_array(np.zeros((50, 20)), chunks=(7, 20)))
    plot = Windrose(wd=wd, ws=ws)
    with pytest.raises(ValueError, match="broadcast"):
        plot._compute_windrose_histogram(bins=8, rose_bins=4)


def _spike_field():
    field = np.zeros((2100, 60))
    field[0, 0] = -100.0
    field[10, 10] = 100.0
    return xr.DataArray(
        field,
        dims=("lat", "lon"),
        coords={"lat": np.linspace(0, 21, 2100), "lon": np.linspace(0, 1, 60)},
    )


def test_spatial_imshow_partial_limits_use_original_range():
    from monet_plots.plots.spatial_imshow import SpatialImshowPlot

    field = _spike_field()
    plot = SpatialImshowPlot(field, None)
    plot.plot(vmin=-10.0)
    assert plot.mappable.norm.vmax == 100.0

    plot = SpatialImshowPlot(field, None)
    plot.plot(vmax=10.0)
    assert plot.mappable.norm.vmin == -100.0


def test_spatial_imshow_gridobj_coarsens_for_display():
    from monet_plots.plots.spatial_imshow import SpatialImshowPlot

    class FakeGridObj:
        variables = {
            "LON": np.linspace(-120, -70, 60),
            "LAT": np.linspace(25, 50, 2100),
        }

    plot = SpatialImshowPlot(_spike_field(), FakeGridObj())
    plot.plot()
    assert plot.mappable.get_array().shape[0] <= 2048
    assert plot.mappable.norm.vmax == 100.0


def test_bench_peak_rss_unit_conversion():
    import importlib.util
    from pathlib import Path

    bench_path = (
        Path(__file__).resolve().parent.parent / "benchmarks" / "bench_dask_scaling.py"
    )
    spec = importlib.util.spec_from_file_location("bench_dask_scaling", bench_path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    # macOS reports bytes; Linux reports KiB (ru_maxrss conventions).
    assert bench.ru_maxrss_mb(5e6, "darwin") == pytest.approx(5.0)
    assert bench.ru_maxrss_mb(5e8, "darwin") == pytest.approx(500.0)
    assert bench.ru_maxrss_mb(5e5, "linux") == pytest.approx(500.0)
    assert bench.ru_maxrss_mb(12e6, "linux") == pytest.approx(12_000.0)
