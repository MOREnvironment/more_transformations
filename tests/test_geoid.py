import pytest

# Test points published with the grid by its producer (NIMA/NGA, EGM96, file OUTINTPT.DAT): latitude, longitude
# (0..360) and the undulation [m] interpolated there from the same 15' grid with a spline. The bilinear
# interpolation differs from it by up to a few centimetres at these points, so the points are compared with a
# tolerance of 0.08 m.
NGA_POINTS = [
    (38.628155, 269.779155, -31.628),
    (-14.621217, 305.021114, -2.969),
    (46.874319, 102.448729, -43.575),
    (-23.617446, 133.874712, 15.871),
    (38.625473, 359.9995, 50.066),
    (-0.466744, 0.0023, 17.329),
]

# Nodes of the original grid file, given to 0.001 m there; the package stores centimetres.
NGA_NODES = [
    (90.0, 0.0, 13.606),
    (-90.0, 123.0, -29.534),
    (0.0, 0.0, 17.162),
    (0.0, 90.0, -63.236),
    (45.0, 10.0, 39.049),
    (63.5, 10.5, 39.664),
    (-30.0, 150.0, 31.691),
    (10.0, 180.0, 12.684),
    (-60.0, 300.0, 20.199),
    (20.0, 204.5, 21.647),
]


def test_the_published_test_points_agree_with_the_interpolation_within_the_interpolation_error():
    import numpy as np

    from more_transformations import geoid

    lat, lon, expected = np.array(NGA_POINTS).T
    np.testing.assert_allclose(geoid.undulation(lat, lon), expected, atol=0.08)


def test_the_grid_nodes_are_reproduced_to_the_centimetre():
    from more_transformations import geoid

    for lat, lon, expected in NGA_NODES:
        assert geoid.undulation(lat, lon) == pytest.approx(expected, abs=0.005 + 1e-9)


def test_grid_shape_extremes_and_seam():
    import numpy as np

    from more_transformations import geoid

    g = geoid._grid()
    assert g.shape == (721, 1441) and g.dtype == np.float64 and not g.flags.writeable
    assert g.min() == pytest.approx(-106.99, abs=0.005 + 1e-9) and g.max() == pytest.approx(85.39, abs=0.005 + 1e-9)
    assert np.array_equal(g[:, 0], g[:, -1])  # 0 and 360 degrees
    assert np.all(g[0] == g[0, 0]) and np.all(g[-1] == g[-1, 0])  # the poles are one value
    assert g[0, 0] == pytest.approx(-29.534, abs=0.005 + 1e-9) and g[-1, 0] == pytest.approx(13.606, abs=0.005 + 1e-9)


def test_interpolation_error_of_the_grid_is_small():
    # bilinear value at every cell centre against the local cubic through the 4 x 4 surrounding nodes
    import numpy as np

    from more_transformations import geoid

    g = geoid._grid()[:, :-1]
    rows = np.arange(1, 719)
    w = np.array([-1.0, 9.0, 9.0, -1.0]) / 16.0
    cubic = np.zeros((718, 1440))
    for da, wa in zip((-1, 0, 1, 2), w):
        for db, wb in zip((-1, 0, 1, 2), w):
            cubic += wa * wb * g[rows + da][:, (np.arange(1440) + db) % 1440]
    lat = (rows[:, None] + 0.5) * 0.25 - 90.0
    lon = (np.arange(1440)[None, :] + 0.5) * 0.25
    err = np.abs(geoid.undulation(lat, lon) - cubic)
    assert np.sqrt(np.mean(err**2)) < 0.06
    assert np.percentile(err, 99) < 0.25
    assert err.max() < 1.2


def test_a_batch_equals_the_stacked_single_results_and_a_single_input_gives_a_float():
    import numpy as np

    from more_transformations import geoid

    rng = np.random.default_rng(3)
    lat, lon = rng.uniform(-90, 90, 20), rng.uniform(-180, 360, 20)
    batch = geoid.undulation(lat, lon)
    assert batch.shape == (20,)
    assert [geoid.undulation(a, b) for a, b in zip(lat, lon)] == batch.tolist()
    assert isinstance(geoid.undulation(63.43, 10.4), float)
    assert isinstance(geoid.undulation(np.float64(63.43), np.array(10.4)), float)
    assert geoid.undulation([63.43, 0.0], [10.4, 0.0]).tolist() == [geoid.undulation(63.43, 10.4), geoid.undulation(0.0, 0.0)]


def test_arguments_broadcast_to_the_common_shape():
    import numpy as np

    from more_transformations import geoid

    lat, lon = np.array([[10.0], [20.0], [30.0]]), np.array([[0.0, 90.0, 180.0, 270.0]])
    grid = geoid.undulation(lat, lon)
    assert grid.shape == (3, 4)
    for i in range(3):
        for j in range(4):
            assert grid[i, j] == geoid.undulation(lat[i, 0], lon[0, j])
    assert geoid.undulation(np.zeros((2, 3)), 10.0).shape == (2, 3)
    with pytest.raises(ValueError):
        geoid.undulation(np.zeros(3), np.zeros(4))


def test_longitude_wraps_around():
    import numpy as np

    from more_transformations import geoid

    base = geoid.undulation(63.43, 10.4)
    for lon in (-349.6, 370.4, 730.4, -709.6):
        assert geoid.undulation(63.43, lon) == pytest.approx(base, abs=1e-9)
    assert geoid.undulation(10.0, -170.0) == pytest.approx(geoid.undulation(10.0, 190.0), abs=1e-12)
    assert geoid.undulation(10.0, 360.0) == geoid.undulation(10.0, 0.0)
    assert geoid.undulation(10.0, -1e-20) == pytest.approx(geoid.undulation(10.0, 0.0), abs=1e-6)
    # across the seam the interpolation is continuous
    assert geoid.undulation(10.0, 359.9999) == pytest.approx(geoid.undulation(10.0, 0.0001), abs=1e-3)
    lon = np.linspace(-180, 180, 7)
    assert np.allclose(geoid.undulation(5.0, lon), geoid.undulation(5.0, np.mod(lon, 360.0)))


def test_the_poles_do_not_depend_on_the_longitude():
    import numpy as np

    from more_transformations import geoid

    lon = np.linspace(-180.0, 360.0, 13)
    north, south = geoid.undulation(90.0, lon), geoid.undulation(-90.0, lon)
    assert np.all(north == north[0]) and np.all(south == south[0])
    assert north[0] == pytest.approx(13.606, abs=0.006) and south[0] == pytest.approx(-29.534, abs=0.006)
    assert geoid.undulation(89.9999, 30.0) == pytest.approx(north[0], abs=1e-2)


def test_radians_give_the_same_undulation():
    import numpy as np
    import pytest

    from more_transformations import geoid

    lat, lon = np.array([63.43, -14.62, 90.0]), np.array([10.4, 305.0, 0.0])
    np.testing.assert_allclose(geoid.undulation(np.radians(lat), np.radians(lon), unit="rad"), geoid.undulation(lat, lon),
                               atol=1e-9)
    assert geoid.undulation(np.pi / 2, 0.0, unit="rad") == geoid.undulation(90.0, 0.0)
    big = np.finfo(float).max  # a radian longitude too large for degrees(): reduced modulo 2 pi first, finite, no warning
    assert np.isfinite(geoid.undulation(0.0, big, unit="rad"))
    assert np.isfinite(geoid.undulation(0.0, -big, unit="rad"))
    with pytest.raises(ValueError):
        geoid.undulation(0.0, np.inf, unit="rad")


def test_bad_input_is_refused():
    import numpy as np

    from more_transformations import geoid

    for lat in (90.001, -90.001, 180.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            geoid.undulation(lat, 0.0)
    for lon in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            geoid.undulation(0.0, lon)
    with pytest.raises(ValueError):
        geoid.undulation([0.0, 91.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        geoid.undulation(2.0, 0.0, unit="rad")  # 2 rad is beyond the pole
    for unit in ("degrees", "RAD", ""):
        with pytest.raises(ValueError):
            geoid.undulation(0.0, 0.0, unit=unit)
    for bad in ("1", None, object(), 1 + 2j):
        with pytest.raises(TypeError):
            geoid.undulation(bad, 0.0)
        with pytest.raises(TypeError):
            geoid.undulation(0.0, bad)
    with pytest.raises(TypeError):
        geoid.undulation(0.0, 0.0, "rad")


def test_h_is_orthometric_height_plus_undulation():
    from more_transformations import geoid

    assert geoid.undulation(63.43, 10.4) + 10.0 == pytest.approx(49.948, abs=1e-9)


def test_namespace_class_and_import_without_loading_the_grid():
    import subprocess
    import sys

    from more_transformations import geoid
    from more_transformations.geoid import Geoid

    assert geoid.__all__ == ["undulation"]
    assert Geoid.undulation is geoid.undulation
    assert {n for n in vars(Geoid) if not n.startswith("__")} == set(geoid.__all__)
    code = (
        "import more_transformations as m; from more_transformations import geoid;"
        "assert geoid._grid.cache_info().currsize == 0;"
        "geoid.undulation(0.0, 0.0);"
        "assert geoid._grid.cache_info().currsize == 1;"
        "assert 'casadi' not in __import__('sys').modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_geoid_has_no_casadi_form():
    import importlib.util

    from more_transformations import casadi as _  # noqa: F401  (the subpackage imports casadi)

    assert importlib.util.find_spec("more_transformations.casadi.geoid") is None
    assert importlib.util.find_spec("more_transformations.casadi.magnetic") is None
