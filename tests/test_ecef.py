import numpy as np
import pytest

from more_transformations import ecef, flat_earth
from more_transformations.ecef import ECEF
from more_transformations.flat_earth import FlatEarth

A = 6378137.0  # WGS-84 semi-major axis [m]


def test_equator_and_pole_closed_forms():
    np.testing.assert_allclose(ecef.llh_to_ecef(0.0, 0.0, 0.0), [A, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(ecef.llh_to_ecef(0.0, 90.0, 100.0), [0.0, A + 100.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(ecef.llh_to_ecef(90.0, 0.0, 0.0)[2], 6356752.314245, atol=1e-5)


def test_ned_ecef_round_trip_and_direction_of_north():
    ref = (63.4, 10.4, 20.0)

    xyz = ecef.ned_to_ecef(100.0, -50.0, 5.0, *ref)

    np.testing.assert_allclose(ecef.ecef_to_ned(*xyz, *ref), [100.0, -50.0, 5.0], atol=1e-6)
    lat, lon, h = ecef.ecef_to_llh(*ecef.ned_to_ecef(1000.0, 0.0, 0.0, *ref))
    assert lat > ref[0] and abs(lon - ref[1]) < 1e-9


def test_casadi_llh_to_ecef_matches_numpy():
    import casadi as ca
    from more_transformations.casadi import ecef as ecef_ca

    expected = ecef.llh_to_ecef(63.4, 10.4, 20.0)

    result = ecef_ca.llh_to_ecef(63.4, 10.4, 20.0)

    np.testing.assert_allclose(np.array(ca.DM(result)).ravel(), expected, atol=1e-6)


def test_llh_to_flat_across_the_date_line_uses_the_short_way():
    import casadi as ca
    from more_transformations.casadi import flat_earth as flat_earth_ca

    # 0.002 deg of longitude on the equator is 0.002 * pi / 180 * A = 222.4 m east
    ned = flat_earth.llh_to_ned(0.0, -179.999, 0.0, 0.0, 179.999, 0.0)
    ned_casadi = flat_earth_ca.llh_to_ned(0.0, -179.999, 0.0, 0.0, 179.999, 0.0)

    np.testing.assert_allclose(ned[1], 0.002 * np.pi / 180 * A, rtol=1e-6)
    np.testing.assert_allclose(np.array(ca.DM(ned_casadi)).ravel(), ned, atol=1e-6)


def test_ecef_to_llh_returns_a_preimage_at_the_centre_and_on_the_axis():
    import casadi as ca
    from more_transformations.casadi import ecef as ecef_ca

    # forward residual: llh_to_ecef of the result is the input (centre: lat 0, lon 0, h = -a)
    for xyz in ((0.0, 0.0, 0.0), (0.0, 0.0, 7.0e6), (0.0, 0.0, -7.0e6), (1.0e-9, 0.0, 6.4e6)):
        lat, lon, h = ecef.ecef_to_llh(*xyz)
        np.testing.assert_allclose(ecef.llh_to_ecef(lat, lon, h), xyz, atol=1e-6)
        got = np.array(ca.DM(ecef_ca.llh_to_ecef(*[float(v) for v in ecef_ca.ecef_to_llh(*xyz)])))
        np.testing.assert_allclose(got.ravel(), xyz, atol=1e-6)
    assert ecef.ecef_to_llh(0.0, 0.0, 7.0e6)[0] == 90.0


def test_ecef_to_llh_raises_value_error_for_coordinates_that_would_overflow():
    for xyz in ((1.4e154, 0.0, 0.0), (0.0, -1e200, 0.0), (1.0, 1.0, 1e150), (float("inf"), 0.0, 0.0), (float("nan"), 0.0, 0.0)):
        with pytest.raises(ValueError, match="ecef_to_llh"):
            ecef.ecef_to_llh(*xyz)
    with pytest.raises(ValueError):  # one refused element refuses the batch
        ecef.ecef_to_llh([6.4e6, 1e200], [0.0, 0.0], [0.0, 0.0])
    np.testing.assert_allclose(ecef.ecef_to_llh(1e9, 0.0, 0.0)[2], 1e9 - 6378137.0, rtol=1e-12)  # far inside the bound


def test_ecef_to_llh_rejects_a_point_outside_the_supported_height_domain():
    import casadi as ca
    from more_transformations.casadi import ecef as ecef_ca

    # h = -6.3e6 m (deep inside the Earth) and a point 1e-9 m from the centre
    for xyz in (ecef.llh_to_ecef(45.0, 17.0, -6.3e6), (1.0e-9, 0.0, 0.0)):
        try:
            ecef.ecef_to_llh(*xyz)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
    # the lower end of the domain, h = -1e5 m, is accepted by both versions
    xyz = ecef.llh_to_ecef(30.0, -40.0, -1.0e5)
    np.testing.assert_allclose(ecef.ecef_to_llh(*xyz), [30.0, -40.0, -1.0e5], atol=1e-6)
    np.testing.assert_allclose(np.array(ca.DM(ca.vertcat(*ecef_ca.ecef_to_llh(*xyz)))).ravel(), [30.0, -40.0, -1.0e5], atol=1e-6)
    # a tolerance is finite and at least 0, and the error names it
    with pytest.raises(ValueError, match="tol"):
        ecef.ned_to_llh(1.0, 2.0, 3.0, 60.0, 10.0, 0.0, tol=-1.0)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tol"):
            ecef.ecef_to_llh(*xyz, tol=bad)
        with pytest.raises(ValueError, match="tol"):
            ecef.ned_to_llh(1.0, 2.0, 3.0, 60.0, 10.0, 0.0, tol=bad)


def test_flat_earth_has_the_signatures_of_ecef_and_agrees_at_short_range():
    ref = (63.4, 10.4, 20.0)
    point = (63.401, 10.402, 22.0)

    np.testing.assert_allclose(flat_earth.llh_to_ned(*point, *ref), ecef.llh_to_ned(*point, *ref), atol=0.05)
    np.testing.assert_allclose(flat_earth.llh_to_enu(*point, *ref), ecef.llh_to_enu(*point, *ref), atol=0.05)
    np.testing.assert_allclose(flat_earth.ned_to_llh(*flat_earth.llh_to_ned(*point, *ref), *ref), point, atol=1e-9)
    np.testing.assert_allclose(ecef.ned_to_llh(*ecef.llh_to_ned(*point, *ref), *ref), point, atol=1e-9)


def test_geodetic_functions_read_and_return_radians_with_the_unit_keyword():
    lat, lon, h = np.radians(63.4), np.radians(10.4), 20.0

    np.testing.assert_allclose(ecef.llh_to_ecef(lat, lon, h, unit="rad"), ecef.llh_to_ecef(63.4, 10.4, h))
    bearing, rng = ecef.bearing_and_range(63.401, 10.402, 63.4, 10.4)
    bearing_rad, rng_rad = ecef.bearing_and_range(np.radians(63.401), np.radians(10.402), lat, lon, unit="rad")
    np.testing.assert_allclose((np.radians(bearing), rng), (bearing_rad, rng_rad), rtol=1e-12)
    R_N, R_M = ecef.radii_of_curvature(0.0)
    np.testing.assert_allclose((R_N, R_M), (A, A * (1 - 0.00669437999014)), rtol=1e-9)


def test_namespace_classes_hold_the_module_functions():
    for module, cls in ((ecef, ECEF), (flat_earth, FlatEarth)):
        for name in module.__all__:
            assert getattr(cls, name) is getattr(module, name), name
        assert {n for n in vars(cls) if not n.startswith("__")} == set(module.__all__)


def test_height_limit_is_a_constant_and_not_exported_by_ecef():
    from more_transformations import constants

    assert constants.HEIGHT_MIN == -1.0e5
    assert not hasattr(ecef, "HEIGHT_MIN") or ecef.HEIGHT_MIN is constants.HEIGHT_MIN
    assert "HEIGHT_MIN" not in ecef.__all__


def test_ecef_and_flat_earth_functions_take_a_batch_of_points():
    lat, lon, h = np.array([63.4, 63.5, 63.3]), np.array([10.4, 10.5, 10.3]), np.array([0.0, 5.0, -2.0])
    for module in (ecef, flat_earth):
        ned = module.llh_to_ned(lat, lon, h, 63.4, 10.4, 0.0)
        assert ned.shape == (3, 3) and module.llh_to_enu(lat, lon, h, 63.4, 10.4, 0.0).shape == (3, 3)
        back = module.ned_to_llh(ned[:, 0], ned[:, 1], ned[:, 2], 63.4, 10.4, 0.0)
        np.testing.assert_allclose(back, (lat, lon, h), atol=1e-9)
        for i in range(3):
            np.testing.assert_array_equal(ned[i], module.llh_to_ned(lat[i], lon[i], h[i], 63.4, 10.4, 0.0))
    xyz = ecef.llh_to_ecef(lat, lon, h)
    assert xyz.shape == (3, 3)
    np.testing.assert_allclose(ecef.ecef_to_llh(xyz[:, 0], xyz[:, 1], xyz[:, 2]), (lat, lon, h), atol=1e-9)
    assert ecef.R_ned_ecef(lat, lon).shape == (3, 3, 3) and ecef.earth_rate_ned(lat).shape == (3, 3)
    bearing, rng = ecef.bearing_and_range(lat, lon, 63.4, 10.4)
    assert bearing.shape == (3,) and rng[0] == 0.0


def test_geocentric_latitude_matches_the_ecef_point_and_the_bearing_wrap():
    from more_transformations.casadi import ecef as ecef_ca

    lat, h = np.array([-80.0, 0.0, 45.0, 63.4]), np.array([0.0, 10.0, 100.0, -5.0])
    x, y, z = ecef.llh_to_ecef(lat, 10.0, h).T

    np.testing.assert_allclose(ecef.geocentric_latitude(lat, h), np.degrees(np.arctan2(z, np.hypot(x, y))), atol=1e-12)
    assert ecef.geocentric_latitude(0.0) == 0.0 and abs(ecef.geocentric_latitude(90.0) - 90.0) < 1e-12
    assert abs(float(ecef_ca.geocentric_latitude(45.0, 100.0)) - ecef.geocentric_latitude(45.0, 100.0)) < 1e-12
    assert ecef.bearing_and_range(0.0, -0.01, 0.0, 0.0)[0] == -90.0
    assert ecef.bearing_and_range(0.0, -0.01, 0.0, 0.0, wrap="positive")[0] == 270.0
    assert float(ecef_ca.bearing_and_range(0.0, -0.01, 0.0, 0.0, wrap="positive")[0]) == 270.0
