import numpy as np

from more_transformations import ecef, geodesic
from more_transformations.geodesic import Geodesic

A, E2 = 6378137.0, 0.00669437999014  # WGS-84


def test_one_arc_minute_north_matches_the_meridional_radius_of_curvature():
    lat = 63.0
    radius = A * (1 - E2) / (1 - E2 * np.sin(np.radians(lat)) ** 2) ** 1.5

    n, e, d = ecef.llh_to_ned(lat + 1.0 / 60.0, 10.0, 0.0, lat, 10.0, 0.0)

    np.testing.assert_allclose(n, radius * np.radians(1.0 / 60.0), rtol=1e-5)
    np.testing.assert_allclose(e, 0.0, atol=1e-3)
    np.testing.assert_allclose(d, n**2 / (2 * 6.36e6), rtol=0.02)  # the surface curves away below the tangent plane


def test_dms_to_decimal_signed_zero_degrees_is_negative_in_numpy_and_casadi():
    from more_transformations.casadi.geodesic import dms_to_decimal as dms_to_decimal_casadi

    assert geodesic.dms_to_decimal(-0.0, 30, 0) == -0.5
    assert float(dms_to_decimal_casadi(-0.0, 30, 0)) == -0.5
    assert float(dms_to_decimal_casadi(0.0, 30, 0)) == 0.5


def test_llh_to_enu_is_swapped_ned_and_round_trips():
    ref = (63.43, 10.40, 5.0)
    ned = ecef.llh_to_ned(63.431, 10.402, 2.0, *ref)
    enu = ecef.llh_to_enu(63.431, 10.402, 2.0, *ref)
    np.testing.assert_array_equal(enu, [ned[1], ned[0], -ned[2]])
    np.testing.assert_allclose(ecef.enu_to_llh(*enu, *ref), (63.431, 10.402, 2.0), atol=1e-9)


def test_bearing_and_range_run_from_the_reference_to_the_point_in_degrees_or_radians():
    bearing, distance = geodesic.bearing_and_range(63.0, 11.0, 63.0, 10.0)
    bearing_rad, distance_rad = geodesic.bearing_and_range(np.radians(63.0), np.radians(11.0), np.radians(63.0), np.radians(10.0), unit="rad")

    assert 50e3 < distance < 51e3 and abs(bearing - 90.0) < 0.5  # nearly east: a great circle bends toward the pole
    np.testing.assert_allclose((distance_rad, bearing_rad), (distance, np.radians(bearing)), rtol=1e-12)
    lat, lon = geodesic.destination(63.0, 10.0, bearing, distance)
    np.testing.assert_allclose((lat, lon), (63.0, 11.0), atol=1e-9)
    degrees, minutes, seconds = geodesic.decimal_to_dms(geodesic.dms_to_decimal(63, 25, 48))
    assert (degrees, minutes) == (63.0, 25) and abs(seconds - 48.0) < 1e-9


def test_namespace_class_holds_the_module_functions():
    for name in geodesic.__all__:
        assert getattr(Geodesic, name) is getattr(geodesic, name), name
    assert {n for n in vars(Geodesic) if not n.startswith("__")} == set(geodesic.__all__)


def test_bearing_and_range_of_coincident_points_are_zero_in_both_models_and_backends():
    import casadi as ca

    from more_transformations.casadi import geodesic as geodesic_ca

    cases = (
        (10.0, 20.0, 10.0, 20.0), (-10.0, 20.0, -10.0, 20.0), (90.0, 5.0, 90.0, -70.0), (-90.0, 0.0, -90.0, 45.0),
        (10.0, 180.0, 10.0, -180.0), (10.0, 0.0, 10.0, 360.0), (0.0, 179.5, 0.0, -180.5),
    )
    for lat, lon, lat0, lon0 in cases:
        for model in ("sphere", "wgs84"):
            assert geodesic.bearing_and_range(lat, lon, lat0, lon0, model=model) == (0.0, 0.0), (model, lat, lon, lat0, lon0)
        assert [float(v) for v in geodesic_ca.bearing_and_range(lat, lon, lat0, lon0)] == [0.0, 0.0]
    # radians, and symbolic arguments
    assert geodesic.bearing_and_range(0.2, 2 * np.pi, 0.2, 0.0, unit="rad") == (0.0, 0.0)
    x = ca.SX.sym("x", 4)
    f = ca.Function("f", [x], list(geodesic_ca.bearing_and_range(x[0], x[1], x[2], x[3])))
    assert [float(v) for v in f([10.0, 20.0, 10.0, 20.0])] == [0.0, 0.0]
    np.testing.assert_allclose([float(v) for v in f([1.0, 0.0, 0.0, 0.0])], [0.0, 111194.92664455874], rtol=1e-12)
    # distinct points keep their bearing
    assert abs(geodesic.bearing_and_range(10.0, 20.00001, 10.0, 20.0)[0] - 90.0) < 0.01


def test_sphere_radius_must_be_positive_in_both_backends():
    import pytest

    from more_transformations.casadi import geodesic as geodesic_ca

    for module in (geodesic, geodesic_ca):
        for radius in (0.0, -1.0, float("nan")):
            with pytest.raises(ValueError):
                module.destination(0.0, 0.0, 0.0, 1.0, radius=radius)
            with pytest.raises(ValueError):
                module.bearing_and_range(0.0, 0.0, 1.0, 1.0, radius=radius)
        with pytest.raises(TypeError):
            module.destination(0.0, 0.0, 0.0, 1.0, radius=object())


def test_geodesic_functions_take_a_batch_of_points():
    lat, lon = np.array([63.4, 63.5, 64.0]), np.array([10.4, 10.9, 11.0])
    for model in ("sphere", "wgs84"):
        bearing, rng = geodesic.bearing_and_range(lat, lon, 63.4, 10.4, model=model)
        lat2, lon2 = geodesic.destination(63.4, 10.4, bearing, rng, model=model)
        np.testing.assert_allclose((lat2, lon2), (lat, lon), atol=1e-7)
        for i in range(3):
            assert (bearing[i], rng[i]) == geodesic.bearing_and_range(lat[i], lon[i], 63.4, 10.4, model=model)
    deg, minutes, seconds = geodesic.decimal_to_dms(np.array([-12.5125, 3.0]))
    np.testing.assert_allclose(geodesic.dms_to_decimal(deg, minutes, seconds), [-12.5125, 3.0], atol=1e-12)
    assert minutes.dtype.kind == "i"


def test_bearing_wrap_defaults_to_the_signed_form_and_positive_gives_the_full_turn_interval():
    from more_transformations.casadi import geodesic as geodesic_ca

    assert geodesic.bearing_and_range(0.0, -1.0, 0.0, 0.0)[0] == -90.0
    assert geodesic.bearing_and_range(0.0, -1.0, 0.0, 0.0, wrap="positive")[0] == 270.0
    assert float(geodesic_ca.bearing_and_range(0.0, -1.0, 0.0, 0.0)[0]) == -90.0
    assert float(geodesic_ca.bearing_and_range(0.0, -1.0, 0.0, 0.0, wrap="positive")[0]) == 270.0
    assert abs(geodesic.bearing_and_range(0.0, -1.0, 0.0, 0.0, wrap="signed", unit="rad")[0] + np.pi / 2) < 1e-15
    assert float(geodesic_ca.bearing_and_range(0.0, -1.0, 0.0, 0.0, wrap="signed")[0]) == -90.0
    assert geodesic.bearing_and_range(0.0, 1.0, 0.0, 0.0, model="wgs84", wrap="signed")[0] == 90.0
