import numpy as np
import pytest

from more_transformations import utm
from more_transformations.utm import UTM


def _clarke_1866(monkeypatch):
    """The ellipsoid of Snyder's worked example (Clarke 1866) in place of WGS-84; the UTM zone-18 projection
    parameters of the example (origin 75 W, k0 = 0.9996) are the module's own."""
    a, e2 = 6378206.4, 0.00676866
    monkeypatch.setattr(utm, "WGS84_A", a)
    monkeypatch.setattr(utm, "WGS84_E2", e2)
    monkeypatch.setattr(utm, "WGS84_EP2", e2 / (1.0 - e2))
    monkeypatch.setattr(utm, "_prime_vertical_radius", lambda lat: a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2))


def test_forward_matches_snyders_worked_example(monkeypatch):
    # Snyder (1987), Appendix A, Transverse Mercator (ellipsoid), forward equations, pp. 269-270: Clarke 1866,
    # 40 30' N, 73 30' W gives x = 127,106.5 m and y = 4,484,124.4 m (the false easting of 500,000 m is added).
    _clarke_1866(monkeypatch)
    northing, easting, zone, north = utm.from_llh(40.5, -73.5)

    assert zone == 18 and north
    np.testing.assert_allclose(easting - 500000.0, 127106.5, atol=0.06)
    np.testing.assert_allclose(northing, 4484124.4, atol=0.06)


def test_inverse_matches_snyders_worked_example(monkeypatch):
    # Snyder (1987), Appendix A, Transverse Mercator (ellipsoid), inverse equations, pp. 270-271: x = 127,106.5 m,
    # y = 4,484,124.4 m give 40 30' N and 73 30' W (printed to seven decimals as 40.5000000 and -73.5).
    _clarke_1866(monkeypatch)
    lat, lon = utm.to_llh(4484124.4, 500000.0 + 127106.5, 18, True)

    np.testing.assert_allclose((lat, lon), (40.5, -73.5), atol=1e-6)


def test_round_trips_and_the_central_meridian_easting_is_the_false_easting():
    northing, easting, zone, north = utm.from_llh(63.4, 10.4)

    assert zone == 32 and north
    np.testing.assert_allclose(utm.to_llh(northing, easting, zone, north), (63.4, 10.4), atol=1e-8)
    # Zone 32 has central meridian 9 E
    np.testing.assert_allclose(utm.from_llh(60.0, 9.0)[1], 500000.0, atol=1e-6)


def test_forced_zone_across_the_date_line_wraps_the_longitude_difference():
    # lon 179.9 is 3.1 deg west of the central meridian (-177) of zone 1, as -179.9 is 3.1 deg east of zone 60's (177)
    n1, e1, _, _ = utm.from_llh(10.0, 179.9, zone=1)
    n60, e60, _, _ = utm.from_llh(10.0, -179.9, zone=60)

    np.testing.assert_allclose(n1, n60, atol=1e-6)
    np.testing.assert_allclose(e1 - 500000.0, 500000.0 - e60, atol=1e-6)
    assert 100000.0 < e1 < 200000.0


def test_to_llh_forced_zone_across_the_date_line_returns_longitude_in_range():
    n, e, _, _ = utm.from_llh(60.0, 179.9, zone=1)

    lat, lon = utm.to_llh(n, e, 1, True)

    np.testing.assert_allclose([lat, lon], [60.0, 179.9], atol=1e-6)


def test_radians_and_degrees_agree():
    northing, easting, zone, north = utm.from_llh(np.radians(63.4), np.radians(10.4), unit="rad")

    np.testing.assert_allclose((northing, easting), utm.from_llh(63.4, 10.4)[:2], atol=1e-6)
    np.testing.assert_allclose(utm.to_llh(northing, easting, zone, north, unit="rad"), np.radians((63.4, 10.4)), atol=1e-12)


def test_namespace_class_holds_the_module_functions():
    for name in utm.__all__:
        assert getattr(UTM, name) is getattr(utm, name), name
    assert {n for n in vars(UTM) if not n.startswith("__")} == set(utm.__all__)


def test_utm_functions_take_a_batch_of_points():
    lat, lon = np.array([63.4, 59.9, 69.6]), np.array([10.4, 10.7, 18.9])
    northing, easting, zone, north = utm.from_llh(lat, lon)

    assert zone.dtype.kind == "i" and north.dtype == bool
    np.testing.assert_allclose(utm.to_llh(northing, easting, zone, north), (lat, lon), atol=1e-8)
    assert utm.distance(northing, easting, zone[0], north[0], northing[0], easting[0], zone[0], north[0])[0] == 0.0


def test_from_llh_refuses_a_non_finite_longitude_with_or_without_a_zone_and_a_non_finite_latitude():
    for bad in (float("nan"), float("inf"), -float("inf")):
        for zone in (None, 32):
            with pytest.raises(ValueError, match="lon"):
                utm.from_llh(63.4, bad, zone=zone)
        with pytest.raises(ValueError, match="lon"):
            utm.from_llh(np.radians(63.4), bad, unit="rad")
        with pytest.raises(ValueError, match="lon"):  # one refused element refuses the batch
            utm.from_llh([63.4, 63.4], [10.4, bad])
        with pytest.raises(ValueError, match="atitude"):
            utm.from_llh(bad, 10.4)
    assert utm.from_llh(63.4, 10.4, zone=32)[2] == 32
