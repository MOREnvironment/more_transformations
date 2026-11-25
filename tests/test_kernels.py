import numpy as np

from more_transformations import kernels as K
from more_transformations.constants import WGS84_OMEGA_E


def test_yaw_of_90_degrees_turns_body_x_to_east():
    np.testing.assert_allclose(
        K.Rzyx_entries(0.0, 0.0, np.pi / 2),
        [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        atol=1e-15,
    )
    np.testing.assert_allclose(
        K.body_to_ned(0.0, 0.0, np.pi / 2, 1.0, 0.0, 0.0), [0.0, 1.0, 0.0], atol=1e-15
    )
    np.testing.assert_allclose(
        K.ned_to_body(0.0, 0.0, np.pi / 2, 0.0, 1.0, 0.0), [1.0, 0.0, 0.0], atol=1e-15
    )


def test_euler_rates_equal_body_rates_when_level():
    np.testing.assert_allclose(K.euler_rates(0.0, 0.0, 0.1, 0.2, 0.3), [0.1, 0.2, 0.3])
    np.testing.assert_allclose(
        K.body_rates(0.3, -0.2, *K.euler_rates(0.3, -0.2, 0.1, 0.2, 0.3)),
        [0.1, 0.2, 0.3],
        rtol=1e-14,
    )


def test_earth_rate_points_north_at_the_equator_and_up_at_the_north_pole():
    np.testing.assert_allclose(K.earth_rate_ned(0.0), [WGS84_OMEGA_E, 0.0, 0.0])
    np.testing.assert_allclose(
        K.earth_rate_ned(np.pi / 2), [0.0, 0.0, -WGS84_OMEGA_E], atol=1e-20
    )


def test_wrap_keeps_pi_and_maps_minus_pi_to_pi():
    np.testing.assert_allclose(
        K.ssa(np.array([np.pi, -np.pi, 0.0, 3 * np.pi / 2, -3 * np.pi / 2, 7.0])),
        [np.pi, np.pi, 0.0, -np.pi / 2, np.pi / 2, 7.0 - 2 * np.pi],
        rtol=1e-15,
    )


def test_wrap_degrees_and_zero_to_period_forms():
    np.testing.assert_array_equal(K.ssa_deg(np.array([np.nextafter(180.0, 999.0), -180.0, 1e18, 1e100])), [-179.99999999999997, 180.0, -80.0, 64.0])
    assert K.wrap_0_2pi(-1e-20) == 0.0 and K.wrap_0_360(-1e-20) == 0.0 and K.wrap_0_2pi(1e-20) == 1e-20
    assert np.signbit(K.ssa(-0.0))


def test_wrap_0_2pi_and_0_360_never_return_the_upper_end():
    assert K.wrap_0_2pi(-1e-17) == 0.0 and K.wrap_0_360(-1e-15) == 0.0
    assert K.wrap_0_2pi(np.pi) == np.pi and K.wrap_0_360(359.5) == 359.5
    assert K.wrap_0_2pi(-np.pi / 2) == 1.5 * np.pi
