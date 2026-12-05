import numpy as np
import pytest

from more_transformations import angles


def test_wrap_edge_cases_in_numpy_and_casadi():
    import casadi as ca
    from more_transformations.casadi import angles as angles_ca

    x = [-4049.512930477243, 1e-17, -np.pi, -1e-16]  # off by 4.5e-13 above pi; tiny angle; -pi; tiny negative
    wrapped = angles.ssa(np.array(x))
    casadi = np.array(ca.DM(angles_ca.ssa(x))).ravel()

    assert wrapped[1] == 1e-17 and wrapped[2] == np.pi and np.all(np.abs(wrapped) <= np.pi)
    np.testing.assert_array_equal(casadi, wrapped)
    zero_2pi = angles.wrap_0_2pi(np.array([-1e-16, 7.0]))
    assert zero_2pi[0] == 0.0 and zero_2pi[1] == 7.0 - 2 * np.pi  # never 2 pi
    np.testing.assert_array_equal(np.array(ca.DM(angles_ca.wrap_0_2pi([-1e-16, 7.0]))).ravel(), zero_2pi)


def test_wrap_reduces_the_original_angle_before_the_period_correction():
    import casadi as ca
    from more_transformations.casadi import angles as angles_ca

    pi = np.pi
    big = [np.nextafter(pi, 9.0), np.nextafter(-pi, -9.0), 1e16, 1e18, 1e100]
    expected = [-3.1415926535897927, 3.1415926535897927, 2.637242432414304, -0.1695396601122212, 0.7486276534419076]  # exact modulo of the binary64 period
    np.testing.assert_array_equal(angles.ssa(np.array(big)), expected)
    np.testing.assert_array_equal(np.array(ca.DM(angles_ca.ssa(big))).ravel(), expected)


def test_casadi_floor_mod_follows_the_sign_of_the_modulus():
    from more_transformations.casadi.utils import floor_mod

    for a, m in ((1.0, 3.0), (-1.0, 3.0), (1.0, -3.0), (-1.0, -3.0), (6.0, -3.0), (-7.5, 2.0)):
        assert float(floor_mod(a, m)) == a % m


def test_course_of_inverts_course_tangent_and_wraps_to_pi():
    from more_transformations import kernels as K
    assert abs(K.course_of(*K.course_tangent(0.7)) - 0.7) < 1e-15
    assert K.course_of(-1.0, -0.0) == np.pi and K.course_of(0.0, 0.0) == 0.0
    b, r = angles.bearing_and_range([4.0, 6.0, 0.0], [1.0, 2.0, 5.0])
    assert abs(b - np.arctan2(4.0, 3.0)) < 1e-15 and abs(r - 5.0) < 1e-15
    assert angles.course_of([4.0, 3.0], frame="enu") == b


def test_circular_mean_across_the_wrap_and_zero_resultant():
    assert abs(angles.circular_mean([np.pi - 0.1, -np.pi + 0.1]) - np.pi) < 1e-15
    assert abs(angles.circular_mean([0.0, 1.0], [3.0, 1.0]) - np.arctan2(np.sin(1.0), 3.0 + np.cos(1.0))) < 1e-15
    assert angles.circular_mean([0.0, np.pi]) == 0.0


def test_course_and_range_of_signed_zero_and_extreme_offsets():
    import casadi as ca
    from more_transformations import kernels as K
    from more_transformations.casadi import angles as angles_ca

    for n, e in ((-0.0, 0.0), (-0.0, -0.0), (0.0, -0.0)):
        assert K.course_of(n, e) == 0.0 and float(angles_ca.course_of(ca.DM([n, e]))) == 0.0
    assert float(angles_ca.course_of(ca.DM([-1.0, -0.0]))) == np.pi
    for s in (1e-200, 1e200):
        assert abs(angles.bearing_and_range([3 * s, 4 * s], [0.0, 0.0])[1] / (5 * s) - 1.0) < 1e-15
        assert abs(float(angles_ca.bearing_and_range([3 * s, 4 * s], [0.0, 0.0])[1]) / (5 * s) - 1.0) < 1e-15


def test_circular_mean_is_scale_free_and_casadi_broadcasts_a_scalar_weight():
    from more_transformations.casadi import angles as angles_ca

    for values, w, mean in (([1.0, 1.0], [1e-200, 1e-200], 1.0), ([0.0, 0.5], [1e308, 1e308], 0.25),
                            ([0.0, np.pi], [1e200, 1e200], 0.0), ([0.0, 0.5], [0.0, 0.0], 0.0)):
        assert abs(angles.circular_mean(values, w) - mean) < 1e-15
        assert abs(float(angles_ca.circular_mean(values, w)) - mean) < 1e-15
    a = [0.0, np.pi - 1.5e-12]
    assert float(angles_ca.circular_mean(a, 1.0)) == angles.circular_mean(a, 1.0) == 0.0


def test_angle_functions_take_degrees_with_the_unit_keyword():
    assert angles.ssa(190.0, unit="deg") == -170.0 and angles.ssa(-180.0, unit="deg") == 180.0
    assert angles.wrap_0_2pi(-90.0, unit="deg") == 270.0
    assert angles.unwrap(-179.0, 179.0, unit="deg") == 181.0
    with pytest.raises(ValueError):
        angles.ssa(1.0, unit="gon")


def test_angle_functions_take_a_batch_with_the_components_on_the_last_axis():
    v = np.array([[1.0, 2.0, 0.5], [-1.0, 0.3, 2.0], [0.2, -2.0, 1.0]])
    p0 = np.array([0.5, 0.5, 0.0])
    bearing, rng = angles.bearing_and_range(v, p0)

    assert bearing.shape == (3,) and rng.shape == (3,)
    for i in range(3):
        assert angles.course_of(v)[i] == angles.course_of(v[i])
        assert (bearing[i], rng[i]) == angles.bearing_and_range(v[i], p0)


def test_course_of_body_velocity_and_flow_angles_round_trip_in_both_backends():
    from more_transformations import constants
    from more_transformations.casadi import angles as angles_ca

    assert constants.KNOT == 1852 / 3600
    v = np.array([[2.0, 1.0, 0.5], [-1.0, -0.5, 0.2]])
    speed, alpha, beta = angles.flow_angles(v)

    np.testing.assert_allclose(angles.from_flow_angles(speed, alpha, beta), v, atol=1e-15)
    np.testing.assert_array_equal(angles.course_of(v), np.arctan2(v[:, 1], v[:, 0]))
    assert angles.flow_angles([0.0, 0.0, 0.0]) == (0.0, 0.0, 0.0)
    s, a, b = angles_ca.flow_angles(v[0])
    assert (float(s), float(a), float(b)) == (speed[0], alpha[0], beta[0])
    assert float(angles_ca.course_of(v[1])) == angles.course_of(v[1])


def test_azimuth_elevation_round_trip_and_frames():
    from more_transformations.casadi import angles as angles_ca

    ned = np.array([[3.0, 4.0, -12.0], [-1.0, 0.5, 2.0]])
    az, el, rng = angles.azimuth_elevation(ned)

    np.testing.assert_allclose(angles.from_azimuth_elevation(az, el, rng), ned, atol=1e-14)
    assert abs(el[0] - np.arctan2(12.0, 5.0)) < 1e-15 and abs(rng[0] - 13.0) < 1e-15  # down -12 m is 12 m up
    enu = angles.from_azimuth_elevation(az, el, rng, frame="ENU")
    np.testing.assert_allclose(enu, ned[:, [1, 0, 2]] * [1.0, 1.0, -1.0], atol=1e-14)
    assert abs(angles.azimuth_elevation(enu[0], frame="enu")[0] - az[0]) < 1e-15
    np.testing.assert_allclose([float(x) for x in angles_ca.azimuth_elevation(ned[0])], [az[0], el[0], rng[0]], atol=1e-15)


def test_path_error_along_cross_vertical_and_a_zero_length_path():
    from more_transformations.casadi import angles as angles_ca

    along, cross = angles.path_error([3.0, 1.0], [1.0, 1.0], [1.0, 5.0])  # the path runs east; a point north of it is on its left
    assert (round(float(along), 12), round(float(cross), 12)) == (0.0, -2.0)
    assert angles.path_error([3.0, 0.0], [0.0, 0.0], [10.0, 0.0])[:2] == (3.0, 0.0)
    a, c, v = angles.path_error([1.0, 1.0, -1.0], [0.0, 0.0, 0.0], [10.0, 0.0, -10.0])  # climbing path
    np.testing.assert_allclose([a, c, v], [np.sqrt(2.0), 1.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(angles.path_error([[1.0, 2.0], [3.0, 4.0]], [0.0, 0.0], [0.0, 1.0], frame="NED")[1], [-1.0, -3.0])
    assert [float(x) for x in angles_ca.path_error([1.0, 1.0, -1.0], [0.0, 0.0, 0.0], [10.0, 0.0, -10.0])] == [a, c, v]
    with pytest.raises(ValueError):
        angles.path_error([1.0, 2.0], [1.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        angles_ca.path_error([1.0, 2.0], [1.0, 1.0], [1.0, 1.0])


def test_destination_inverts_bearing_and_range_and_wrap_selects_the_interval():
    from more_transformations.casadi import angles as angles_ca

    p0, p = np.array([1.0, -2.0, 7.0]), np.array([4.0, -6.0, 7.0])
    bearing, rng = angles.bearing_and_range(p, p0)

    np.testing.assert_allclose(angles.destination(p0, bearing, rng), p, atol=1e-14)
    np.testing.assert_allclose(angles.destination(p0[[1, 0, 2]], bearing, rng, frame="ENU"), p[[1, 0, 2]], atol=1e-14)
    assert bearing < 0.0 and angles.bearing_and_range(p, p0, wrap="positive")[0] == bearing + 2 * np.pi
    assert angles.course_of([0.0, -1.0], wrap="positive") == 1.5 * np.pi and angles.course_of([0.0, -1.0]) == -np.pi / 2
    assert float(angles_ca.course_of([0.0, -1.0], wrap="positive")) == 1.5 * np.pi
    assert float(angles_ca.destination(p0, bearing, rng)[1]) == angles.destination(p0, bearing, rng)[1]
    with pytest.raises(ValueError):
        angles.course_of([1.0, 0.0], wrap="both")


def test_flow_angles_of_a_zero_velocity_are_zero_for_every_signed_zero():
    import itertools

    from more_transformations.casadi import angles as angles_ca

    for components in itertools.product((0.0, -0.0), repeat=3):
        assert angles.flow_angles(list(components)) == (0.0, 0.0, 0.0)
        assert [float(x) for x in angles_ca.flow_angles(list(components))] == [0.0, 0.0, 0.0]
    speed, alpha, beta = angles.flow_angles([[-0.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    assert alpha[0] == 0.0 and beta[0] == 0.0 and speed[0] == 0.0
    assert alpha[1] == np.pi / 4


# ----------------------------------------------------------------------
# 1.1.1: unwrap_sequence
# ----------------------------------------------------------------------
def test_unwrap_sequence_equals_numpy_unwrap_to_rounding_and_exactly_without_jumps():
    rng = np.random.default_rng(3)
    for _ in range(200):
        x = angles.ssa(np.cumsum(rng.normal(0.0, 2.0, 300)))
        got = angles.unwrap_sequence(x)
        np.testing.assert_allclose(got, np.unwrap(x), rtol=0.0, atol=2e-13)
        k = np.round((got - x) / (2 * np.pi))  # every output is x[k] plus a whole number of turns
        np.testing.assert_allclose(got - x, 2 * np.pi * k, rtol=0.0, atol=2e-13)
        assert np.all(np.abs(np.diff(got)) < np.pi + 1e-12)
        assert got[0] == x[0]
    smooth = np.cumsum(rng.uniform(-0.5, 0.5, 100))  # no step reaches half a turn: nothing changes, bit for bit
    assert angles.unwrap_sequence(smooth).tobytes() == smooth.tobytes() == np.unwrap(smooth).tobytes()


def test_unwrap_sequence_is_the_repeated_unwrap_of_each_sample():
    x = angles.ssa(np.cumsum(np.random.default_rng(4).normal(0.0, 2.0, 200)))
    out = [x[0]]
    for v in x[1:]:
        out.append(float(angles.unwrap(v, out[-1])))
    np.testing.assert_allclose(angles.unwrap_sequence(x), out, rtol=0.0, atol=1e-12)


def test_unwrap_sequence_half_turn_step_is_plus_pi_in_both_directions():
    assert list(angles.unwrap_sequence([0.0, np.pi])) == [0.0, np.pi]
    got = angles.unwrap_sequence([0.0, -np.pi])  # numpy.unwrap keeps -pi; the package wrap counts it as +pi
    assert got[0] == 0.0 and abs(got[1] - np.pi) < 1e-15
    assert list(angles.unwrap_sequence([0.0, 180.0, 0.0, -180.0], unit="deg")) == [0.0, 180.0, 360.0, 540.0]


def test_unwrap_sequence_degrees_axis_and_short_inputs():
    x = np.array([[170.0, -170.0, -160.0], [10.0, 350.0, 340.0]])
    np.testing.assert_array_equal(angles.unwrap_sequence(x, unit="deg"), [[170.0, 190.0, 200.0], [10.0, -10.0, -20.0]])
    np.testing.assert_array_equal(
        angles.unwrap_sequence(x.T, axis=0, unit="deg"), np.array([[170.0, 190.0, 200.0], [10.0, -10.0, -20.0]]).T
    )
    np.testing.assert_allclose(angles.unwrap_sequence(np.radians(x), axis=-1), np.radians(angles.unwrap_sequence(x, unit="deg")))
    assert angles.unwrap_sequence([]).shape == (0,) and list(angles.unwrap_sequence([2.5])) == [2.5]
    assert angles.unwrap_sequence(np.zeros((3, 1))).shape == (3, 1)
    src = np.array([0.0, 6.0, 12.0])
    angles.unwrap_sequence(src)
    assert list(src) == [0.0, 6.0, 12.0]  # the input is not modified
    with pytest.raises(ValueError):
        angles.unwrap_sequence(1.0)
    with pytest.raises(ValueError):
        angles.unwrap_sequence([1.0, 2.0], unit="grad")
    with pytest.raises(ValueError):
        angles.unwrap_sequence([1.0, 2.0], axis=1)


def test_unwrap_sequence_casadi_twin_and_namespace():
    import casadi as ca
    from more_transformations.casadi import angles as angles_ca

    x = angles.ssa(np.cumsum(np.random.default_rng(5).normal(0.0, 2.0, 120)))
    np.testing.assert_allclose(np.array(ca.DM(angles_ca.unwrap_sequence(x))).ravel(), angles.unwrap_sequence(x), rtol=0.0, atol=1e-12)
    d = np.degrees(x)
    np.testing.assert_allclose(np.array(ca.DM(angles_ca.unwrap_sequence(d, unit="deg"))).ravel(), angles.unwrap_sequence(d, unit="deg"), rtol=0.0, atol=1e-10)
    s = ca.SX.sym("s", 6)
    f = ca.Function("f", [s], [angles_ca.unwrap_sequence(s)])
    np.testing.assert_allclose(np.array(f(x[:6])).ravel(), angles.unwrap_sequence(x[:6]), rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError):
        angles_ca.unwrap_sequence(x, axis=1)
    assert angles.Angles.unwrap_sequence is angles.unwrap_sequence
