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
    # 7 - 2 pi to the nearest binary64 (200-bit value); 7.0 - fl(2 pi) = 0.7168146928204138 is
    # 1.1.1's, 2.2 ulp off
    assert zero_2pi[0] == 0.0 and zero_2pi[1] == 0.7168146928204135
    np.testing.assert_array_equal(np.array(ca.DM(angles_ca.wrap_0_2pi([-1e-16, 7.0]))).ravel(), zero_2pi)


def test_wrap_reduces_the_original_angle_before_the_period_correction():
    import casadi as ca

    from more_transformations.casadi import angles as angles_ca

    pi = np.pi
    big = [np.nextafter(pi, 9.0), np.nextafter(-pi, -9.0), 1e16, 1e18, 1e100]
    # the first two: the nearest binary64 in the range to the exact reduction by the true 2 pi
    # (200-bit values; the second, x + 2 pi = 3.14159265358979291..., is nearer fl(pi) than
    # 3.1415926535897927, which 1.1.1 gave); the rest, beyond 2^27 periods, the exact modulo of the
    # binary64 period (as in 1.1.1)
    expected = [-3.1415926535897927, 3.141592653589793, 2.637242432414304, -0.1695396601122212,
    0.7486276534419076]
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


# 1.1.2: the reduction by the true 2 pi. Each value is the exact x - 2 pi k rounded to the nearest
# binary64, computed with 200-bit arithmetic (mpmath); 1.1.1 reduced by fl(2 pi) alone (2.449e-16
# short of 2 pi) and differs at every row.
_SSA_EXACT = [
    # 1.1.1: -2.7532739354173272, 0.55 ulp off (a simulator survey case)
    (3.529911371762259, -2.7532739354173277),
    (7.0, 0.7168146928204135),
    (-7.0, -0.7168146928204135),
    (6.283185307179586, -2.4492935982947064e-16),  # fl(2 pi) is below 2 pi: 1.1.1 gave 0
    (-6.283185307179586, 2.4492935982947064e-16),
    (6.283185307179587, 6.432490598706546e-16),
    (-6.283185307179587, -6.432490598706546e-16),
    (12.566370614459172, 9.999951841531744e-11),
    (-9.42477796076938, -3.1415926535897927),
    (9.42477796076938, 3.1415926535897927),
    (4.71238898038469, -1.5707963267948968),
    (3.1415926535898, -3.1415926535897865),
    (1000.0, 0.9735361584457501),
    (-123456.789, 1.5191007716903777),
    (500000000.0, -2.8528949418391005),
    # near k 2 pi with k above 3e7: the second part of the low period needs its own two-sum
    (660701904.4283442, -1.1407718289762035e-14),
    (-472500618.1968184, -8.84673839361998e-15),
    (200617928.54001492, 8.356487156563457e-10),
    (330350952.2141721, -5.7038591448810174e-15),
    (-802471714.1600597, -3.3425948626253826e-09),
]
_WRAP_EXACT = [
    (3.529911371762259, 3.529911371762259),
    (7.0, 0.7168146928204135),
    (-7.0, 5.566370614359173),
    (6.283185307179586, 6.283185307179586),  # fl(2 pi) < 2 pi is in [0, 2 pi)
    (-6.283185307179586, 2.4492935982947064e-16),
    (6.283185307179587, 6.432490598706546e-16),
    (-6.283185307179587, 6.283185307179586),
    (12.566370614459172, 9.999951841531744e-11),
    (-9.42477796076938, 3.1415926535897936),
    (9.42477796076938, 3.1415926535897927),
    (1000.0, 0.9735361584457501),
    (-123456.789, 1.5191007716903777),
    (500000000.0, 3.4302903653404857),
    (-3.141592653589793, 3.1415926535897936),
    (-1e-20, 0.0),  # nearer 2 pi (= 0) than fl(2 pi)
]


@pytest.mark.parametrize("x, want", _SSA_EXACT)
def test_ssa_is_the_nearest_binary64_of_the_reduction_by_the_true_two_pi(x, want):
    from more_transformations import kernels as K

    assert angles.ssa(x) == want and K.ssa(x) == want


@pytest.mark.parametrize("x, want", _WRAP_EXACT)
def test_wrap_0_2pi_is_the_nearest_binary64_of_the_reduction_by_the_true_two_pi(x, want):
    from more_transformations import kernels as K

    assert angles.wrap_0_2pi(x) == want and K.wrap_0_2pi(x) == want


def test_the_true_period_reduction_keeps_an_angle_in_range_and_the_large_angle_form():
    rng = np.random.default_rng(21)
    x = rng.uniform(-np.pi, np.pi, 2000)
    assert np.array_equal(angles.ssa(x), x) and np.signbit(angles.ssa(-0.0))  # unchanged, -0.0 kept
    y = rng.uniform(0.0, 2.0 * np.pi, 2000)
    assert np.array_equal(angles.wrap_0_2pi(y), y)
    # beyond 2^27 periods (8.4e8 rad) the reduction is by the binary64 period alone, as in 1.1.1
    big = np.array([1e9, -1e9, 1e16, 1e18, 1e100])
    r = np.fmod(big, 2.0 * np.pi)
    r = r - (0.0 - (r <= -np.pi) * (2.0 * np.pi))
    assert np.array_equal(angles.ssa(big), r - (r > np.pi) * (2.0 * np.pi))
    assert np.signbit(angles.ssa(-(2.0**27) * (2.0 * np.pi)))  # an exact multiple: -0.0, as in 1.1.1
    with np.errstate(invalid="ignore"):  # fmod of inf
        assert np.all(np.isnan(angles.ssa(np.array([np.nan, np.inf, -np.inf]))))


def test_the_casadi_twins_keep_the_low_part_in_symbolic_expressions():
    """The error-free two-sums are algebraically zero; CasADi folded them to 0 in SX and MX
    expressions until they were held (casadi.utils._held). The symbolic twins equal the kernels
    bit for bit, up to the sign of a zero result (CasADi drops + 0.0)."""
    import casadi as ca

    from more_transformations.casadi import angles as angles_ca

    x = np.array([a for a, _ in _SSA_EXACT] + [-0.884615002891207, -1.481881241351109, 1e-20,
    -1e-20, np.pi, -np.pi])
    for kind in (ca.SX, ca.MX):
        s = kind.sym("x", x.size)
        out = ca.Function("f", [s], [angles_ca.ssa(s), angles_ca.wrap_0_2pi(s)])(x)
        assert np.array_equal(np.array(out[0]).ravel(), angles.ssa(x))
        assert np.array_equal(np.array(out[1]).ravel(), angles.wrap_0_2pi(x))


def test_circular_mean_with_signed_weights_is_the_direction_of_the_signed_weighted_resultant():
    """Unscented-transform weights may be negative (Julier and Uhlmann 2004, eq. 8): with ``signed_weights`` the mean
    is ``atan2(sum w sin a, sum w cos a)`` for any signs; non-negative weights give the same bits either way."""
    from more_transformations.casadi import angles as angles_ca

    rng = np.random.default_rng(31)
    n, alpha, kappa = 3, 0.5, 0.0
    lam = alpha**2 * (n + kappa) - n
    w = np.r_[lam / (n + lam), np.full(2 * n, 0.5 / (n + lam))]  # the scaled-UT mean weights: w[0] < 0, sum 1
    assert w[0] < 0.0 and abs(w.sum() - 1.0) < 1e-12
    for _ in range(50):
        a = rng.uniform(-np.pi, np.pi) + rng.normal(0.0, 0.4, w.size)
        m = angles.circular_mean(a, w, signed_weights=True)
        assert abs(angles.ssa(m - np.arctan2(w @ np.sin(a), w @ np.cos(a)))) < 1e-14
        d = rng.uniform(-np.pi, np.pi)  # a rotation of every angle rotates the mean
        assert abs(angles.ssa(angles.circular_mean(a + d, w, signed_weights=True) - (m + d))) < 1e-13
        assert abs(float(angles_ca.circular_mean(a, w, signed_weights=True)) - m) < 1e-14
    with pytest.raises(ValueError, match="signed_weights"):
        angles.circular_mean([0.1, 0.2], [-1.0, 2.0])
    with pytest.raises(ValueError, match="signed_weights"):
        angles_ca.circular_mean([0.1, 0.2], [-1.0, 2.0])
    with pytest.raises(TypeError):
        angles.circular_mean([0.1, 0.2], signed_weights=1)
    a, p = rng.uniform(-np.pi, np.pi, (40, 5)), rng.uniform(0.0, 2.0, (40, 5))
    assert np.array_equal(angles.circular_mean(a, p, axis=-1), angles.circular_mean(a, p, axis=-1, signed_weights=True))
    # all weights negative: the signed resultant points the other way (the CasADi twin divided by max(w) < 0 and
    # lost that sign before 1.1.3)
    assert abs(angles.ssa(angles.circular_mean([0.3], [-1.0], signed_weights=True) - (0.3 + np.pi))) < 1e-15
    assert abs(angles.ssa(float(angles_ca.circular_mean([0.3], [-1.0], signed_weights=True)) - (0.3 + np.pi))) < 1e-15
