"""
Tests of ``more_transformations.kernels``.

Every kernel is held to the NumPy function it mirrors, over random inputs and
the edges (zero, signed zero, tiny angles on both sides of a series switch,
+-pi, pitch at and next to +-90 degrees, half turns, non-unit quaternions of
both signs): bit for bit where the NumPy function is built from the kernel,
to rounding where the NumPy function keeps its own vectorised form (the
quaternion and rotation-vector kernels). Every kernel compiles under
``numba.njit`` and gives the same bits compiled as in a plain call; the
package and the kernels work without Numba.
"""

import inspect
import math
import pathlib
import subprocess
import sys
import types

import numpy as np
import pytest

from more_transformations import angles, ecef, euler, quaternion, rotations
from more_transformations import kernels as K
from more_transformations.constants import WGS84_OMEGA_E
from more_transformations.kernels._compile_ready import marked_functions

EPS = np.finfo(float).eps
RNG = np.random.default_rng(20261203)

_EDGE_ANGLES = (0.0, -0.0, 1e-9, -1e-9, np.pi / 2, -np.pi / 2, np.nextafter(np.pi / 2, 0.0),
                np.nextafter(-np.pi / 2, 0.0), np.pi, -np.pi, 2 * np.pi, 3 * np.pi, -7.5, 1e4)
_EDGE_MAGNITUDES = (0.0, 1e-300, 1e-160, 1e-12, 1e-8, 9.99e-5, 1e-4, 1.0001e-4, 1e-3, 0.1, 1.0, 2.0, 3.0,
                    np.pi - 1e-6, np.pi - 1e-9)


# ----------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------
def attitudes(n=300):
    """(m, 3) array of (phi, theta, psi) [rad]: the edges and random ones."""
    a = RNG.uniform(-np.pi, np.pi, size=(n, 3))
    a[:, 1] = RNG.uniform(-np.pi / 2, np.pi / 2, size=n)
    edge = []
    for v in _EDGE_ANGLES:
        edge += [[v, v, v], [0.3, v, -1.2], [v, -0.4, v]]
    return np.vstack([np.array(edge), a])


def angle_list(n=300):
    """1-D array of angles [rad]: the edges of both signs and random ones in [-20, 20]."""
    return np.concatenate([np.array(_EDGE_ANGLES), -np.array(_EDGE_ANGLES), RNG.uniform(-20.0, 20.0, size=n)])


def vectors(n):
    """(n, 3) array of vectors of size up to 10."""
    return RNG.uniform(-10.0, 10.0, size=(n, 3))


def _unit(n):
    v = RNG.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def rotation_vectors(n=300):
    """(m, 3) rotation vectors [rad]: each edge magnitude on random and on the
    coordinate axes, and random ones of angle up to pi."""
    axes = np.vstack([_unit(3), np.eye(3), -np.eye(3)])
    edges = [a * s for s in _EDGE_MAGNITUDES for a in axes]
    return np.vstack([np.array(edges), _unit(n) * RNG.uniform(0.0, np.pi - 1e-9, size=(n, 1))])


def quaternions(n=300):
    """(m, 4) quaternions, scalar first: the edges (identity of both signs, half
    turns, near half turns, near identity, signed zero scalar, non-unit) and
    random ones of norm 1e-3 to 1e3 and both signs."""
    q = RNG.normal(size=(n, 4)) * RNG.choice([1e-3, 1.0, 1e3], size=(n, 1))
    edges = np.array([[1, 0, 0, 0], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1],
                      [1e-12, 0.6, 0.8, 0.0], [-1e-12, 0.6, 0.8, 0.0], [1.0, 1e-9, 0, 0], [-1.0, 1e-9, -2e-9, 0],
                      [1.0, 1e-170, 0, 0], [-0.0, 0.0, 0.0, 1.0], [2.0, 2.0, 2.0, 2.0], [-3.0, 0.1, -0.2, 0.3]],
                     dtype=float)
    return np.vstack([edges, q, -q])


def rotation_matrices(n=300):
    """(m, 3, 3) rotation matrices: of random attitudes, the identity, and half
    turns, near half turns and tiny turns about the three axes and random axes
    (every branch of Shepperd's extraction)."""
    A = attitudes(n)
    mats = [euler.R_bn(A[:, 0], A[:, 1], A[:, 2]), np.eye(3)[None]]
    for axis in np.vstack([np.eye(3), _unit(3)]):
        for ang in (np.pi, np.pi - 1e-7, 3.0, 1e-9):
            mats.append(rotations.from_rotation_vector(axis * ang)[None])
    return np.vstack(mats)


def _to_rounding(got, expected, ulps=8.0, scale=1.0):
    """``got`` equals ``expected`` to ``ulps`` units of ``scale`` (absolute)."""
    got, expected = np.asarray(got, float), np.asarray(expected, float)
    assert got.shape == expected.shape, (got.shape, expected.shape)
    err = np.max(np.abs(got - expected)) if got.size else 0.0
    assert err <= ulps * EPS * scale, (err, got, expected)


def _product_to_rounding(got, A, x, ulps=4.0):
    """``got`` equals ``A @ x`` to ``ulps`` units of the size of the sum, row by row."""
    A, x = np.asarray(A, float), np.asarray(x, float)
    tol = ulps * EPS * (np.abs(A) @ np.abs(x)) + 1e-300
    assert np.all(np.abs(np.asarray(got, float) - A @ x) <= tol), (got, A @ x)


def _same_rotation_vector(a, b, ulps=16.0):
    """Two rotation vectors equal to rounding; at a half turn ``phi`` and
    ``-phi`` are the same rotation, so either sign is accepted there."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    tol = ulps * EPS * max(1.0, float(np.linalg.norm(b)))
    if np.max(np.abs(a - b)) <= tol:
        return
    assert abs(np.linalg.norm(b) - np.pi) < 1e-6 and np.max(np.abs(a + b)) <= tol, (a, b)


# ----------------------------------------------------------------------
# Frames and signs
# ----------------------------------------------------------------------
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


def test_signs_of_pitch_roll_and_gravity_in_body():
    d30 = np.deg2rad(30.0)
    np.testing.assert_allclose(K.body_to_ned(0.0, d30, 0.0, 1.0, 0.0, 0.0), [np.cos(d30), 0.0, -0.5],
                               atol=1e-15)  # bow up: the bow axis points up, NED down < 0
    np.testing.assert_allclose(K.body_to_ned(d30, 0.0, 0.0, 0.0, 1.0, 0.0), [0.0, np.cos(d30), 0.5],
                               atol=1e-15)  # positive roll: the starboard side goes down
    np.testing.assert_allclose(K.ned_to_body(0.0, d30, 0.0, 0.0, 0.0, 9.81),
                               [-9.81 * 0.5, 0.0, 9.81 * np.cos(d30)], atol=1e-14)  # bow up: gravity aft


def test_euler_rates_equal_body_rates_when_level():
    np.testing.assert_allclose(K.euler_rates(0.0, 0.0, 0.1, 0.2, 0.3), [0.1, 0.2, 0.3])
    np.testing.assert_allclose(
        K.body_rates(0.3, -0.2, *K.euler_rates(0.3, -0.2, 0.1, 0.2, 0.3)),
        [0.1, 0.2, 0.3],
        rtol=1e-14,
    )


def test_course_is_clockwise_from_north_and_right_is_starboard():
    np.testing.assert_allclose(K.course_tangent(np.pi / 2), [0.0, 1.0], atol=1e-16)  # course 90 deg: east
    np.testing.assert_allclose(K.course_normal_right(0.0), [0.0, 1.0], atol=1e-16)  # northbound: starboard east
    np.testing.assert_allclose(K.course_normal_right(np.pi / 2), [-1.0, 0.0], atol=1e-16)  # eastbound: south
    np.testing.assert_allclose(K.course_normal_left(0.0), [0.0, -1.0], atol=1e-16)
    np.testing.assert_allclose(K.planar_rotate_T(0.0, 0.0, 5.0), [0.0, 5.0], atol=1e-15)  # cross-track to starboard
    np.testing.assert_allclose(K.planar_rotate_T(np.pi / 2, -5.0, 0.0), [0.0, 5.0], atol=1e-15)


def test_earth_rate_points_north_at_the_equator_and_up_at_the_north_pole():
    np.testing.assert_allclose(K.earth_rate_ned(0.0), [WGS84_OMEGA_E, 0.0, 0.0])
    np.testing.assert_allclose(
        K.earth_rate_ned(np.pi / 2), [0.0, 0.0, -WGS84_OMEGA_E], atol=1e-20
    )
    assert K.earth_rate_ned(np.deg2rad(-30.0))[2] > 0.0  # southern hemisphere: points down


def test_quaternion_of_a_yaw_turns_body_x_to_east_and_i_times_j_is_k():
    q = K.q_from_rotation_vector(0.0, 0.0, np.pi / 2)  # yaw 90 deg about BODY z (down)
    np.testing.assert_allclose(K.q_body_to_ned(*q, 1.0, 0.0, 0.0), [0.0, 1.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(K.q_ned_to_body(*q, 0.0, 1.0, 0.0), [1.0, 0.0, 0.0], atol=1e-15)
    i, j, k = (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)
    assert K.q_multiply(*i, *j) == k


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


# ----------------------------------------------------------------------
# Kernels the NumPy functions are built from: bit for bit
# ----------------------------------------------------------------------
def test_Rzyx_entries_and_R_bn_into_are_euler_R_bn_bit_for_bit():
    out = np.full((3, 3), np.nan)
    for phi, theta, psi in attitudes():
        R = np.array(K.Rzyx_entries(phi, theta, psi)).reshape(3, 3)
        assert np.array_equal(R, euler.R_bn(phi, theta, psi))
        assert np.array_equal(R.T, euler.R_nb(phi, theta, psi))
        assert K.R_bn_into(phi, theta, psi, out) is None
        assert np.array_equal(out, R)


def test_body_to_ned_and_back_equal_the_matrix_products_to_rounding():
    A = attitudes()
    V = vectors(A.shape[0])
    for (phi, theta, psi), v in zip(A, V):
        R = euler.R_bn(phi, theta, psi)
        _product_to_rounding(K.body_to_ned(phi, theta, psi, *v), R, v)
        _product_to_rounding(K.ned_to_body(phi, theta, psi, *v), R.T, v)
        _product_to_rounding(euler.body_to_ned(v, phi, theta, psi), R, v)
        _product_to_rounding(euler.ned_to_body(v, phi, theta, psi), R.T, v)


def test_T_euler_entries_and_inverse_are_euler_T_euler_bit_for_bit():
    out = np.full((3, 3), np.nan)
    A = attitudes()
    for phi, theta, _ in A:
        T, Ti = euler.T_euler(phi, theta), euler.T_euler_inv(phi, theta)
        assert np.array_equal(np.array(K.T_euler_entries(phi, theta)).reshape(3, 3), T)
        assert np.array_equal(np.array(K.T_euler_inv_entries(phi, theta)).reshape(3, 3), Ti)
        K.T_euler_into(phi, theta, out)
        assert np.array_equal(out, T)
        K.T_euler_inv_into(phi, theta, out)
        assert np.array_equal(out, Ti)
    # the array form (the batch of 0.4.7) equals the scalar kernel copy by copy
    T_batch, Ti_batch = euler.T_euler(A[:, 0], A[:, 1]), euler.T_euler_inv(A[:, 0], A[:, 1])
    for i, (phi, theta, _) in enumerate(A):
        assert np.array_equal(T_batch[i], np.array(K.T_euler_entries(phi, theta)).reshape(3, 3))
        assert np.array_equal(Ti_batch[i], np.array(K.T_euler_inv_entries(phi, theta)).reshape(3, 3))


@pytest.mark.parametrize("theta", [np.pi / 2, -np.pi / 2, np.nextafter(np.pi / 2, 0.0)])
def test_T_euler_at_90_deg_pitch_is_bounded_as_the_numpy_function(theta):
    T = np.array(K.T_euler_entries(0.4, theta)).reshape(3, 3)
    assert np.all(np.isfinite(T)) and abs(T[2, 2]) > 1e11
    assert np.array_equal(T, euler.T_euler(0.4, theta))
    assert np.array_equal(T, euler.T_euler(np.array([0.4]), np.array([theta]))[0])


def test_euler_rates_and_body_rates_equal_the_maps_to_rounding():
    A = attitudes()
    W = vectors(A.shape[0]) / 10.0
    for (phi, theta, _), w in zip(A, W):
        _product_to_rounding(K.euler_rates(phi, theta, *w), euler.T_euler(phi, theta), w)
        _product_to_rounding(K.body_rates(phi, theta, *w), euler.T_euler_inv(phi, theta), w)


def test_euler_from_R_entries_is_euler_from_R_bn_bit_for_bit():
    for R in rotation_matrices():
        got = K.euler_from_R_entries(R[0, 0], R[0, 1], R[1, 0], R[1, 1], R[2, 0], R[2, 1], R[2, 2])
        assert np.array_equal(np.array(got), np.array(euler.from_R_bn(R), dtype=float))


def test_angle_wraps_are_the_angles_functions_bit_for_bit():
    a = angle_list()
    deg = np.degrees(a) * 7.0
    assert np.array_equal(np.array([K.ssa(float(x)) for x in a]), angles.ssa(a))
    assert np.array_equal(K.ssa(a), angles.ssa(a))
    assert np.array_equal(np.array([K.ssa_deg(float(x)) for x in deg]), angles.ssa(deg, unit="deg"))
    assert np.array_equal(np.array([K.wrap_0_2pi(float(x)) for x in a]), angles.wrap_0_2pi(a))
    assert np.array_equal(np.array([K.wrap_0_360(float(x)) for x in deg]), angles.wrap_0_2pi(deg, unit="deg"))
    prev = a[::-1].copy()
    assert np.array_equal(prev + np.array([K.ssa(float(x)) for x in a - prev]), angles.unwrap(a, prev))


def test_course_and_bearing_are_the_angles_functions_bit_for_bit():
    P = np.vstack([vectors(200)[:, :2], [[0.0, 0.0], [-0.0, 0.0], [-1.0, -0.0], [1e-300, -1e-300]]])
    for n, e in P:
        assert K.course_of(n, e) == float(angles.course_of([n, e]))
        b, r = K.bearing_range(n, e)
        b_np, r_np = angles.bearing_and_range([n, e], [0.0, 0.0])
        assert (b, r) == (float(b_np), float(r_np))


def test_planar_entries_are_the_blocks_of_Rx_Ry_Rz_bit_for_bit():
    for a in angle_list():
        Rx, Ry, Rz = rotations.Rx(a), rotations.Ry(a), rotations.Rz(a)
        assert np.array_equal(np.array(K.Rx_planar_entries(a)).reshape(2, 2), Rx[1:, 1:])
        assert np.array_equal(np.array(K.Ry_planar_entries(a)).reshape(2, 2), Ry[[0, 2]][:, [0, 2]])
        assert np.array_equal(np.array(K.Rz_planar_entries(a)).reshape(2, 2), Rz[:2, :2])
        assert np.array_equal(np.array(K.course_tangent(a)), Rz[:2, 0])
        assert np.array_equal(np.array(K.course_normal_right(a)), Rz[:2, 1])
        assert np.array_equal(np.array(K.course_normal_left(a)), -Rz[:2, 1])


def test_planar_rotation_and_transpose_equal_Rz_to_rounding():
    chis = angle_list()
    V = vectors(chis.shape[0])[:, :2]
    for chi, v in zip(chis, V):
        Rz2 = rotations.Rz(chi)[:2, :2]
        _product_to_rounding(K.planar_rotate(chi, *v), Rz2, v)
        _product_to_rounding(K.planar_rotate_T(chi, *v), Rz2.T, v)


def test_earth_rate_and_prime_vertical_radius_are_the_ecef_functions_bit_for_bit():
    for mu in angle_list():
        assert np.array(K.earth_rate_ned(float(mu))).tobytes() == ecef.earth_rate_ned(float(mu), unit="rad").tobytes()
        assert K.prime_vertical_radius(float(mu)) == float(ecef.radii_of_curvature(float(mu), unit="rad")[0])
    for lat in np.concatenate([np.linspace(-90.0, 90.0, 181), [-0.0, 63.43, 1e-9]]):
        expected = ecef.earth_rate_ned(float(lat))
        assert np.array(K.earth_rate_ned(float(np.radians(lat)))).tobytes() == expected.tobytes()


def test_skew_is_rotations_skew_bit_for_bit_and_gives_the_cross_product():
    out = np.full((3, 3), np.nan)
    for v in np.vstack([vectors(200), [[0.0, -0.0, 1e-300], [1e300, 1.0, -2.0]]]):
        S = rotations.skew(v)
        assert np.array_equal(np.array(K.skew_entries(*v)).reshape(3, 3), S)
        K.skew_into(*v, out)
        assert np.array_equal(out, S)
    for v, w in zip(vectors(50), vectors(50)):
        _product_to_rounding(np.array(K.skew_entries(*v)).reshape(3, 3) @ w, np.eye(3), np.cross(v, w), ulps=8.0)


# ----------------------------------------------------------------------
# Kernels mirroring vectorised NumPy functions: to rounding
# ----------------------------------------------------------------------
def test_so3_exp_equals_rotations_from_rotation_vector_to_rounding():
    out = np.full((3, 3), np.nan)
    for phi in rotation_vectors():
        R = np.array(K.so3_exp_entries(*phi)).reshape(3, 3)
        _to_rounding(R, rotations.from_rotation_vector(phi), ulps=8.0)
        _to_rounding(R @ R.T, np.eye(3), ulps=8.0)
        K.so3_exp_into(*phi, out)
        assert np.array_equal(out, R)


def test_so3_log_equals_rotations_to_rotation_vector_and_inverts_the_exponential():
    for R in rotation_matrices():
        got = K.so3_log(R.ravel())
        _same_rotation_vector(got, rotations.to_rotation_vector(R))
        assert K.so3_log(tuple(R.ravel())) == got  # a tuple or an array of nine
    for phi in rotation_vectors():
        _same_rotation_vector(K.so3_log(K.so3_exp_entries(*phi)), phi, ulps=64.0)


def test_quaternion_algebra_equals_the_quaternion_functions_to_rounding():
    Q = quaternions()
    P = Q[RNG.permutation(len(Q))]
    for q, p in zip(Q, P):
        _to_rounding(K.q_normalize(*q), quaternion.normalize(q), ulps=4.0)
        assert np.array_equal(np.array(K.q_conjugate(*q)), quaternion.conjugate(q))
        scale = float(np.linalg.norm(q) * np.linalg.norm(p))
        _to_rounding(K.q_multiply(*q, *p), quaternion.multiply(q, p), ulps=8.0, scale=scale)


def test_quaternion_matrix_and_vector_rotation_equal_the_quaternion_functions_to_rounding():
    out = np.full((3, 3), np.nan)
    Q = quaternions()
    V = vectors(len(Q))
    for q, v in zip(Q, V):
        R = np.array(K.R_from_q_entries(*q)).reshape(3, 3)
        _to_rounding(R, quaternion.R_bn(q), ulps=8.0)
        K.R_from_q_into(*q, out)
        assert np.array_equal(out, R)
        _product_to_rounding(K.q_body_to_ned(*q, *v), R, v)
        _product_to_rounding(K.q_ned_to_body(*q, *v), R.T, v)
        _to_rounding(K.q_body_to_ned(*q, *v), quaternion.body_to_ned(v, q), ulps=16.0, scale=10.0)
        _to_rounding(K.q_ned_to_body(*q, *v), quaternion.ned_to_body(v, q), ulps=16.0, scale=10.0)


def test_q_from_R_equals_quaternion_from_R_bn_to_rounding_in_every_branch():
    branches = set()
    for R in rotation_matrices():
        m = R.ravel()
        tr = m[0] + m[4] + m[8]
        branches.add(4 if tr > max(m[0], m[4], m[8]) else int(np.argmax([m[0], m[4], m[8]])) + 1)
        q = K.q_from_R(m)
        assert q[0] >= 0.0
        _to_rounding(q, quaternion.from_R_bn(R), ulps=4.0)
        _to_rounding(np.array(K.R_from_q_entries(*q)).reshape(3, 3), R, ulps=8.0)
    assert branches == {1, 2, 3, 4}


def test_quaternion_exp_and_log_equal_the_quaternion_functions_to_rounding():
    for phi in rotation_vectors():
        q = K.q_from_rotation_vector(*phi)
        _to_rounding(q, quaternion.from_rotation_vector(phi), ulps=4.0)
        _same_rotation_vector(K.q_to_rotation_vector(*q), phi, ulps=64.0)
    for q in quaternions():
        _same_rotation_vector(K.q_to_rotation_vector(*q), quaternion.to_rotation_vector(q), ulps=16.0)


def test_hamilton_product_composes_like_the_matrices_and_the_error_is_on_the_right():
    """R(a x b) = R(a) R(b), and R(Exp(b)) = Exp(S(b)): q_hat x Exp(rho) is
    R_hat Exp(rho), a turn about BODY axes."""
    A = rotation_vectors(100)
    for a, b in zip(A, A[RNG.permutation(len(A))]):
        qa, qb = K.q_from_rotation_vector(*a), K.q_from_rotation_vector(*b)
        Ra = np.array(K.R_from_q_entries(*qa)).reshape(3, 3)
        Rb = np.array(K.R_from_q_entries(*qb)).reshape(3, 3)
        _to_rounding(np.array(K.R_from_q_entries(*K.q_multiply(*qa, *qb))).reshape(3, 3), Ra @ Rb, ulps=16.0)
        _to_rounding(Rb, np.array(K.so3_exp_entries(*b)).reshape(3, 3), ulps=8.0)


def test_quaternion_gives_the_zyx_euler_matrix():
    for phi, theta, psi in attitudes():
        q = quaternion.from_euler(phi, theta, psi)
        _to_rounding(np.array(K.R_from_q_entries(*q)).reshape(3, 3), euler.R_bn(phi, theta, psi), ulps=8.0)


def test_zero_quaternion_is_refused():
    for fn in (K.q_normalize, K.R_from_q_entries, K.q_to_rotation_vector):
        with pytest.raises(ValueError, match="Zero-norm"):
            fn(0.0, 0.0, 0.0, 1e-16)
    with pytest.raises(ValueError):
        quaternion.normalize([0.0, 0.0, 0.0, 1e-16])  # the same threshold as the NumPy function


# ----------------------------------------------------------------------
# Form: plain functions, positional arguments, all marked
# ----------------------------------------------------------------------
@pytest.mark.parametrize("name", K.__all__)
def test_every_kernel_is_a_plain_marked_function_of_positional_arguments(name):
    fn = getattr(K, name)
    assert type(fn) is types.FunctionType  # not wrapped, whether or not Numba is installed
    assert fn in marked_functions()
    for p in inspect.signature(fn).parameters.values():
        assert p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD and p.default is inspect.Parameter.empty


# ----------------------------------------------------------------------
# Compiled with Numba: the same bits
# ----------------------------------------------------------------------
_MATRIX_ARGUMENT = {"q_from_R", "so3_log"}
_QUATERNION_FIRST = {"q_normalize", "q_conjugate", "R_from_q_entries", "R_from_q_into", "q_body_to_ned",
                     "q_ned_to_body", "q_to_rotation_vector"}
_VECTOR_ARGUMENT = {"q_from_rotation_vector", "so3_exp_entries", "so3_exp_into", "skew_entries", "skew_into"}


def _cases(name, count=60):
    """Argument tuples of floats (a matrix as a tuple of nine) for a kernel."""
    params = [p for p in inspect.signature(getattr(K, name)).parameters if p != "out"]
    if name in _MATRIX_ARGUMENT:
        return [(tuple(float(x) for x in R.ravel()),) for R in rotation_matrices(count)]
    if name == "euler_from_R_entries":
        return [tuple(float(R[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)))
                for R in rotation_matrices(count)]
    if name == "q_multiply":
        Q = quaternions(count)
        return [tuple(float(x) for x in np.concatenate([q, p])) for q, p in zip(Q, Q[RNG.permutation(len(Q))])]
    if name in _QUATERNION_FIRST:
        Q = quaternions(count)
        extra = RNG.uniform(-10.0, 10.0, size=(len(Q), len(params) - 4))
        return [tuple(float(x) for x in np.concatenate([q, e])) for q, e in zip(Q, extra)]
    if name in _VECTOR_ARGUMENT:
        return [tuple(float(x) for x in phi) for phi in rotation_vectors(count)]
    A = attitudes(count)
    X = np.hstack([A, RNG.uniform(-10.0, 10.0, size=(A.shape[0], 6))])
    return [tuple(float(x) for x in row[: len(params)]) for row in X]


def _bits(x):
    return np.asarray(x, dtype=np.float64).tobytes()


def _libm_agrees_with_numpy():
    """A compiled call takes sin, cos and atan2 from the platform's libm; a plain
    call takes them from NumPy or ``math``. IEEE 754 does not require these
    functions to be correctly rounded, so two implementations may differ in the
    last bit. Where they agree on a sample, compiled and plain give the same bits."""
    rng = np.random.default_rng(11)
    x = rng.uniform(-10.0, 10.0, size=2000)
    return all(
        math.sin(v) == float(np.sin(v)) and math.cos(v) == float(np.cos(v)) for v in x
    ) and all(math.atan2(a, b) == float(np.arctan2(a, b)) for a, b in zip(x, x[::-1]))


_LIBM_AGREES = _libm_agrees_with_numpy()


def _assert_compiled_equals_plain(a, b, what):
    """Bit for bit where the platform's libm agrees with NumPy (see above);
    elsewhere to rounding: the same nan positions and a difference of at most
    1e-14 times the larger of 1 and the largest entry."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if _LIBM_AGREES:
        assert a.tobytes() == b.tobytes(), what
        return
    assert np.array_equal(np.isnan(a), np.isnan(b)), what
    finite = ~np.isnan(b)
    scale = max(1.0, float(np.max(np.abs(b[finite]), initial=0.0)))
    assert np.all(np.abs(a[finite] - b[finite]) <= 1e-14 * scale), what


@pytest.mark.parametrize("name", K.__all__)
def test_every_kernel_compiles_and_gives_the_same_bits(name):
    numba = pytest.importorskip("numba")
    fn = getattr(K, name)
    compiled = numba.njit(fn)
    into = "out" in inspect.signature(fn).parameters
    for args in _cases(name):
        if into:
            a, b = np.full((3, 3), np.nan), np.full((3, 3), np.nan)
            compiled(*args, a)
            fn(*args, b)
            _assert_compiled_equals_plain(a, b, (name, args))
        else:
            _assert_compiled_equals_plain(compiled(*args), fn(*args), (name, args))


def test_one_compiled_step_calls_several_kernels():
    numba = pytest.importorskip("numba")

    def step(q0, q1, q2, q3, p, q, r, h, u):
        dq = K.q_from_rotation_vector(p * h, q * h, r * h)
        w0, w1, w2, w3 = K.q_normalize(*K.q_multiply(q0, q1, q2, q3, dq[0], dq[1], dq[2], dq[3]))
        n, e, d = K.q_body_to_ned(w0, w1, w2, w3, u, 0.0, 0.0)
        m = K.R_from_q_entries(w0, w1, w2, w3)
        phi, theta, psi = K.euler_from_R_entries(m[0], m[1], m[3], m[4], m[6], m[7], m[8])
        return n * h, e * h, d * h, K.ssa(psi + 0.1), K.so3_log(K.so3_exp_entries(p, q, r))[2]

    args = (0.9, 0.1, -0.2, 0.3, 0.01, -0.02, 0.3, 0.5, 1.5)
    assert _bits(numba.njit(step)(*args)) == _bits(step(*args))


def test_zero_quaternion_is_refused_compiled_too():
    numba = pytest.importorskip("numba")
    with pytest.raises(ValueError):
        numba.njit(K.q_normalize)(0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "name, args, numpy_form",
    [
        ("so3_exp_entries", (math.inf, 0.0, 0.0), rotations.from_rotation_vector),
        ("so3_exp_entries", (1e155, 0.0, 0.0), rotations.from_rotation_vector),
        ("q_from_rotation_vector", (math.inf, 0.0, 0.0), quaternion.from_rotation_vector),
        ("q_from_rotation_vector", (0.0, -1e155, 0.0), quaternion.from_rotation_vector),
        ("q_to_rotation_vector", (0.0, 1e155, 0.0, 0.0), quaternion.to_rotation_vector),
        ("q_to_rotation_vector", (1.0, 0.0, 0.0, math.inf), quaternion.to_rotation_vector),
    ],
)
def test_overflowing_input_gives_nan_plain_compiled_and_numpy(name, args, numpy_form):
    """Where the squared norm overflows, the kernel neither raises nor returns a wrong
    finite value: every entry is nan, plain and compiled, as in the NumPy function."""
    plain = np.asarray(getattr(K, name)(*args), dtype=float)
    assert np.isnan(plain).all()
    with np.errstate(all="ignore"):
        assert np.isnan(np.asarray(numpy_form(np.array(args)), dtype=float)).all()
    numba = pytest.importorskip("numba")
    compiled = np.asarray(numba.njit(getattr(K, name))(*args), dtype=float)
    assert np.isnan(compiled).all()


# ----------------------------------------------------------------------
# Without Numba
# ----------------------------------------------------------------------
_CHILD = r"""
import importlib.abc, sys
class _NoNumba(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "numba" or name.startswith("numba."):
            raise ImportError("numba blocked for this test")
        return None
sys.meta_path.insert(0, _NoNumba())
import numpy as np
import more_transformations
from more_transformations import euler, quaternion
from more_transformations import kernels as K
assert 'numba' not in sys.modules, 'numba was imported'
R = np.array(K.Rzyx_entries(0.1, -0.4, 2.0)).reshape(3, 3)
assert np.array_equal(R, euler.R_bn(0.1, -0.4, 2.0))
q = K.q_from_R(R.ravel())
assert np.allclose(q, quaternion.from_R_bn(R), rtol=0.0, atol=1e-15)
assert np.allclose(K.so3_log(K.so3_exp_entries(0.1, 0.2, -0.3)), [0.1, 0.2, -0.3], rtol=0.0, atol=1e-15)
print('ok without numba')
"""


def test_package_and_kernels_work_without_numba():
    root = pathlib.Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-c", _CHILD], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "ok without numba" in r.stdout




# ----------------------------------------------------------------------
# 1.1.1: roll_pitch_from_acc, roll_of, meridian_radius, transport_rate_ned
# ----------------------------------------------------------------------
def test_roll_pitch_from_acc_inverts_the_forward_model_f_equals_Rbn_transpose_times_minus_g():
    rng = np.random.default_rng(7)
    phi = rng.uniform(-np.pi, np.pi, 500)
    theta = rng.uniform(-np.pi / 2 + 1e-3, np.pi / 2 - 1e-3, 500)
    g = rng.uniform(0.5, 12.0, 500)
    for p, t, gg in zip(phi, theta, g):
        f = np.array(K.ned_to_body(p, t, 0.7, 0.0, 0.0, -gg))  # R_bn^T (0, 0, -g), any yaw
        assert np.allclose(f, [gg * np.sin(t), -gg * np.cos(t) * np.sin(p), -gg * np.cos(t) * np.cos(p)], atol=1e-12)
        p2, t2 = K.roll_pitch_from_acc(*f)
        assert abs(K.ssa(p2 - p)) < 1e-9 and abs(t2 - t) < 1e-9
        assert -np.pi < p2 <= np.pi


def test_roll_pitch_from_acc_edges_and_the_public_function():
    from more_transformations import attitude_determination as ad

    assert K.roll_pitch_from_acc(0.0, 0.0, -9.81) == (0.0, 0.0)  # level
    assert K.roll_pitch_from_acc(0.0, 0.0, 9.81)[0] == np.pi  # upside down, fy = +0.0: pi, not -pi
    assert K.roll_pitch_from_acc(0.0, -0.0, 9.81)[0] == np.pi
    assert ad.roll_pitch_from_acc([0.0, 0.0, 9.81])[0] == np.pi  # the public function too, from 1.1.1 on
    assert K.roll_pitch_from_acc(9.81, 0.0, 0.0)[1] == np.pi / 2  # nose up
    F = vectors(300)
    for f in F:
        phi, theta = ad.roll_pitch_from_acc(f)
        assert K.roll_pitch_from_acc(*f) == (phi, theta)


def test_roll_pitch_from_acc_compiled_equals_plain_and_takes_arrays():
    numba = pytest.importorskip("numba")
    compiled = numba.njit(K.roll_pitch_from_acc)
    for f in vectors(200):
        _assert_compiled_equals_plain(compiled(*f), K.roll_pitch_from_acc(*f), tuple(f))
    F = vectors(50)
    phi, theta = K.roll_pitch_from_acc(F[:, 0], F[:, 1], F[:, 2])
    assert np.array_equal(phi, [K.roll_pitch_from_acc(*f)[0] for f in F])


def test_roll_of_is_the_inverse_of_the_planar_rotation_about_x():
    rng = np.random.default_rng(8)
    for gamma in np.concatenate([rng.uniform(-np.pi, np.pi, 500), [0.0, np.pi, np.pi / 2, -np.pi / 2, 1e-12]]):
        c, _, s, _ = K.Rx_planar_entries(gamma)  # first column: the image of the y axis
        r = rng.uniform(0.1, 50.0)
        assert abs(K.ssa(K.roll_of(r * c, r * s) - gamma)) < 1e-12
        assert -np.pi < K.roll_of(r * c, r * s) <= np.pi
        y, z = rng.normal(size=2)
        a, b = K.Rx_planar_entries(K.roll_of(y, z))[::2]
        assert np.allclose([a, b], np.array([y, z]) / np.hypot(y, z), atol=1e-15)


def test_roll_of_edges_and_the_course_convention():
    assert K.roll_of(1.0, 0.0) == 0.0 and K.roll_of(0.0, 1.0) == np.pi / 2 and K.roll_of(0.0, -1.0) == -np.pi / 2
    assert K.roll_of(-1.0, 0.0) == np.pi and K.roll_of(-1.0, -0.0) == np.pi  # pi included, -pi not
    assert K.roll_of(0.0, 0.0) == 0.0 and K.roll_of(-0.0, -0.0) == 0.0 and K.roll_of(-0.0, 0.0) == 0.0
    for a, b in vectors(100)[:, :2]:
        assert K.roll_of(a, b) == K.course_of(a, b)  # atan2(second, first) of the plane, the same map


def test_meridian_radius_is_the_second_result_of_radii_of_curvature_bit_for_bit():
    mu = np.concatenate([np.linspace(-np.pi / 2, np.pi / 2, 721), RNG.uniform(-np.pi / 2, np.pi / 2, 300)])
    assert np.array_equal(K.meridian_radius(mu), ecef.radii_of_curvature(mu, unit="rad")[1])
    assert all(K.meridian_radius(float(m)) == float(ecef.radii_of_curvature(float(m), unit="rad")[1]) for m in mu)
    assert round(K.meridian_radius(0.0), 1) == 6335439.3


def test_transport_rate_ned_equals_the_rate_of_change_of_latitude_and_longitude():
    rng = np.random.default_rng(9)
    for _ in range(500):
        mu = rng.uniform(-1.5, 1.5)
        h = rng.uniform(-50.0, 5000.0)
        v_n, v_e = rng.uniform(-30.0, 30.0, 2)
        R_N, R_M = ecef.radii_of_curvature(mu, unit="rad")
        mu_dot = v_n / (R_M + h)
        lam_dot = v_e / ((R_N + h) * np.cos(mu))
        expected = [lam_dot * np.cos(mu), -mu_dot, -lam_dot * np.sin(mu)]
        np.testing.assert_allclose(K.transport_rate_ned(mu, h, v_n, v_e), expected, rtol=1e-13, atol=1e-18)


def test_transport_rate_ned_signs_and_zero_velocity():
    assert all(x == 0.0 for x in K.transport_rate_ned(0.3, 10.0, 0.0, 0.0))
    north = K.transport_rate_ned(0.0, 0.0, 10.0, 0.0)  # at the equator, moving north: turn about -east
    assert north[0] == 0.0 and north[1] < 0.0 and north[2] == 0.0
    east = K.transport_rate_ned(0.0, 0.0, 0.0, 10.0)  # at the equator, moving east: turn about +north
    assert east[0] > 0.0 and east[1] == 0.0 and east[2] == 0.0
    # eastward at the north pole side: down component negative at positive latitude
    assert K.transport_rate_ned(1.0, 0.0, 0.0, 10.0)[2] < 0.0
    # the height enters through N + h and R_M + h
    assert K.transport_rate_ned(0.4, 1000.0, 5.0, 5.0)[0] < K.transport_rate_ned(0.4, 0.0, 5.0, 5.0)[0]


def test_new_kernels_compile_and_equal_plain():
    numba = pytest.importorskip("numba")
    rng = np.random.default_rng(10)
    cases = [(rng.uniform(-1.5, 1.5), rng.uniform(-50.0, 5000.0), *rng.uniform(-30.0, 30.0, 2)) for _ in range(100)]
    compiled = numba.njit(K.transport_rate_ned)
    compiled_m = numba.njit(K.meridian_radius)
    compiled_r = numba.njit(K.roll_of)
    for c in cases:
        _assert_compiled_equals_plain(compiled(*c), K.transport_rate_ned(*c), c)
        _assert_compiled_equals_plain(compiled_m(c[0]), K.meridian_radius(c[0]), c)
        _assert_compiled_equals_plain(compiled_r(c[2], c[3]), K.roll_of(c[2], c[3]), c)

    @numba.njit
    def step(mu, h, v_n, v_e, fx, fy, fz):
        w = K.transport_rate_ned(mu, h, v_n, v_e)
        e = K.earth_rate_ned(mu)
        phi, theta = K.roll_pitch_from_acc(fx, fy, fz)
        return w[0] + e[0], K.roll_of(fy, fz), phi, theta

    out = step(0.5, 10.0, 3.0, 4.0, 1.0, 2.0, -9.0)
    assert len(out) == 4 and np.all(np.isfinite(out))
