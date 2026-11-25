import numpy as np
import pytest

from more_transformations import euler, quaternion
from more_transformations.quaternion import Quaternion


def test_ninety_degree_yaw_quaternion_gives_the_yaw_rotation_matrix():
    q = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])

    R = quaternion.R_bn(q)

    np.testing.assert_allclose(R @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(R @ [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], atol=1e-12)


def test_rotation_vector_and_matrix_round_trips():
    q = quaternion.from_rotation_vector([0.0, 0.0, np.pi / 3])

    np.testing.assert_allclose(q, [np.cos(np.pi / 6), 0.0, 0.0, np.sin(np.pi / 6)])
    np.testing.assert_allclose(quaternion.to_rotation_vector(q), [0.0, 0.0, np.pi / 3], atol=1e-12)
    np.testing.assert_allclose(quaternion.from_R_bn(quaternion.R_bn(q)), q, atol=1e-12)


def test_casadi_product_with_conjugate_is_identity():
    import casadi as ca
    from more_transformations.casadi import quaternion as quaternion_ca

    q = ca.DM(quaternion.normalize([0.9, 0.1, -0.3, 0.2]))

    product = quaternion_ca.multiply(q, quaternion_ca.conjugate(q))

    np.testing.assert_allclose(np.array(ca.DM(product)).ravel(), [1.0, 0, 0, 0], atol=1e-12)


def test_body_to_ned_and_ned_to_body_rotate_a_vector_and_agree_with_casadi():
    from more_transformations.casadi import quaternion as quaternion_ca

    q = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])  # yaw 90 deg
    v = np.array([1.0, 0.0, 0.0])

    np.testing.assert_allclose(quaternion.body_to_ned(v, q), [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(quaternion.ned_to_body(v, q), [0.0, -1.0, 0.0], atol=1e-12)
    casadi = np.array(quaternion_ca.body_to_ned(v, q)).ravel()
    np.testing.assert_allclose(casadi, [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(np.array(quaternion_ca.ned_to_body(v, q)).ravel(), [0.0, -1.0, 0.0], atol=1e-12)


def test_ros_order_round_trips_and_the_kinematic_pair_is_a_pseudo_inverse():
    q = quaternion.normalize([0.9, 0.1, -0.3, 0.2])
    nu = np.array([1.0, -0.5, 0.2, 0.1, 0.2, -0.3])
    eta = np.concatenate([[1.0, 2.0, 3.0], q])

    np.testing.assert_array_equal(quaternion.from_xyzw(quaternion.to_xyzw(q)), q)
    np.testing.assert_allclose(quaternion.nu_from_eta_dot(eta, quaternion.eta_dot(eta, nu)), nu, atol=1e-12)
    np.testing.assert_array_equal(quaternion.eta_dot(q, nu), quaternion.eta_dot(eta, nu))


def test_namespace_class_holds_the_module_functions():
    for name in quaternion.__all__:
        assert getattr(Quaternion, name) is getattr(quaternion, name), name
    assert {n for n in vars(Quaternion) if not n.startswith("__")} == set(quaternion.__all__)


def test_pure_yaw_is_a_half_angle_quaternion():
    q = quaternion.from_euler(0.0, 0.0, np.pi / 2)

    np.testing.assert_allclose(q, [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], atol=1e-12)


def test_euler_quaternion_round_trip_and_casadi_agreement():
    import casadi as ca
    from more_transformations.casadi import quaternion as quaternion_ca

    angles = (0.3, -0.2, 2.5)

    q = quaternion.from_euler(*angles)
    q_casadi = quaternion_ca.from_euler(*angles)

    np.testing.assert_allclose(quaternion.to_euler(q), angles)
    np.testing.assert_allclose(np.array(ca.DM(q_casadi)).ravel(), q, atol=1e-12)


def test_quaternion_to_euler_at_pitch_90_is_finite_in_numpy_and_casadi():
    from more_transformations.casadi import quaternion as quaternion_ca

    # round-off pushes the asin argument past 1 here, and the extraction clips it
    q = quaternion.from_euler(0.1, np.pi / 2, 0.2)

    theta = quaternion.to_euler(q)[1]
    theta_casadi = float(quaternion_ca.to_euler(q)[1])

    assert abs(theta - np.pi / 2) < 1e-6 and abs(theta_casadi - np.pi / 2) < 1e-6


def test_recovered_rotation_matches_the_original_rotation_of_the_quaternion_near_pitch_90():
    # both pitch signs; exact gimbal, below the switch c = sqrt(eps) = 1.5e-8 (c = 1e-8) and above it (c = 1e-6)
    for sign in (1.0, -1.0):
        for delta, limit in ((0.0, 1e-14), (1e-8, 3e-8), (1e-6, 1e-9)):
            q = quaternion.from_euler(0.1, sign * (np.pi / 2 - delta), 0.2)
            R = quaternion.R_bn(q)  # the original rotation, not rebuilt from extracted angles
            angles = quaternion.to_euler(q)
            assert np.abs(euler.R_bn(*angles) - R).max() < limit
            assert np.abs(euler.R_bn(*euler.from_R_bn(R)) - R).max() < limit
    assert euler.from_R_bn(euler.R_bn(0.0, 0.3, -np.pi))[2] == np.pi


def test_slerp_extrapolates_exactly_near_the_identity():
    q0 = [1.0, 0.0, 0.0, 0.0]
    q1 = quaternion.from_rotation_vector([0.0, 0.0, 1e-5])

    actual = quaternion.slerp(q0, q1, 1e5)

    np.testing.assert_allclose(actual, quaternion.from_rotation_vector([0.0, 0.0, 1.0]), atol=1e-15)
    np.testing.assert_allclose(quaternion.R_bn(actual), quaternion.R_bn(quaternion.from_rotation_vector([0.0, 0.0, 1.0])), atol=1e-15)


def test_slerp_is_the_group_power_for_every_real_t_in_numpy_and_casadi():
    from more_transformations.casadi import quaternion as quaternion_ca

    rng = np.random.default_rng(7)
    for angle in (1e-12, 1e-9, 1e-6, 1e-3, 0.2, 1.0, 3.0, np.pi):
        for t in (-10.0, -0.5, 0.0, 0.3, 1.0, 2.0, 50.0, 1e3, 1e5):
            axis = rng.normal(size=3)
            q0 = quaternion.from_rotation_vector(rng.normal(size=3))
            q1 = quaternion.multiply(q0, quaternion.from_rotation_vector(angle * axis / np.linalg.norm(axis)))
            relative = quaternion.multiply(quaternion.conjugate(q0), q1)
            expected = quaternion.multiply(q0, quaternion.from_rotation_vector(t * quaternion.to_rotation_vector(relative)))
            tol = 1e-15 * (1.0 + abs(t))  # the phase t * angle carries a relative round-off of 1e-16

            np.testing.assert_allclose(quaternion.slerp(q0, q1, t), expected, atol=tol)
            np.testing.assert_allclose(np.array(quaternion_ca.slerp(q0, q1, t)).ravel(), expected, atol=tol)
    np.testing.assert_allclose(quaternion.slerp(q0, q1, [0.0, 0.5, 1.0])[1], quaternion.slerp(q0, q1, 0.5), atol=1e-16)


def test_slerp_endpoints_are_exact_and_the_shorter_arc_is_taken():
    from more_transformations.casadi import quaternion as quaternion_ca

    q0 = quaternion.from_rotation_vector([0.3, -0.2, 0.5])
    q1 = quaternion.from_rotation_vector([-0.4, 0.1, 0.9])
    for slerp in (quaternion.slerp, lambda a, b, t: np.array(quaternion_ca.slerp(a, b, t)).ravel()):
        np.testing.assert_allclose(slerp(q0, q1, 0.0), q0, atol=1e-15)
        np.testing.assert_allclose(slerp(q0, q1, 1.0), q1, atol=1e-15)
        np.testing.assert_allclose(slerp(q0, -q1, 1.0), q1, atol=1e-15)  # q and -q are the same rotation
        np.testing.assert_allclose(slerp(q0, q0, 3.0), q0, atol=1e-15)


def test_casadi_sinc_branches_agree_at_the_switch():
    import casadi as ca

    from more_transformations.casadi import quaternion as quaternion_ca

    x = ca.SX.sym("x")
    f = ca.Function("f", [x], [quaternion_ca._sinc(x)])
    for value in (0.0, 1e-8, 0.0999999999999, 0.1, 0.1000000000001, 1.0):
        np.testing.assert_allclose(float(f(value)), np.sinc(value / np.pi), rtol=1e-15, atol=1e-16)
    series = lambda v: 1.0 - v**2 / 6.0 * (1.0 - v**2 / 20.0 * (1.0 - v**2 / 42.0 * (1.0 - v**2 / 72.0)))
    assert abs(series(0.1) - np.sin(0.1) / 0.1) < 1e-15


def test_quaternion_functions_take_a_batch_with_the_components_on_the_last_axis():
    q1 = quaternion.from_euler(np.array([0.1, -0.4, 1.0]), np.array([0.2, 0.5, -0.3]), np.array([0.3, 2.5, 0.9]))
    q2 = quaternion.from_euler(0.5, -0.1, 1.2)
    v = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.2], [0.3, 0.1, -2.0]])

    assert q1.shape == (3, 4) and quaternion.R_bn(q1).shape == (3, 3, 3)
    np.testing.assert_allclose(quaternion.from_R_bn(quaternion.R_bn(q1)), q1, atol=1e-15)
    np.testing.assert_allclose(quaternion.to_euler(q1)[2], [0.3, 2.5, 0.9], atol=1e-14)
    for i in range(3):
        np.testing.assert_array_equal(quaternion.multiply(q1, q2)[i], quaternion.multiply(q1[i], q2))
        np.testing.assert_array_equal(quaternion.body_to_ned(v, q1)[i], quaternion.body_to_ned(v[i], q1[i]))
        np.testing.assert_array_equal(quaternion.slerp(q1, q2, 0.3)[i], quaternion.slerp(q1[i], q2, 0.3))
        np.testing.assert_array_equal(quaternion.to_rotation_vector(q1)[i], quaternion.to_rotation_vector(q1[i]))
        np.testing.assert_array_equal(quaternion.J_eta_to_body(q1)[i], quaternion.J_eta_to_body(q1[i]))


def test_angle_between_error_and_gibbs_inverse():
    from more_transformations import euler, quaternion
    from more_transformations.casadi import quaternion as quaternion_ca

    q1, q2 = quaternion.from_euler(0.3, -0.2, 1.0), quaternion.from_euler(-0.4, 0.5, -2.5)
    relative = euler.R_bn(0.3, -0.2, 1.0).T @ euler.R_bn(-0.4, 0.5, -2.5)

    assert abs(quaternion.angle_between(q1, q2) - np.arccos((np.trace(relative) - 1.0) / 2.0)) < 1e-12
    assert quaternion.angle_between(q1, -q1) < 1e-15 and abs(float(quaternion_ca.angle_between(q1, q2)) - quaternion.angle_between(q1, q2)) < 1e-15
    np.testing.assert_allclose(quaternion.multiply(q1, quaternion.error(q2, q1)), q2, atol=1e-15)
    np.testing.assert_allclose(quaternion.error([q1, q2], [q2, q2])[1], [1.0, 0.0, 0.0, 0.0], atol=1e-15)
    a = [0.1, -0.2, 0.3]
    np.testing.assert_allclose(quaternion.to_double_gibbs(quaternion.from_double_gibbs(a)), a, atol=1e-15)
    np.testing.assert_allclose(np.array(quaternion_ca.to_double_gibbs(quaternion.from_double_gibbs(a))).ravel(), a, atol=1e-15)


def test_omega_matrix_reproduces_the_quaternion_derivative():
    from more_transformations import quaternion
    from more_transformations.casadi import quaternion as quaternion_ca

    q, w = quaternion.from_euler(0.3, -0.2, 1.0), np.array([0.2, -0.5, 0.9])
    omega = quaternion.omega_matrix(w)

    np.testing.assert_allclose(0.5 * omega @ q, quaternion.q_dot(q, w), atol=1e-15)
    np.testing.assert_array_equal(omega, -omega.T)
    np.testing.assert_array_equal(np.array(quaternion_ca.omega_matrix(w)), omega)
    assert quaternion.omega_matrix(np.ones((4, 3))).shape == (4, 4, 4)


def test_a_zero_quaternion_is_refused_by_every_function_that_normalises():
    for f in (quaternion.normalize, quaternion.R_bn, quaternion.R_nb, quaternion.to_euler, quaternion.to_rotation_vector):
        with pytest.raises(ValueError, match="Zero-norm quaternion"):
            f([0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Zero-norm quaternion"):
        quaternion.to_euler([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
