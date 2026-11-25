import numpy as np
import pytest

from more_transformations import euler
from more_transformations.euler import Euler


def test_yaw_ninety_degrees_turns_north_into_body_minus_y():
    # Body x pointing east: a northward unit vector is seen along body -y.
    R_bn = euler.R_bn(0.0, 0.0, np.pi / 2)

    np.testing.assert_allclose(R_bn @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(R_bn.T @ [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(R_bn @ R_bn.T, np.eye(3), atol=1e-12)
    np.testing.assert_array_equal(euler.R_nb(0.0, 0.0, np.pi / 2), R_bn.T)


def test_euler_angles_round_trip_through_rotation_matrix():
    angles = (0.3, -0.2, 2.5)

    R_bn = euler.R_bn(*angles)

    np.testing.assert_allclose(euler.from_R_bn(R_bn), angles)


def test_casadi_rotation_matrix_matches_numpy():
    import casadi as ca
    from more_transformations.casadi import euler as euler_ca

    expected = euler.R_bn(0.3, -0.2, 2.5)

    result = euler_ca.R_bn(0.3, -0.2, 2.5)

    np.testing.assert_allclose(np.array(ca.DM(result)), expected, atol=1e-12)


def test_arrays_of_angles_give_one_matrix_per_attitude_and_scalars_one_matrix():
    phi, theta, psi = np.array([0.1, -0.4, 0.0]), np.array([0.2, 1.5707963267948966, -0.3]), np.array([1.0, 2.0, -3.0])

    assert euler.R_bn(0.1, 0.2, 0.3).shape == (3, 3)
    for function in (euler.R_bn, euler.R_nb):
        batch = function(phi, theta, psi)
        assert batch.shape == (3, 3, 3)
        for i in range(3):
            np.testing.assert_allclose(batch[i], function(phi[i], theta[i], psi[i]), atol=1e-15)
    for function in (euler.T_euler, euler.T_euler_inv):
        batch = function(phi, theta)
        assert batch.shape == (3, 3, 3) and np.all(np.isfinite(batch))
        for i in range(3):
            np.testing.assert_allclose(batch[i], function(phi[i], theta[i]), rtol=1e-14)
    np.testing.assert_array_equal(euler.R_bn_row3(phi, theta), euler.R_bn(phi, theta, 0.0)[:, 2])


def test_body_to_ned_and_ned_to_body_rotate_a_vector_and_agree_with_casadi():
    from more_transformations.casadi import euler as euler_ca

    angles = (0.1, -0.2, 1.3)
    v = np.array([1.0, 2.0, 3.0])
    R_bn = euler.R_bn(*angles)

    np.testing.assert_allclose(euler.body_to_ned(v, *angles), R_bn @ v, atol=1e-15)
    np.testing.assert_allclose(euler.ned_to_body(v, *angles), R_bn.T @ v, atol=1e-15)
    casadi = np.array(euler_ca.body_to_ned(v, *angles)).ravel()
    np.testing.assert_allclose(casadi, R_bn @ v, atol=1e-15)
    np.testing.assert_allclose(np.array(euler_ca.ned_to_body(v, *angles)).ravel(), R_bn.T @ v, atol=1e-15)


def test_kinematic_matrices_are_inverse_and_the_rates_round_trip():
    eta = np.array([1.0, 2.0, 3.0, 0.1, -0.2, 1.3])
    nu = np.array([1.0, -0.5, 0.2, 0.1, 0.2, -0.3])

    np.testing.assert_allclose(euler.J_eta_to_body(*eta[3:]) @ euler.J_body_to_eta(*eta[3:]), np.eye(6), atol=1e-12)
    np.testing.assert_allclose(euler.nu_from_eta_dot(eta, euler.eta_dot(eta, nu)), nu, atol=1e-12)


def test_the_integration_keeps_a_rotation():
    R = euler.integrate_R_bn(euler.R_bn(0.1, 0.2, 0.3), [0.0, 0.0, 0.0, 0.1, 0.2, 0.3], 0.01)

    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    with pytest.raises(ValueError):
        euler.integrate_R_bn(np.eye(3), [0.1, 0.2], 0.01)


def test_namespace_class_holds_the_module_functions():
    for name in euler.__all__:
        assert getattr(Euler, name) is getattr(euler, name), name
    assert {n for n in vars(Euler) if not n.startswith("__")} == set(euler.__all__)


def test_rzyx_row3_equals_row_3_of_rzyx():
    for phi, theta in ((0.3, -0.7), (-2.0, 1.5707963267948966)):
        np.testing.assert_array_equal(euler.R_bn_row3(phi, theta), euler.R_bn(phi, theta, 0.9)[2])


def test_euler_functions_take_a_batch_of_attitudes():
    phi, theta, psi = np.array([0.1, -0.4]), np.array([0.2, 0.5]), np.array([0.3, 2.5])
    v = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.2]])
    R = euler.R_bn(phi, theta, psi)
    eta = np.column_stack([v, phi, theta, psi])

    np.testing.assert_allclose(euler.from_R_bn(R), (phi, theta, psi), atol=1e-14)
    assert euler.body_to_ned(v, phi, theta, psi).shape == (2, 3) and euler.J_body_to_eta(phi, theta, psi).shape == (2, 6, 6)
    for i in range(2):
        np.testing.assert_array_equal(euler.body_to_ned(v, phi, theta, psi)[i], euler.body_to_ned(v[i], phi[i], theta[i], psi[i]))
        np.testing.assert_array_equal(euler.ned_to_body(v, phi, theta, psi)[i], euler.ned_to_body(v[i], phi[i], theta[i], psi[i]))
        np.testing.assert_array_equal(euler.eta_dot(eta, eta)[i], euler.eta_dot(eta[i], eta[i]))
        np.testing.assert_array_equal(euler.integrate_R_bn(R, eta, 0.01)[i], euler.integrate_R_bn(R[i], eta[i], 0.01))


def test_euler_jacobians_match_central_differences_and_relative_velocity():
    from more_transformations.casadi import euler as euler_ca

    v, w, ang = np.array([1.0, -2.0, 0.5]), np.array([0.3, -0.1, 0.7]), np.array([0.4, -0.6, 1.1])

    def central(f):
        h = 1e-6
        return np.stack([(f(*(ang + h * e)) - f(*(ang - h * e))) / (2 * h) for e in np.eye(3)], axis=-1)

    for jac, f in (
        (euler.R_bn_jacobian(v, *ang), lambda p, t, s: euler.R_bn(p, t, s) @ v),
        (euler.R_nb_jacobian(v, *ang), lambda p, t, s: euler.R_nb(p, t, s) @ v),
        (euler.T_euler_jacobian(w, *ang[:2]), lambda p, t, s: euler.T_euler(p, t) @ w),
    ):
        np.testing.assert_allclose(jac, central(f), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(np.array(euler_ca.R_bn_jacobian(v, *ang)), euler.R_bn_jacobian(v, *ang), atol=1e-15)
    np.testing.assert_allclose(np.array(euler_ca.R_nb_jacobian(v, *ang)), euler.R_nb_jacobian(v, *ang), atol=1e-15)
    np.testing.assert_allclose(np.array(euler_ca.T_euler_jacobian(w, *ang[:2])), euler.T_euler_jacobian(w, *ang[:2]), atol=1e-15)
    assert euler.R_bn_jacobian(np.ones((4, 3)), 0.1, 0.2, 0.3).shape == (4, 3, 3)
    nu, current = np.array([1.0, 0.5, 0.0, 0.0, 0.0, 0.1]), np.array([0.0, 1.0, 0.2])
    np.testing.assert_array_equal(euler.relative_velocity(nu, current, *ang)[3:], nu[3:])
    np.testing.assert_allclose(euler.relative_velocity(nu, current, *ang)[:3], nu[:3] - euler.R_bn(*ang).T @ current, atol=1e-15)
    np.testing.assert_allclose(np.array(euler_ca.relative_velocity(nu, current, *ang)).ravel(), euler.relative_velocity(nu, current, *ang), atol=1e-15)
