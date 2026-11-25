import numpy as np
import pytest

from more_transformations import euler, rotations


def test_skew_is_the_cross_product_and_vex_inverts_it():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([-4.0, 5.0, 0.5])

    S = rotations.skew(a)

    np.testing.assert_allclose(S @ b, np.cross(a, b))
    np.testing.assert_allclose(rotations.vex(S), a)
    for bad in (-1.0, float("nan"), float("inf")):  # a tolerance is finite and at least 0
        with pytest.raises(ValueError, match="tol"):
            rotations.vex(S, tol=bad)
        with pytest.raises(ValueError, match="tol"):
            rotations.normalize(np.eye(3), tol=bad)


def test_casadi_skew_matches_numpy():
    import casadi as ca
    from more_transformations.casadi import rotations as rotations_ca

    a = [1.0, 2.0, 3.0]

    S = rotations_ca.skew(ca.DM(a))

    np.testing.assert_allclose(np.array(ca.DM(S)), rotations.skew(a))


def test_rotations_serve_one_angle_or_an_array_of_angles():
    a = np.array([0.3, -1.2, 2.0])
    for rotation in (rotations.Rx, rotations.Ry, rotations.Rz):
        batch = rotation(a)
        assert batch.shape == (3, 3, 3) and rotation(0.3).shape == (3, 3)
        for i in range(3):
            np.testing.assert_array_equal(batch[i], rotation(a[i]))
        np.testing.assert_allclose(batch[1] @ batch[1].T, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(rotations.Rz(0.3) @ rotations.Ry(0.2) @ rotations.Rx(0.1), euler.R_bn(0.1, 0.2, 0.3), atol=1e-15)


def test_skew_vex_and_the_lever_arm_matrix_take_a_batch():
    r = np.array([[1.0, 2.0, 3.0], [-0.5, 0.1, 2.0]])

    for i in range(2):
        np.testing.assert_array_equal(rotations.skew(r)[i], rotations.skew(r[i]))
        np.testing.assert_array_equal(rotations.H_matrix(r)[i], rotations.H_matrix(r[i]))
    np.testing.assert_array_equal(rotations.vex(rotations.skew(r)), r)
    assert rotations.skew(r).shape == (2, 3, 3) and rotations.H_matrix(r).shape == (2, 6, 6)


def test_rotation_vector_and_its_inverse_angle_axis_and_normalize_take_a_batch():
    w = np.array([[0.1, -0.2, 0.3], [0.0, 0.0, 0.0], [1e-14, 0.0, 0.0], [0.0, 2.0, 0.5]])
    R = rotations.from_rotation_vector(w)

    assert R.shape == (4, 3, 3)
    np.testing.assert_allclose(rotations.to_rotation_vector(R), w, atol=1e-12)
    theta, axis = rotations.angle_axis(R)
    np.testing.assert_allclose(theta, np.linalg.norm(w, axis=-1), atol=1e-12)
    np.testing.assert_array_equal(axis[1], [1.0, 0.0, 0.0])
    for i in range(4):
        np.testing.assert_array_equal(R[i], rotations.from_rotation_vector(w[i]))
        np.testing.assert_array_equal(rotations.normalize(R * 1.001)[i], rotations.normalize(R[i] * 1.001))
    with pytest.raises(ValueError):
        rotations.from_rotation_vector([0.1, 0.2])
