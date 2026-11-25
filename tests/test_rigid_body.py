import numpy as np

from more_transformations import rigid_body
from more_transformations.rigid_body import RigidBody


def test_lever_arm_velocity_of_a_spinning_body():
    # Yaw rate 2 rad/s, point 3 m ahead of the origin: v = omega x r = 6 m/s sideways.
    v = rigid_body.transfer_velocity(np.zeros(3), np.array([0.0, 0.0, 2.0]), np.array([3.0, 0.0, 0.0]))

    np.testing.assert_allclose(v, [0.0, 6.0, 0.0])


def test_namespace_class_holds_the_module_functions():
    for name in rigid_body.__all__:
        assert getattr(RigidBody, name) is getattr(rigid_body, name), name
    assert {n for n in vars(RigidBody) if not n.startswith("__")} == set(rigid_body.__all__)


def test_rigid_body_transfers_take_a_batch():
    nu = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.2, 0.1, 0.0, 0.0]])
    r = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, -1.0]])

    for i in range(2):
        np.testing.assert_array_equal(rigid_body.transfer_twist(nu, r)[i], rigid_body.transfer_twist(nu[i], r[i]))
        np.testing.assert_array_equal(rigid_body.transfer_wrench(nu, r)[i], rigid_body.transfer_wrench(nu[i], r[i]))
        np.testing.assert_array_equal(
            rigid_body.transfer_velocity(nu[:, :3], nu[:, 3:], r)[i],
            rigid_body.transfer_velocity(nu[i, :3], nu[i, 3:], r[i]))
        np.testing.assert_array_equal(
            rigid_body.transfer_acceleration(nu[:, :3], nu[:, 3:], nu[:, 3:], r)[i],
            rigid_body.transfer_acceleration(nu[i, :3], nu[i, 3:], nu[i, 3:], r[i]))


def test_pose_group_laws_lever_arm_interpolation_and_exp_log():
    import pytest
    from more_transformations import euler, pose, rotations
    from more_transformations.casadi import pose as pose_ca
    from more_transformations.pose import Pose

    for name in pose.__all__:
        assert getattr(Pose, name) is getattr(pose, name), name
    p1, R1 = np.array([1.0, 2.0, -1.0]), euler.R_bn(0.2, -0.3, 1.1)
    p2, R2 = np.array([-0.5, 0.4, 2.0]), euler.R_bn(-0.1, 0.4, -2.0)
    x = np.array([0.7, -0.2, 0.1])

    p, R = pose.compose(p1, R1, p2, R2)
    pi, Ri = pose.invert(p1, R1)

    np.testing.assert_allclose(pose.transform_point(x, p, R), pose.transform_point(pose.transform_point(x, p2, R2), p1, R1), atol=1e-14)
    np.testing.assert_allclose(pose.compose(pi, Ri, p1, R1)[0], 0.0, atol=1e-14)
    np.testing.assert_allclose(pose.compose(pi, Ri, p1, R1)[1], np.eye(3), atol=1e-14)
    np.testing.assert_allclose(pose.transform_point(x, p1, R1), p1 + R1 @ x, atol=1e-15)  # the lever arm
    for t in (0.0, 1.0):
        pt, Rt = pose.interpolate(p1, R1, p2, R2, t)
        np.testing.assert_allclose(pt, (p1, p2)[int(t)], atol=1e-15)
        np.testing.assert_allclose(Rt, (R1, R2)[int(t)], atol=1e-14)
    xi = np.array([1.0, -2.0, 0.5, 0.3, -0.2, 0.9])
    np.testing.assert_allclose(pose.log(*pose.exp(xi)), xi, atol=1e-14)
    np.testing.assert_array_equal(pose.exp(np.r_[xi[:3], 0.0, 0.0, 0.0])[0], xi[:3])
    np.testing.assert_allclose(pose.exp(xi)[1], rotations.from_rotation_vector(xi[3:]), atol=1e-15)
    np.testing.assert_allclose(np.array(pose_ca.exp(xi)[0]).ravel(), pose.exp(xi)[0], atol=1e-15)
    np.testing.assert_allclose(np.array(pose_ca.log(p, R)).ravel(), pose.log(p, R), atol=1e-14)
    np.testing.assert_allclose(np.array(pose_ca.compose(p1, R1, p2, R2)[0]).ravel(), p, atol=1e-15)
    np.testing.assert_allclose(np.array(pose_ca.interpolate(p1, R1, p2, R2, 0.3)[1]), pose.interpolate(p1, R1, p2, R2, 0.3)[1], atol=1e-14)
    np.testing.assert_allclose(np.array(pose_ca.transform_point(x, p1, R1)).ravel(), pose.transform_point(x, p1, R1), atol=1e-15)
    np.testing.assert_allclose(np.array(pose_ca.invert(p1, R1)[0]).ravel(), pi, atol=1e-15)
    assert pose.compose(np.stack([p1, p1]), np.stack([R1, R1]), p2, R2)[1].shape == (2, 3, 3)
    with pytest.raises(ValueError):
        pose.transform_point(x, p1, np.eye(2))


def test_pose_matrix_form_and_adjoint():
    import pytest

    from more_transformations import euler, pose, rigid_body

    p, R = np.array([1.0, -2.0, 0.5]), euler.R_bn(0.1, -0.2, 0.7)
    T = pose.to_matrix(p, R)
    p2, R2 = pose.from_matrix(T)
    np.testing.assert_array_equal(p2, p)
    np.testing.assert_array_equal(R2, R)
    T[3, 0] = 0.1
    with pytest.raises(ValueError):
        pose.from_matrix(T)
    nu = np.array([0.3, -0.1, 0.2, 0.05, 0.1, -0.2])
    np.testing.assert_allclose(pose.adjoint(p, np.eye(3)) @ nu, rigid_body.transfer_twist(nu, -p), atol=1e-14)
    np.testing.assert_allclose(
        pose.adjoint(*pose.invert(p, R)), np.linalg.inv(pose.adjoint(p, R)), atol=1e-13
    )
