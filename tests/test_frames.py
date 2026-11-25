import numpy as np
import pytest

from more_transformations import euler, frames, quaternion
from more_transformations.frames import Frames


def test_ned_enu_swap_and_flip_down():
    np.testing.assert_allclose(frames.ned_to_enu(np.array([1.0, 2.0, 3.0])), [2.0, 1.0, -3.0])
    np.testing.assert_allclose(frames.enu_to_ned(np.array([2.0, 1.0, -3.0])), [1.0, 2.0, 3.0])


def test_batched_swaps_match_single_and_ros_order():
    v = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, 0.5]])
    for f in (frames.ned_to_enu, frames.frd_to_flu):
        np.testing.assert_array_equal(f(v), np.array([f(r) for r in v]))
    q = np.array([0.5, 0.1, -0.3, 0.8]); q = q / np.linalg.norm(q)
    np.testing.assert_array_equal(quaternion.from_xyzw(quaternion.to_xyzw(q)), q)
    np.testing.assert_allclose(
        quaternion.to_xyzw(frames.q_to_enu_flu(q)),
        quaternion.to_xyzw(frames.q_to_enu_flu(quaternion.from_xyzw(quaternion.to_xyzw(q)))), atol=1e-15)


def test_to_frame_enu_flu_equals_the_pair_functions_and_inverts():
    v = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(frames.to_frame(v, kind="world"), v)
    np.testing.assert_array_equal(frames.to_frame(v, kind="world", frame="Enu"), frames.ned_to_enu(v))
    np.testing.assert_array_equal(frames.to_frame(v, kind="body", body="FLU"), frames.frd_to_flu(v))
    R = euler.R_bn(0.3, -0.2, 2.5)
    q = quaternion.from_R_bn(R)
    kw = dict(frame="ENU", body="FLU")
    np.testing.assert_array_equal(frames.to_frame(R, kind="rotation", **kw), frames.R_to_enu_flu(R))
    np.testing.assert_array_equal(frames.to_frame(q, kind="quat", **kw), frames.q_to_enu_flu(q))
    for x, kind in ((v, "world"), (v, "body"), (R, "rotation"), (q, "quat"), ([0.3, -0.2, 2.5], "euler")):
        back = frames.from_frame(frames.to_frame(x, kind=kind, **kw), kind=kind, **kw)
        np.testing.assert_allclose(back, x, atol=1e-14)
    twist = np.array([1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
    np.testing.assert_array_equal(
        frames.to_frame(twist, kind="body", body="FLU"),
        np.r_[frames.frd_to_flu(twist[:3]), frames.frd_to_flu(twist[3:])])
    with pytest.raises(ValueError, match="world"):
        frames.to_frame(v, kind="position")
    with pytest.raises(ValueError):
        frames.to_frame(v, kind="World")


def test_non_involutory_triads_are_applied_and_inverted_in_the_right_direction():
    v = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(frames.to_frame(v, kind="body", body="RDF"), [2.0, 3.0, 1.0])
    np.testing.assert_array_equal(frames.from_frame([2.0, 3.0, 1.0], kind="body", body="RDF"), v)
    np.testing.assert_array_equal(frames.to_frame(v, kind="world", frame="NWU"), [1.0, -2.0, -3.0])
    R = euler.R_bn(0.3, -0.2, 2.5)
    q = quaternion.from_R_bn(R)
    for kw in (dict(frame="NED", body="RDF"), dict(frame="NWU", body="RDF"), dict(frame="NUE", body="DFR")):
        Rw, Rb = frames.R_world(kw["frame"]), frames.R_body(kw["body"])
        rot = frames.to_frame(R, kind="rotation", **kw)
        np.testing.assert_allclose(rot, Rw @ R @ Rb.T, atol=1e-15)
        np.testing.assert_allclose(frames.from_frame(rot, kind="rotation", **kw), R, atol=1e-14)
        np.testing.assert_allclose(quaternion.R_bn(frames.to_frame(q, kind="quat", **kw)), rot, atol=1e-14)
        np.testing.assert_allclose(rot @ Rb @ v, Rw @ R @ v, atol=1e-14)
        for x, kind in ((v, "world"), (v, "body"), (R, "rotation"), (q, "quat")):
            back = frames.from_frame(frames.to_frame(x, kind=kind, **kw), kind=kind, **kw)
            np.testing.assert_allclose(back, x, atol=1e-14)


def test_triad_argument_types_and_empty_batches():
    with pytest.raises(TypeError):
        frames.R_world(None)
    with pytest.raises(TypeError):
        frames.to_frame([1.0, 2.0, 3.0], kind="world", body=["F", "R", "D"])
    for kind, n in (("quat", 4), ("euler", 3), ("world", 3)):
        assert frames.to_frame(np.zeros((0, n)), kind=kind, frame="ENU", body="FLU").shape == (0, n)


def test_triad_matrices_and_validation():
    np.testing.assert_array_equal(frames.R_world("ENU"), frames.R_NED_ENU)
    np.testing.assert_array_equal(frames.R_body("flu"), frames.R_FRD_FLU)
    np.testing.assert_array_equal(frames.R_world("NED"), np.eye(3))
    np.testing.assert_array_equal(frames.R_body("RDF"), [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    with pytest.raises(ValueError):
        frames.R_world("ENU")[0, 0] = 2.0
    for bad, f in (("NEU", frames.R_world), ("NNE", frames.R_world), ("ENX", frames.R_world),
                   ("FRU", frames.R_body), ("FRR", frames.R_body), ("ND", frames.R_world)):
        with pytest.raises(ValueError, match=bad):
            f(bad)


def test_euler_shortcut_matches_the_rotation_path_and_yaw_helpers():
    phi, theta, psi = 0.3, -0.4, 2.5
    np.testing.assert_allclose(
        frames.to_frame([phi, theta, psi], kind="euler", frame="ENU", body="FLU"),
        frames.euler_to_enu_flu(phi, theta, psi), atol=1e-14)
    np.testing.assert_allclose(frames.euler_from_enu_flu(*frames.euler_to_enu_flu(phi, theta, psi)),
                               [phi, theta, psi], atol=1e-14)
    assert float(frames.yaw_to_enu(0.0)) == pytest.approx(np.pi / 2)
    assert float(frames.yaw_from_enu(frames.yaw_to_enu(3.0))) == pytest.approx(3.0)
    assert float(frames.yaw_to_enu(-90.0, unit="deg")) == 180.0


def test_euler_shortcut_wraps_like_the_path_and_broadcasts():
    for phi, psi in ((-np.pi, 0.2), (4.0, 0.2), (0.3, 7.0)):
        np.testing.assert_allclose(
            frames.euler_to_enu_flu(phi, 0.1, psi),
            frames.to_frame([phi, 0.1, psi], kind="euler", frame="ENU", body="FLU"), atol=1e-14)
    assert float(frames.euler_to_enu_flu(-np.pi, 0.0, 0.0)[0]) == np.pi
    assert [np.shape(a) for a in frames.euler_to_enu_flu(0.1, [0.1, 0.2], 0.3)] == [(2,)] * 3
    with pytest.raises(ValueError):
        frames.euler_to_enu_flu(0.1, [0.1, 0.2], [1.0, 2.0, 3.0])


def test_covariance_conversion():
    P = np.diag([1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
    out = frames.covariance_to_frame(P, kind="world", frame="ENU")
    np.testing.assert_allclose(np.diag(out), [2.0, 1.0, 3.0, 0.2, 0.1, 0.3])
    np.testing.assert_allclose(frames.covariance_from_frame(out, kind="world", frame="ENU"), P)
    for bad in (np.eye(4), np.eye(3)[:2], np.ones((3, 6)), np.float64(1.0)):
        with pytest.raises(ValueError):
            frames.covariance_to_frame(bad, kind="world")
    for kind in ("rotation", "quat", "euler", "World"):
        with pytest.raises(ValueError):
            frames.covariance_to_frame(np.eye(3), kind=kind)


def test_covariance_uses_the_whole_matrix_and_the_right_matrices():
    A = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    P = np.block([[A, 0.1 * A], [0.1 * A, 2 * A]])
    T = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])  # R_body("RDF")
    np.testing.assert_allclose(frames.covariance_to_frame(A, kind="body", body="RDF"), T @ A @ T.T, atol=1e-15)
    np.testing.assert_allclose(frames.covariance_from_frame(A, kind="body", body="RDF"), T.T @ A @ T, atol=1e-15)
    D = np.kron(np.eye(2), np.diag([1.0, -1.0, -1.0]))  # blockdiag(R_world("NWU"), R_world("NWU"))
    np.testing.assert_allclose(frames.covariance_to_frame(P, kind="world", frame="NWU"), D @ P @ D.T)
    out = frames.covariance_to_frame(np.stack([A, 2 * A]), kind="body", body="RDF")
    np.testing.assert_allclose(out[1], 2 * T @ A @ T.T, atol=1e-15)
    # a covariance given to to_frame is read as rows, so the dedicated names are the way to convert it
    assert not np.allclose(frames.to_frame(A, kind="body", body="RDF"), out[0])


def test_the_axis_swaps_are_read_only():
    for swap in (frames.R_NED_ENU, frames.R_FRD_FLU):
        with pytest.raises(ValueError):
            swap[0, 0] = 2.0


def test_casadi_one_row_batch_stays_a_row():
    import casadi as ca
    from more_transformations.casadi import frames as FC
    v = np.array([[1.0, 2.0, 3.0]])
    for x in (v, ca.DM(v), ca.SX(ca.DM(v))):
        assert FC.ned_to_enu(x).shape == (1, 3)
    np.testing.assert_array_equal(np.array(ca.DM(FC.ned_to_enu(ca.DM(v)))), frames.ned_to_enu(v))
    assert FC.ned_to_enu(ca.DM([1.0, 2.0, 3.0])).shape == (3, 1)


def test_namespace_class_holds_the_module_functions():
    for name in frames.__all__:
        assert getattr(Frames, name) is getattr(frames, name), name
    assert {n for n in vars(Frames) if not n.startswith("__")} == set(frames.__all__)


def test_frame_conversions_take_a_batch():
    R = euler.R_bn(np.array([0.1, -0.4]), np.array([0.2, 0.5]), np.array([0.3, 2.5]))
    q = quaternion.from_R_bn(R)

    for i in range(2):
        np.testing.assert_array_equal(frames.R_to_enu_flu(R)[i], frames.R_to_enu_flu(R[i]))
        np.testing.assert_array_equal(frames.q_to_enu_flu(q)[i], frames.q_to_enu_flu(q[i]))
    np.testing.assert_allclose(frames.R_from_enu_flu(frames.R_to_enu_flu(R)), R, atol=1e-15)
