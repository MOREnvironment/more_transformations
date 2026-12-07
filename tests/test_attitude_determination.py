import numpy as np
import pytest

from more_transformations import attitude_determination, euler, magnetic
from more_transformations.attitude_determination import AttitudeDetermination
from more_transformations.magnetic import Magnetic


def test_quest_refuses_a_collinear_vector_set_and_keeps_a_valid_one():
    R = euler.R_bn(0.2, -0.1, 1.0)
    V = np.array([[1.0, 2.0, -3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    for W, V_ in ((R @ V, V), (R @ V, np.eye(3)), (np.eye(3), V), (np.zeros((3, 2)), np.eye(3)[:, :2])):
        with pytest.raises(ValueError, match="collinear"):
            attitude_determination.quest(W, V_)
    V2 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])  # two vectors fix the rotation
    R_est, _ = attitude_determination.quest(R @ V2, V2)
    np.testing.assert_allclose(R_est, R, atol=1e-12)


def test_quest_recovers_a_known_rotation_from_noise_free_vectors():
    R = euler.R_bn(0.2, -0.1, 1.0)
    V = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]).T

    R_est, q = attitude_determination.quest(R @ V, V)

    np.testing.assert_allclose(R_est, R, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(q), 1.0)


def test_static_attitude_round_trips_against_the_rotation_matrix():
    phi, theta, psi = 0.1, -0.2, 0.7
    R = euler.R_bn(phi, theta, psi)
    f = R.T @ np.array([0.0, 0.0, -9.81])
    m = R.T @ np.array([1.0, 0.0, 0.5])

    np.testing.assert_allclose(attitude_determination.roll_pitch_yaw_static(f, m), (phi, theta, psi), atol=1e-12)
    np.testing.assert_allclose(attitude_determination.roll_pitch_from_acc(f, b_acc=np.zeros(3)), (phi, theta), atol=1e-12)
    np.testing.assert_allclose(
        attitude_determination.roll_pitch_yaw_static(f, m, declination=0.1)[2], psi + 0.1, atol=1e-12
    )


def test_namespace_classes_hold_the_module_functions():
    for module, cls in ((attitude_determination, AttitudeDetermination), (magnetic, Magnetic)):
        for name in module.__all__:
            assert getattr(cls, name) is getattr(module, name), name
        assert {n for n in vars(cls) if not n.startswith("__")} == set(module.__all__)


def test_roll_pitch_and_heading_take_a_batch_and_quest_takes_one_problem():
    f = np.array([[0.0, 0.0, -9.81], [0.5, -1.0, -9.6]])
    m = np.array([[20.0, 1.0, 40.0], [18.0, -3.0, 41.0]])
    phi, theta, psi = attitude_determination.roll_pitch_yaw_static(f, m, declination=0.05)

    for i in range(2):
        assert (phi[i], theta[i], psi[i]) == attitude_determination.roll_pitch_yaw_static(f[i], m[i], declination=0.05)


def test_tilt_compensated_heading_matches_the_static_yaw_and_the_declination():
    from more_transformations.casadi import attitude_determination as ad_ca

    phi, theta, psi = 0.1, -0.2, 0.7
    R = euler.R_bn(phi, theta, psi)
    f, m = R.T @ [0.0, 0.0, -9.81], R.T @ [1.0, 0.0, 0.5]

    heading = attitude_determination.tilt_compensated_heading(m, phi, theta)

    assert abs(heading - attitude_determination.roll_pitch_yaw_static(f, m)[2]) < 1e-15  # two computations: equal to rounding
    assert abs(heading - psi) < 1e-15
    assert abs(attitude_determination.tilt_compensated_heading(m, phi, theta, declination=3.0) - (psi + 3.0 - 2 * np.pi)) < 1e-15
    assert abs(float(ad_ca.tilt_compensated_heading(m, phi, theta)) - heading) < 1e-15
    assert attitude_determination.tilt_compensated_heading(np.stack([m, m]), phi, [theta, theta]).shape == (2,)


def test_heading_pitch_from_baseline_recovers_a_constructed_attitude():
    from more_transformations.casadi import attitude_determination as ad_ca

    theta, psi = -0.3, 2.9
    b_body = np.array([2.0, 0.4, -0.1])
    b_ned = euler.R_bn(0.0, theta, psi) @ b_body

    t, p = attitude_determination.pitch_heading_from_baseline(b_ned, b_body)

    assert abs(t - theta) < 1e-14 and abs(p - psi) < 1e-14
    assert [round(float(x), 12) for x in ad_ca.pitch_heading_from_baseline(b_ned, b_body)] == [round(t, 12), round(p, 12)]
    t, p = attitude_determination.pitch_heading_from_baseline([0.0, 3.0, 0.0], [3.0, 0.0, 0.0])
    assert (t, p) == (0.0, np.pi / 2)
    with pytest.raises(ValueError):
        attitude_determination.pitch_heading_from_baseline([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])


def test_pitch_heading_from_baseline_refuses_a_baseline_along_y_to_rounding_but_not_a_near_one():
    ad = attitude_determination
    # x and z components of rounding size (here 1e-16 and 2e-16 against 5): residue, not a direction
    b_body = np.array([1e-16, 5.0, -2e-16])
    with pytest.raises(ValueError, match="y axis"):
        ad.pitch_heading_from_baseline([1.0, 2.0, 3.0], b_body)
    with pytest.raises(ValueError, match="y axis"):  # one refused element refuses the batch
        ad.pitch_heading_from_baseline(np.ones((2, 3)), np.array([[2.0, 0.4, -0.1], b_body]))
    with pytest.raises(ValueError, match="y axis"):
        ad.pitch_heading_from_baseline([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    # a baseline only 1e-8 of its length off the y axis is accepted: the angles are ~1e-8 accurate, not noise
    theta, psi = -0.3, 2.9
    b_body = np.array([1e-8, 5.0, 2e-8])
    b_ned = euler.R_bn(0.0, theta, psi) @ b_body
    t, p = ad.pitch_heading_from_baseline(b_ned, b_body)
    assert np.isfinite(t) and np.isfinite(p)


def test_the_roll_from_the_specific_force_is_pi_not_minus_pi_upside_down_numpy_and_casadi():
    """1.1.1: the roll is in (-pi, pi] in both twins (and in roll_pitch_yaw_static) where atan2(-fy, -fz) gives -pi."""
    from more_transformations import kernels as K
    from more_transformations.casadi import attitude_determination as ad_ca

    for f in ([0.0, 0.0, 9.81], [0.0, 1e-17, 9.81], [0.3, 0.0, 9.81], [0.0, 0.0, 0.0]):
        phi, theta = attitude_determination.roll_pitch_from_acc(f)
        phi_ca, theta_ca = ad_ca.roll_pitch_from_acc(f)
        assert -np.pi < phi <= np.pi and float(phi_ca) == phi and float(theta_ca) == theta, f
        assert K.roll_pitch_from_acc(*f) == (phi, theta), f
    assert attitude_determination.roll_pitch_from_acc([0.0, 0.0, 9.81])[0] == np.pi
    assert attitude_determination.roll_pitch_yaw_static([0.0, 0.0, 9.81], [0.2, 0.0, 0.4])[0] == np.pi



def test_pitch_heading_from_baseline_with_the_true_length_uses_the_measured_direction_only():
    """With ``length`` the measured baseline counts by its direction: a constructed attitude is recovered from a
    baseline of any measured length (Teunissen 2010, eq. 2). The heading changes with the length through the pitch
    (``psi = atan2(b_e, b_n) - atan2(by, bx cos theta + bz sin theta)``)."""
    from more_transformations.casadi import attitude_determination as ad_ca

    theta, psi = -0.3, 2.9
    b_body = np.array([2.0, 0.4, -0.1])
    L = float(np.linalg.norm(b_body))
    b_true = euler.R_bn(0.0, theta, psi) @ b_body
    for k in (0.97, 1.0, 1.03):  # the measured length off by -3 %, 0, +3 %: the direction is exact
        t, p = attitude_determination.pitch_heading_from_baseline(k * b_true, b_body, length=L)
        assert abs(t - theta) < 1e-14 and abs(p - psi) < 1e-14
    # without the length, a measured length off by 3 % moves the pitch, and through it the heading
    t_measured, p_measured = attitude_determination.pitch_heading_from_baseline(1.03 * b_true, b_body)
    assert abs(t_measured - theta) > 1e-3 and abs(p_measured - psi) > 1e-4
    # a batch with one length per row, and the CasADi twin
    B = np.stack([0.97 * b_true, 1.03 * b_true])
    t, p = attitude_determination.pitch_heading_from_baseline(B, np.stack([b_body, b_body]), length=[L, L])
    assert np.all(np.abs(t - theta) < 1e-14) and np.all(np.abs(p - psi) < 1e-14)
    t_ca, p_ca = ad_ca.pitch_heading_from_baseline(1.03 * b_true, b_body, length=L)
    assert abs(float(t_ca) - theta) < 1e-14 and abs(float(p_ca) - psi) < 1e-14
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            attitude_determination.pitch_heading_from_baseline(b_true, b_body, length=bad)
        with pytest.raises(ValueError):
            ad_ca.pitch_heading_from_baseline(b_true, b_body, length=bad)
    with pytest.raises(ValueError):
        attitude_determination.pitch_heading_from_baseline([0.0, 0.0, 0.0], b_body, length=L)
    with pytest.raises(ValueError):
        ad_ca.pitch_heading_from_baseline([0.0, 0.0, 0.0], b_body, length=L)
