import warnings

import numpy as np
import pytest

from more_transformations import linalg


def test_safe_inverse_refuses_what_is_not_a_square_matrix():
    for bad in (np.ones(2), np.ones((2, 3)), np.ones((2, 2, 3))):
        with pytest.raises(ValueError):
            linalg.safe_inverse(bad)


def test_is_symmetric_refuses_a_matrix_that_is_not_square():
    for bad in (np.ones((1, 3)), np.ones((3, 1)), np.ones((2, 3)), np.ones((4, 1, 3))):
        with pytest.raises(ValueError, match="square"):
            linalg.is_symmetric(bad)
    assert linalg.is_symmetric(np.ones((1, 1))) is True


def test_safe_inverse_refuses_a_negative_or_non_finite_rcond_and_allows_zero():
    for bad in (-1e-12, float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="rcond"):
            linalg.safe_inverse(np.eye(2), rcond=bad)
    singular = np.array([[1.0, 0.0], [0.0, 0.0]])
    np.testing.assert_array_equal(linalg.safe_inverse(singular, rcond=0.0), singular)
    np.testing.assert_allclose(linalg.safe_inverse(np.diag([2.0, 4.0]), rcond=0.0), np.diag([0.5, 0.25]))


def test_linalg_checks_and_corrects_symmetry_and_definiteness():
    M = np.array([[2.0, 1e-3], [0.0, 1.0]])

    assert linalg.is_positive_definite(np.eye(2)) is True and linalg.is_positive_definite(-np.eye(2)) is False
    with pytest.warns(UserWarning):
        np.testing.assert_array_equal(linalg.ensure_symmetric(M), linalg.symmetrize(M))
    with pytest.raises(ValueError):
        linalg.assert_positive_definite(-np.eye(2), name="P")
    np.testing.assert_allclose(linalg.safe_inverse(np.zeros((2, 2))), np.zeros((2, 2)))
    for bad in (-1.0, float("nan"), float("inf")):  # a tolerance is finite and at least 0
        for f in (linalg.is_symmetric, linalg.ensure_symmetric, linalg.is_positive_definite):
            with pytest.raises(ValueError, match="tol"):
                f(np.eye(2), tol=bad)
    with warnings.catch_warnings():  # an exactly symmetric matrix passes at tol=0 without a warning
        warnings.simplefilter("error")
        np.testing.assert_array_equal(linalg.ensure_symmetric(np.eye(2), tol=0), np.eye(2))


def test_linalg_functions_take_a_stack_of_matrices():
    P = np.array([[[2.0, 1e-3], [0.0, 1.0]], [[2.0, 0.5], [0.5, 1.0]], [[1.0, 2.0], [2.0, 1.0]]])

    assert linalg.symmetrize(P).shape == (3, 2, 2)
    np.testing.assert_array_equal(linalg.is_symmetric(P), [False, True, True])
    np.testing.assert_array_equal(linalg.is_positive_definite(P), [True, True, False])
    with pytest.warns(UserWarning):
        np.testing.assert_array_equal(linalg.ensure_symmetric(P), linalg.symmetrize(P))
    np.testing.assert_allclose(linalg.safe_inverse(P[:2]) @ P[:2], np.broadcast_to(np.eye(2), (2, 2, 2)), atol=1e-12)
    with pytest.raises(ValueError):
        linalg.assert_positive_definite(P)


def test_transform_covariance_rotates_symmetrises_and_matches_sampling():
    from more_transformations.casadi import linalg as linalg_ca

    P = np.array([[4.0, 1.0, 0.0], [1.0, 2.0, 0.5], [0.0, 0.5, 1.0]])
    T = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    x = np.random.default_rng(0).multivariate_normal(np.zeros(3), P, size=200000)

    C = linalg.transform_covariance(P, T)

    np.testing.assert_allclose(C, np.cov((x @ T.T).T), atol=0.03)
    np.testing.assert_array_equal(C, C.T)
    np.testing.assert_array_equal(C, T @ P @ T.T)
    np.testing.assert_array_equal(np.array(linalg_ca.transform_covariance(P, T)), C)
    assert linalg.transform_covariance(np.stack([P, 2 * P]), T).shape == (2, 2, 2)
    with pytest.raises(ValueError):
        linalg.transform_covariance(P, np.ones((2, 2)))
