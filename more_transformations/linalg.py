"""Symmetry, positive definiteness and inversion of square matrices.

Equations:

* ``symmetrize``: ``(M + M^T) / 2`` (Fossen 2011, eq. 6.40, p. 118).
* ``transform_covariance``: ``T P T^T`` (Sola, Deray and Atchuthan 2018, eq. 55).

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Eq. 6.40, p. 118.
.. [2] Sola, J., Deray, J. and Atchuthan, D. (2018). A micro Lie theory for state
   estimation in robotics. arXiv:1812.01537. Section III-H, eqs. 54-55.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations._shapes import as_float as _as_float
from more_transformations._shapes import flag as _flag
from more_transformations._shapes import tolerance as _tolerance
from more_transformations._shapes import text as _text

__all__ = [
    "symmetrize",
    "is_symmetric",
    "ensure_symmetric",
    "is_positive_definite",
    "assert_positive_definite",
    "safe_inverse",
    "transform_covariance",
]


def _square(M: ArrayLike) -> NDArray[np.float64]:
    """``M`` as a float array of one square matrix or a stack of them."""
    M = _as_float(M)
    if M.ndim < 2 or M.shape[-1] != M.shape[-2]:
        raise ValueError(f"Matrix must be square, got {M.shape}")
    return M


def symmetrize(M: ArrayLike, *, inplace: bool = False) -> NDArray[np.float64]:
    """Symmetric part of a square matrix, ``(M + M^T) / 2``.

    Parameters
    ----------
    M : array_like, shape (n, n) or (N, n, n)
        Square matrix.
    inplace : bool, optional
        Overwrite ``M`` (a float array) with the result.

    Returns
    -------
    numpy.ndarray, shape (n, n) or (N, n, n)
        The symmetric matrix; ``M`` itself when ``inplace`` is true.

    Raises
    ------
    ValueError
        If ``M`` is not a square matrix.

    References
    ----------
    .. [1] Fossen (2011), eq. 6.40, p. 118.

    Examples
    --------
    >>> from more_transformations import linalg
    >>> linalg.symmetrize([[1.0, 2.0], [0.0, 1.0]])
    array([[1., 1.],
           [1., 1.]])
    """
    M = _square(M)
    inplace = _flag(inplace, "inplace")

    if inplace:
        M[:] = 0.5 * (M + np.swapaxes(M, -1, -2))  # (Fossen 2011, eq. 6.40, p. 118)
        return M

    return np.asarray(0.5 * (M + np.swapaxes(M, -1, -2)))  # (Fossen 2011, eq. 6.40, p. 118)


def is_symmetric(M: ArrayLike, *, tol: float = 1e-10) -> bool | NDArray[np.bool_]:
    """Whether a matrix equals its transpose within an absolute tolerance.

    Parameters
    ----------
    M : array_like, shape (n, n) or (N, n, n)
        Matrix.
    tol : float, optional
        Absolute tolerance of the entrywise comparison, finite and >= 0. The
        relative tolerance of `numpy.isclose` (1e-5) also applies, so ``tol=0``
        accepts a matrix equal to its transpose to that relative tolerance.

    Returns
    -------
    bool
        ``True`` if ``numpy.allclose(M, M.T, atol=tol)``.

    Raises
    ------
    ValueError
        If ``M`` is not 2-D and square (the transpose does not match), or ``tol`` is negative or not finite.

    Examples
    --------
    >>> from more_transformations import linalg
    >>> linalg.is_symmetric([[1.0, 2.0], [2.0, 1.0]])
    True
    """
    M = np.asarray(M)
    if M.ndim < 2 or M.shape[-1] != M.shape[-2]:  # a 1 x n matrix would broadcast against its n x 1 transpose
        raise ValueError(f"Matrix must be square, got {M.shape}")
    ok = np.all(np.isclose(M, np.swapaxes(M, -1, -2), atol=_tolerance(tol, "tol")), axis=(-2, -1))
    return bool(ok) if M.ndim == 2 else ok


def ensure_symmetric(M: ArrayLike, *, tol: float = 1e-10, warn: bool = True) -> NDArray[np.float64]:
    """Return a matrix that is symmetric: unchanged if it already is, else symmetrised.

    A matrix whose asymmetry ``max |M - M^T|`` is at most ``tol`` is returned as
    is. Otherwise ``(M + M^T) / 2`` is returned, with a warning when ``warn``
    is true.

    Parameters
    ----------
    M : array_like, shape (n, n) or (N, n, n)
        Square matrix.
    tol : float, optional
        Symmetry tolerance, finite and >= 0. With ``tol=0`` only an exactly
        symmetric matrix is returned as is.
    warn : bool, optional
        Emit a `UserWarning` when a correction is applied.

    Returns
    -------
    numpy.ndarray, shape (n, n) or (N, n, n)
        The symmetric matrix.

    Raises
    ------
    ValueError
        If ``M`` is not a square matrix, or ``tol`` is negative or not finite.

    Examples
    --------
    >>> from more_transformations import linalg
    >>> linalg.ensure_symmetric([[1.0, 1e-12], [0.0, 1.0]]).tolist()
    [[1.0, 1e-12], [0.0, 1.0]]
    >>> linalg.ensure_symmetric([[1.0, 2.0], [0.0, 1.0]], warn=False)
    array([[1., 1.],
           [1., 1.]])
    """
    M = _square(M)
    tol = _tolerance(tol, "tol")
    warn = _flag(warn, "warn")

    Mt = np.swapaxes(M, -1, -2)
    asym_each = np.max(np.abs(M - Mt), axis=(-2, -1))  # size of the antisymmetric part of each matrix
    bad = ~(asym_each <= tol)  # asymmetry above tol, or NaN

    if not np.any(bad):
        return M

    asym = np.max(asym_each)  # the worst matrix of the stack

    if warn:
        if asym < 1e-6:
            warnings.warn(
                f"Matrix slightly asymmetric (max diff={asym:.2e}), symmetrizing.", stacklevel=2
            )
        else:
            warnings.warn(
                f"Matrix strongly asymmetric (max diff={asym:.2e}), symmetrizing.", stacklevel=2
            )

    return np.asarray(np.where(bad[..., None, None], 0.5 * (M + Mt), M))  # (Fossen 2011, eq. 6.40, p. 118)


def is_positive_definite(M: ArrayLike, *, tol: float = 1e-12) -> bool | NDArray[np.bool_]:
    """Whether all eigenvalues of a symmetric matrix exceed ``tol``.

    Parameters
    ----------
    M : array_like, shape (n, n) or (N, n, n)
        Symmetric matrix; only its lower triangle is read.
    tol : float, optional
        Smallest allowed eigenvalue (exclusive), finite and >= 0; ``tol=0``
        tests for strictly positive eigenvalues.

    Returns
    -------
    bool
        ``True`` if every eigenvalue is greater than ``tol``.

    Raises
    ------
    ValueError
        If ``M`` is not a square matrix, or ``tol`` is negative or not finite.

    Examples
    --------
    >>> from more_transformations import linalg
    >>> linalg.is_positive_definite([[2.0, 0.0], [0.0, 1.0]])
    True
    >>> linalg.is_positive_definite([[1.0, 2.0], [2.0, 1.0]])
    False
    """
    M = _as_float(M)

    if M.ndim < 2 or M.shape[-1] != M.shape[-2]:
        raise ValueError("Matrix must be square")

    eigvals = np.linalg.eigvalsh(M)
    ok = np.all(eigvals > _tolerance(tol, "tol"), axis=-1)
    return bool(ok) if M.ndim == 2 else ok


def assert_positive_definite(M: ArrayLike, *, name: str = "Matrix") -> None:
    """Raise if a matrix is not positive definite.

    Parameters
    ----------
    M : array_like, shape (n, n) or (N, n, n)
        Symmetric matrix.
    name : str, optional
        Name used in the error message.

    Returns
    -------
    None
        Nothing; the call returns when ``M`` is positive definite.

    Raises
    ------
    ValueError
        If ``M`` is not square or is not positive definite.

    Examples
    --------
    >>> from more_transformations import linalg
    >>> linalg.assert_positive_definite([[2.0, 0.0], [0.0, 1.0]])
    """
    name = _text(name, "name")
    if not np.all(is_positive_definite(M)):
        raise ValueError(f"{name} is not positive definite")


def safe_inverse(M: ArrayLike, *, rcond: float = 1e-12) -> NDArray[np.float64]:
    """Matrix inverse with a fall-back to the pseudo-inverse.

    Parameters
    ----------
    M : array_like, shape (n, n) or (N, n, n)
        Square matrix.
    rcond : float, optional
        Cut-off of small singular values in the pseudo-inverse, finite and >= 0; 0 keeps every singular value.

    Returns
    -------
    numpy.ndarray, shape (n, n) or (N, n, n)
        ``inv(M)``, or ``pinv(M, rcond)`` if ``M`` is singular.

    Raises
    ------
    ValueError
        If ``M`` is not a square matrix or a batch of square matrices, or ``rcond`` is negative or not finite.
    numpy.linalg.LinAlgError
        If the singular value decomposition of the pseudo-inverse does not
        converge.

    Examples
    --------
    >>> from more_transformations import linalg
    >>> linalg.safe_inverse([[2.0, 0.0], [0.0, 4.0]])
    array([[0.5 , 0.  ],
           [0.  , 0.25]])
    >>> linalg.safe_inverse([[1.0, 0.0], [0.0, 0.0]])
    array([[1., 0.],
           [0., 0.]])
    """
    rcond = _tolerance(rcond, "rcond")
    M = np.asarray(M)
    if M.ndim < 2 or M.shape[-1] != M.shape[-2]:
        raise ValueError(f"Matrix must be square, got {M.shape}")
    try:
        return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        if M.ndim > 2:  # the pseudo-inverse only for the matrices that need it
            flat = M.reshape((-1,) + M.shape[-2:])
            return np.stack([safe_inverse(m, rcond=rcond) for m in flat]).reshape(M.shape)
        return np.linalg.pinv(M, rcond=rcond)



def transform_covariance(P: ArrayLike, T: ArrayLike) -> NDArray[np.float64]:
    """Covariance of a linearly transformed vector, ``T P T^T``, symmetrised.

    Parameters
    ----------
    P : array_like, shape (n, n) or (N, n, n)
        Covariance matrix of the input.
    T : array_like, shape (m, n) or (N, m, n)
        Matrix (a rotation, a lever-arm map or a Jacobian) of the transformation; its number of columns is ``n``.

    Returns
    -------
    numpy.ndarray, shape (m, m) or (N, m, m)
        ``(C + C^T) / 2`` with ``C = T P T^T``, so that round-off cannot make it asymmetric.

    Raises
    ------
    ValueError
        If ``P`` is not square, ``T`` is not a matrix or does not have ``n`` columns, or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    For ``y = T x`` with ``cov(x) = P``, ``cov(y) = E[T (x - x0)(x - x0)^T T^T] = T P T^T``; for a
    non-linear map ``T`` is its Jacobian, the first-order propagation ``Sigma_Y = J Sigma_X J^T``
    (Sola, Deray and Atchuthan 2018, section III-H, eqs. 54-55). To move the covariance of a
    position from one frame to another, ``T`` is the rotation matrix.

    References
    ----------
    .. [1] Sola, J., Deray, J. and Atchuthan, D. (2018). A micro Lie theory for state estimation in
       robotics. arXiv:1812.01537, section III-H, eqs. 54-55.

    Examples
    --------
    >>> from more_transformations import linalg
    >>> linalg.transform_covariance([[4.0, 0.0], [0.0, 1.0]], [[0.0, -1.0], [1.0, 0.0]])
    array([[1., 0.],
           [0., 4.]])
    """
    P = _square(P)
    T = _as_float(T)
    if T.ndim < 2 or T.shape[-1] != P.shape[-1]:
        raise ValueError(f"T must be a matrix with {P.shape[-1]} columns, got shape {T.shape}")
    C = T @ P @ np.swapaxes(T, -1, -2)  # (Sola et al. 2018, eq. 55)
    return np.asarray(0.5 * (C + np.swapaxes(C, -1, -2)))


class LinAlg:
    """Namespace of the functions of `more_transformations.linalg`."""

    symmetrize = staticmethod(symmetrize)
    is_symmetric = staticmethod(is_symmetric)
    ensure_symmetric = staticmethod(ensure_symmetric)
    is_positive_definite = staticmethod(is_positive_definite)
    assert_positive_definite = staticmethod(assert_positive_definite)
    safe_inverse = staticmethod(safe_inverse)
    transform_covariance = staticmethod(transform_covariance)
