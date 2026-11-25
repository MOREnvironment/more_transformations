"""Elementary rotations, the skew-symmetric matrix, the 6x6 lever-arm matrix and the SO(3) exponential and logarithm.

Equations:

* ``S(v) = [[0, -v3, v2], [v3, 0, -v1], [-v2, v1, 0]]``, ``S(v) a = v x a``
  (Fossen 2011, eq. 2.10, p. 20); ``vex`` is its inverse.
* ``H(r) = [[I3, S(r)^T], [0, I3]]`` (Fossen 2011, eq. 3.24, p. 49).
* Principal rotations ``Rx``, ``Ry``, ``Rz`` (Fossen 2011, eq. 2.15, p. 22).
* ``exp(S(phi)) = I + sin(t)/t S(phi) + (1 - cos(t))/t^2 S(phi)^2``, ``t = |phi|``
  (Fossen 2011, eq. 2.12, p. 21); its inverse, the angle and axis and the
  re-orthonormalisation of a rotation matrix (Fossen 2011, eqs. 2.6-2.7, 2.51-2.53,
  pp. 20-28).

Each rotation takes one angle or an array of angles. A scalar gives a
(3, 3) matrix; an array of shape ``s`` gives an array of shape ``s + (3, 3)``.
Every other function takes one input or a batch, with the components on the last axis:
a vector is (3,) or (N, 3), a matrix (3, 3) or (N, 3, 3).

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Eqs. 2.10, 2.15, pp. 20-22; eq. 3.24, p. 49.
"""

from __future__ import annotations

from typing import Any, Optional, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations._shapes import as_float as _as_float
from more_transformations._shapes import matrix_batch, vector_batch
from more_transformations._shapes import finite_scalar, non_negative_integer, positive_integer, tolerance
from more_transformations._shapes import real_scalar as _real_scalar
from more_transformations.kernels.rotations import (
    Rx_planar_entries,
    Ry_planar_entries,
    Rz_planar_entries,
)

__all__ = [
    "Rx",
    "Ry",
    "Rz",
    "skew",
    "vex",
    "H_matrix",
    "from_rotation_vector",
    "to_rotation_vector",
    "angle_axis",
    "normalize",
]


def _filled(a: NDArray[np.float64], entries: dict[tuple[int, int], Any]) -> NDArray[np.float64]:
    """A ``a.shape + (3, 3)`` array of zeros with ``entries[(i, j)]`` in place."""
    R = np.zeros(a.shape + (3, 3))
    for (i, j), value in entries.items():
        R[..., i, j] = value
    return R


def Rx(a: ArrayLike) -> NDArray[np.float64]:
    """Elementary rotation about the x axis.

    Parameters
    ----------
    a : float or array_like
        Angle [rad]; a scalar or an array of any shape.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3) for a scalar, ``a.shape + (3, 3)`` for an array.

    Raises
    ------
    TypeError
        If ``a`` is not real numbers.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.15, p. 22.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import rotations
    >>> rotations.Rx(np.pi / 2).round(3)
    array([[ 1.,  0.,  0.],
           [ 0.,  0., -1.],
           [ 0.,  1.,  0.]])
    >>> rotations.Rx(np.zeros(4)).shape
    (4, 3, 3)
    """
    a = _as_float(a)
    c, ms, s, _ = Rx_planar_entries(a)  # (c, -s, s, c)
    return _filled(a, {(0, 0): 1.0, (1, 1): c, (1, 2): ms, (2, 1): s, (2, 2): c})


def Ry(a: ArrayLike) -> NDArray[np.float64]:
    """Elementary rotation about the y axis.

    Parameters
    ----------
    a : float or array_like
        Angle [rad]; a scalar or an array of any shape.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3) for a scalar, ``a.shape + (3, 3)`` for an array.

    Raises
    ------
    TypeError
        If ``a`` is not real numbers.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.15, p. 22.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import rotations
    >>> rotations.Ry(np.pi / 2).round(3)
    array([[ 0.,  0.,  1.],
           [ 0.,  1.,  0.],
           [-1.,  0.,  0.]])
    """
    a = _as_float(a)
    c, s, ms, _ = Ry_planar_entries(a)  # (c, s, -s, c)
    return _filled(a, {(0, 0): c, (0, 2): s, (1, 1): 1.0, (2, 0): ms, (2, 2): c})


def Rz(a: ArrayLike) -> NDArray[np.float64]:
    """Elementary rotation about the z axis.

    Parameters
    ----------
    a : float or array_like
        Angle [rad]; a scalar or an array of any shape.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3) for a scalar, ``a.shape + (3, 3)`` for an array.

    Raises
    ------
    TypeError
        If ``a`` is not real numbers.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.15, p. 22.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import rotations
    >>> rotations.Rz(np.pi / 2).round(3)
    array([[ 0., -1.,  0.],
           [ 1.,  0.,  0.],
           [ 0.,  0.,  1.]])
    """
    a = _as_float(a)
    c, ms, s, _ = Rz_planar_entries(a)  # (c, -s, s, c)
    return _filled(a, {(0, 0): c, (0, 1): ms, (1, 0): s, (1, 1): c, (2, 2): 1.0})


def skew(v: ArrayLike) -> NDArray[np.float64]:
    """Skew-symmetric matrix ``S(v)`` of a 3-vector, with ``S(v) a = v x a``.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector ``[x, y, z]``, or N of them with the components on the last axis.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        ``[[0, -z, y], [z, 0, -x], [-y, x, 0]]``.

    Raises
    ------
    ValueError
        If the last axis of ``v`` does not have three elements.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.10, p. 20.

    Examples
    --------
    >>> from more_transformations import rotations
    >>> rotations.skew([1.0, 2.0, 3.0])
    array([[ 0., -3.,  2.],
           [ 3.,  0., -1.],
           [-2.,  1.,  0.]])
    """
    v = vector_batch(v, 3, "v")
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    S = np.zeros(v.shape + (3,))
    S[..., 0, 1], S[..., 0, 2] = -z, y  # (Fossen 2011, eq. 2.10, p. 20)
    S[..., 1, 0], S[..., 1, 2] = z, -x
    S[..., 2, 0], S[..., 2, 1] = -y, x
    return S


def vex(S: ArrayLike, *, tol: float = 1e-9) -> NDArray[np.float64]:
    """Vector of a skew-symmetric matrix, the inverse of `skew`.

    Parameters
    ----------
    S : array_like, shape (3, 3) or (N, 3, 3)
        Skew-symmetric matrix, or a stack of them.
    tol : float, optional
        Largest allowed ``|S + S^T|`` entry, finite and >= 0 (``tol=0``: exactly skew-symmetric).

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``v`` with ``S = skew(v)``.

    Raises
    ------
    ValueError
        If ``S`` is not 3 x 3, is not skew-symmetric within ``tol``, or ``tol`` is negative or not finite.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.10, p. 20 (inverse map).

    Examples
    --------
    >>> from more_transformations import rotations
    >>> rotations.vex(rotations.skew([1.0, 2.0, 3.0]))
    array([1., 2., 3.])
    """
    S = matrix_batch(S, 3, 3, "Input")
    if np.max(np.abs(S + np.swapaxes(S, -1, -2))) > tolerance(tol, "tol"):
        raise ValueError("Input matrix is not skew-symmetric")
    return np.stack([S[..., 2, 1], S[..., 0, 2], S[..., 1, 0]], axis=-1)


def H_matrix(r: ArrayLike) -> NDArray[np.float64]:
    """6 x 6 matrix ``H(r)`` that moves a twist by the lever arm ``r``.

    Parameters
    ----------
    r : array_like, shape (3,) or (N, 3)
        Vector from the body origin to the new point, in the body frame
        (z down) [m]; or N of them.

    Returns
    -------
    numpy.ndarray, shape (6, 6) or (N, 6, 6)
        ``[[I3, S(r)^T], [0, I3]]``.

    Raises
    ------
    ValueError
        If the last axis of ``r`` does not have three elements.

    References
    ----------
    .. [1] Fossen (2011), eq. 3.24, p. 49.

    Examples
    --------
    >>> from more_transformations import rotations
    >>> rotations.H_matrix([1.0, 0.0, 0.0])[0:3, 3:6] + 0.0
    array([[ 0.,  0.,  0.],
           [ 0.,  0.,  1.],
           [ 0., -1.,  0.]])
    """
    S = skew(r)
    H = np.zeros(S.shape[:-2] + (6, 6))
    H[..., :3, :3] = np.eye(3)  # (Fossen 2011, eq. 3.24, p. 49)
    H[..., 3:, 3:] = np.eye(3)
    H[..., :3, 3:] = np.swapaxes(S, -1, -2)
    return H


def from_rotation_vector(phi: ArrayLike) -> NDArray[np.float64]:
    """Rotation matrix ``exp(S(phi))`` of a rotation vector (Rodrigues' formula).

    Parameters
    ----------
    phi : array_like, shape (3,) or (N, 3)
        Rotation vector ``phi = beta lambda`` [rad]: the angle ``beta`` times the unit axis ``lambda``; for the
        rotation kinematics the angular increment ``omega dt`` in BODY. N vectors in one call give N matrices.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        Rotation by ``|phi|`` about ``phi / |phi|``.

    Raises
    ------
    ValueError
        If the last axis of ``phi`` does not have three elements.

    Notes
    -----
    For ``|phi|^2 < 1e-24`` the second-order Taylor series ``I + K + K^2 / 2`` is used, with ``K = S(phi)``, to
    avoid ``0/0`` in ``sin(t)/t``. The exponential integrates ``R_dot = R S(omega)``:
    ``R(t + dt) = R(t) exp(S(omega dt))``.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.12, p. 21.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import rotations
    >>> rotations.from_rotation_vector([0.0, 0.0, np.pi / 2]).round(3)
    array([[ 0., -1.,  0.],
           [ 1.,  0.,  0.],
           [ 0.,  0.,  1.]])
    """
    w = vector_batch(phi, 3, "phi")
    th2 = (w * w).sum(axis=-1)  # beta^2 of (Fossen 2011, eq. 2.12, p. 21), beta = |w|, lambda = w / |w|
    small = th2 < 1e-24
    K = skew(w)
    KK = K @ K
    taylor = np.eye(3) + K + 0.5 * KK  # second-order Taylor series of (Fossen 2011, eq. 2.12, p. 21)
    t2 = np.where(small, 1.0, th2)  # a harmless value where the series is used
    th = np.sqrt(t2)
    A, B = np.sin(th) / th, (1 - np.cos(th)) / t2  # sin(beta)/beta, (1 - cos beta)/beta^2, S(lambda) = S(w)/beta
    full = np.eye(3) + A[..., None, None] * K + B[..., None, None] * KK  # (Fossen 2011, eq. 2.12, p. 21)
    return cast("NDArray[np.float64]", np.where(small[..., None, None], taylor, full))


def to_rotation_vector(R: ArrayLike) -> NDArray[np.float64]:
    """Rotation vector of a rotation matrix, the inverse of `from_rotation_vector`.

    Computed through the unit quaternion (Shepperd extraction), which is
    well conditioned for every angle including ``theta -> pi``.

    Parameters
    ----------
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix in SO(3), or a stack of them.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        Rotation vector ``w = theta k`` with ``|w| = theta`` in [0, pi]. At
        ``theta = pi`` the sign of the axis is ambiguous.

    Raises
    ------
    ValueError
        If ``R`` is not 3 x 3.

    References
    ----------
    .. [1] Fossen (2011), Theorem 2.1 and eqs. 2.51-2.53, pp. 21, 28.

    Examples
    --------
    >>> from more_transformations import rotations
    >>> w = [0.1, -0.2, 0.3]
    >>> rotations.to_rotation_vector(rotations.from_rotation_vector(w)).round(6)
    array([ 0.1, -0.2,  0.3])
    """
    from more_transformations import quaternion as _quaternion

    q = _quaternion.from_R_bn(R)  # canonical: eta >= 0, so theta in [0, pi]
    eta, eps = q[..., 0], q[..., 1:]
    n = np.linalg.norm(eps, axis=-1)  # |eps| = sin(theta/2) (Fossen 2011, eqs. 2.52-2.53, p. 28)
    small = n < 1e-12  # eps -> 0 at theta -> 0, the axis is undefined
    n_safe = np.where(small, 1.0, n)
    theta = 2.0 * np.arctan2(n, eta)  # (Fossen 2011, eqs. 2.51-2.52, p. 28)
    full = theta[..., None] * eps / n_safe[..., None]  # theta lambda, lambda = eps / |eps| (Fossen 2011, eq. 2.53, p. 28)
    return cast("NDArray[np.float64]", np.where(small[..., None], 2.0 * eps, full))  # first-order limit when small


def angle_axis(R: ArrayLike) -> tuple[Any, NDArray[np.float64]]:
    """Angle and axis of a rotation matrix.

    Parameters
    ----------
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix in SO(3), or a stack of them.

    Returns
    -------
    theta : float or numpy.ndarray, shape (N,)
        Angle in [0, pi] [rad].
    axis : numpy.ndarray, shape (3,) or (N, 3)
        Unit axis ``k`` with ``R = from_rotation_vector(theta k)``. For ``theta = 0`` the
        axis is undefined and ``[1, 0, 0]`` is returned.

    Raises
    ------
    ValueError
        If ``R`` is not 3 x 3.

    References
    ----------
    .. [1] Fossen (2011), Theorem 2.1, eq. 2.11, p. 21.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler, rotations
    >>> theta, axis = rotations.angle_axis(euler.R_bn(0.0, 0.0, np.pi / 2))
    >>> round(theta, 6), axis.round(6)
    (1.570796, array([0., 0., 1.]))
    """
    w = to_rotation_vector(R)
    theta = np.linalg.norm(w, axis=-1)
    small = theta < 1e-12  # a zero rotation has no axis; the x axis is returned
    full = w / np.where(small, 1.0, theta)[..., None]  # (Fossen 2011, Theorem 2.1, eq. 2.11, p. 21)
    axis = np.where(small[..., None], np.array([1.0, 0.0, 0.0]), full)
    return (float(theta) if theta.ndim == 0 else theta), axis


def normalize(
    R: ArrayLike,
    *,
    step: Optional[int] = None,
    every: int = 50,
    tol: float = 1e-6,
) -> NDArray[np.float64]:
    """Re-orthonormalise a rotation matrix.

    One Newton-Schulz step ``R (3 I - R^T R) / 2`` each call, and the SVD
    projection onto SO(3) every ``every`` steps or when the orthogonality
    error ``|R^T R - I|_F`` exceeds ``tol``. In a stack the projection runs on
    the matrices whose own error exceeds ``tol`` (on all of them when
    ``step % every == 0``).

    Parameters
    ----------
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix, or a stack of them.
    step : int, optional
        Current integration step, 0 or more; the SVD projection runs when
        ``step % every == 0``.
    every : int, optional
        Steps between SVD projections, at least 1.
    tol : float, optional
        Orthogonality error that triggers the SVD projection, finite and >= 0
        (``tol=0`` projects every matrix whose error is not exactly 0).

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        Corrected rotation matrix, in SO(3) after a projection.

    Raises
    ------
    ValueError
        If ``R`` is not 3 x 3, ``step`` is negative, ``every`` is below 1 or ``tol`` is negative or not finite.
    TypeError
        If ``step`` or ``every`` is not an integer, or ``tol`` is not a real number.

    Notes
    -----
    Both corrections are numerical methods. The orthogonality condition is
    ``R^T R = I`` and ``det R = +1`` (Fossen 2011, eqs. 2.6-2.7, p. 20).

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.6-2.7, p. 20.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler, rotations
    >>> R = euler.R_bn(0.1, 0.2, 0.3) * 1.001
    >>> bool(np.allclose(rotations.normalize(R, step=0), euler.R_bn(0.1, 0.2, 0.3), atol=1e-9))
    True
    """
    R = matrix_batch(R, 3, 3, "R")
    step = None if step is None else non_negative_integer(step, "step")
    every = positive_integer(every, "every")
    tol = tolerance(tol, "tol")
    Rt = np.swapaxes(R, -1, -2)
    R = 0.5 * R @ (3 * np.eye(3) - Rt @ R)  # Newton-Schulz step
    Rt = np.swapaxes(R, -1, -2)

    err = np.linalg.norm(Rt @ R - np.eye(3), ord="fro", axis=(-2, -1))  # drift from R^T R = I (Fossen 2011, eq. 2.7, p. 20)

    project = (err > tol) | (step is not None and step % every == 0)
    if np.any(project):
        R = np.array(R)
        U, _, Vt = np.linalg.svd(R[project])  # projection onto SO(3)
        P = U @ Vt
        neg = np.linalg.det(P) < 0  # det R = +1 (Fossen 2011, eq. 2.6, p. 20)
        if np.any(neg):
            U[neg, :, -1] *= -1
            P[neg] = U[neg] @ Vt[neg]
        R[project] = P
    return R


class Rotations:
    """Namespace of the functions of `more_transformations.rotations`."""

    Rx = staticmethod(Rx)
    Ry = staticmethod(Ry)
    Rz = staticmethod(Rz)
    skew = staticmethod(skew)
    vex = staticmethod(vex)
    H_matrix = staticmethod(H_matrix)
    from_rotation_vector = staticmethod(from_rotation_vector)
    to_rotation_vector = staticmethod(to_rotation_vector)
    angle_axis = staticmethod(angle_axis)
    normalize = staticmethod(normalize)
