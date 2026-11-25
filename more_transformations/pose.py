"""Rigid poses ``(p, R)``: composition, inversion, interpolation, exponential, logarithm, matrix form and adjoint.

A pose is the pair ``(p, R)`` of the position ``p`` of a body in the world frame and the rotation
matrix ``R = R_bn`` from the body to the world frame (one pose, or a batch with ``p`` of shape (N, 3) and
``R`` of shape (N, 3, 3)). It maps a body point ``x`` to the world point ``p + R x``, which is also the
position of a sensor mounted at the body offset ``x`` (the lever arm).

Equations (the group SE(3) in the homogeneous matrix ``M = [[R, p], [0, 1]]``):

* ``compose``: ``M1 M2`` gives ``(p1 + R1 p2, R1 R2)`` (Sola, Deray and Atchuthan 2018, eq. 171).
* ``invert``: ``M^-1`` gives ``(-R^T p, R^T)`` (eq. 170).
* ``transform_point``: ``x -> p + R x`` (eq. 181).
* ``exp`` and ``log`` with the tangent vector ``xi = [rho; phi]``: ``R = Exp(phi)``, ``p = V(phi) rho``
  with ``V(phi) = I + (1 - cos t) / t^2 [phi]x + (t - sin t) / t^3 [phi]x^2``, ``t = |phi|``
  (eqs. 172-174), and ``rho = V^-1(phi) p`` with ``V^-1 = I - 1/2 [phi]x + (1 / t^2 - cot(t / 2) / (2 t)) [phi]x^2``,
  the inverse of the left Jacobian of SO(3) (eq. 146).
* ``to_matrix`` and ``from_matrix``: the homogeneous matrix ``M = [[R, p], [0, 1]]`` (Sola, Deray and Atchuthan 2018, eq. 168, p. 16).
* ``adjoint``: the 6 x 6 matrix ``[[R, [p]x R], [0, R]]`` that maps a twist ``[v; omega]`` given in the body
  frame to the world frame (eq. 175, Example 6, p. 7; eqs. 33-34 for its inverse and product).
* ``interpolate``: linear interpolation of the position and the spherical linear interpolation of
  the rotation (Shoemake 1985, sec. 3.3, p. 248), in `more_transformations.quaternion.slerp`.

References
----------
.. [1] Sola, J., Deray, J. and Atchuthan, D. (2018). A micro Lie theory for state estimation in robotics.
   arXiv:1812.01537. Eqs. 134-135 (SO(3)) and 145-146, 154-155 and 168-175 (SE(3)), 181; eqs. 20 and 29-34
   (adjoint) and Example 6, p. 7.
.. [2] Shoemake, K. (1985). Animating rotation with quaternion curves. *SIGGRAPH Computer Graphics*,
   19(3), 245-254, sec. 3.3, p. 248.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations import quaternion as _quaternion
from more_transformations import rotations as _rotations
from more_transformations._shapes import as_float as _as_float
from more_transformations._shapes import broadcast_batch, mat_vec, matrix_batch, vector_batch

__all__ = ["compose", "invert", "transform_point", "interpolate", "exp", "log", "to_matrix", "from_matrix", "adjoint"]

_ROW_TOL = 1e-12  # largest allowed distance of the last row of a homogeneous matrix from [0, 0, 0, 1]
_ROTATION_TOL = 1e-9  # largest allowed |R^T R - I| entry and |det R - 1| of a rotation block

_SMALL = 0.05  # [rad] below this angle the coefficients of V are evaluated by their Taylor series


def _T(R: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.swapaxes(R, -1, -2)


def compose(p1: ArrayLike, R1: ArrayLike, p2: ArrayLike, R2: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Composition of two poses, ``(p1 + R1 p2, R1 R2)``.

    If pose 2 is given relative to pose 1, the result is pose 2 in the frame of pose 1's reference.

    Parameters
    ----------
    p1, p2 : array_like, shape (3,) or (N, 3)
        Positions [m].
    R1, R2 : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrices from the body to the world frame.

    Returns
    -------
    p, R : numpy.ndarray, shape (3,) and (3, 3), or (N, 3) and (N, 3, 3)
        The composed pose.

    Raises
    ------
    ValueError
        If a position is not a 3-vector, a rotation is not a 3 x 3 matrix, or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 171.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import pose, rotations
    >>> p, R = pose.compose([1.0, 0.0, 0.0], rotations.Rz(np.pi / 2), [1.0, 0.0, 0.0], np.eye(3))
    >>> p.round(6).tolist(), float(R[0, 1].round(6))
    ([1.0, 1.0, 0.0], -1.0)
    """
    p1 = vector_batch(p1, 3, "p1")
    p2 = vector_batch(p2, 3, "p2")
    R1 = matrix_batch(R1, 3, 3, "R1")
    R2 = matrix_batch(R2, 3, 3, "R2")
    p1, p2, R1, R2 = broadcast_batch((p1, 1), (p2, 1), (R1, 2), (R2, 2))
    return p1 + mat_vec(R1, p2), R1 @ R2  # (Sola et al. 2018, eq. 171)


def invert(p: ArrayLike, R: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Inverse of a pose, ``(-R^T p, R^T)``.

    Parameters
    ----------
    p : array_like, shape (3,) or (N, 3)
        Position [m].
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix from the body to the world frame.

    Returns
    -------
    p, R : numpy.ndarray, shape (3,) and (3, 3), or (N, 3) and (N, 3, 3)
        The pose of the world in the body.

    Raises
    ------
    ValueError
        If ``p`` is not a 3-vector, ``R`` is not a 3 x 3 matrix, or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 170.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import pose
    >>> pose.invert([1.0, 2.0, 3.0], np.eye(3))[0]
    array([-1., -2., -3.])
    """
    p = vector_batch(p, 3, "p")
    R = matrix_batch(R, 3, 3, "R")
    p, R = broadcast_batch((p, 1), (R, 2))
    Rt = _T(R)
    return -mat_vec(Rt, p), Rt  # (Sola et al. 2018, eq. 170)


def transform_point(x: ArrayLike, p: ArrayLike, R: ArrayLike) -> NDArray[np.float64]:
    """Point of a pose: the body point ``x`` in the world frame, ``p + R x``.

    This is also the sensor lever arm: a sensor mounted at the body offset ``r`` is at
    ``transform_point(r, p, R_bn)`` in the world frame.

    Parameters
    ----------
    x : array_like, shape (3,) or (N, 3)
        Point in the body frame [m].
    p : array_like, shape (3,) or (N, 3)
        Position of the body in the world frame [m].
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix from the body to the world frame.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        The point in the world frame [m].

    Raises
    ------
    ValueError
        If ``x`` or ``p`` is not a 3-vector, ``R`` is not a 3 x 3 matrix, or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    The covariance of the result is rotated with `more_transformations.linalg.transform_covariance`,
    with ``R`` as the matrix, for the covariance of ``x``.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 181.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import pose, rotations
    >>> pose.transform_point([1.0, 0.0, 0.0], [10.0, 0.0, 0.0], rotations.Rz(np.pi / 2)).round(6)
    array([10.,  1.,  0.])
    """
    x = vector_batch(x, 3, "x")
    p = vector_batch(p, 3, "p")
    R = matrix_batch(R, 3, 3, "R")
    return p + mat_vec(R, x)  # (Sola et al. 2018, eq. 181)


def interpolate(
    p1: ArrayLike, R1: ArrayLike, p2: ArrayLike, R2: ArrayLike, t: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Interpolated pose between two poses: linear in the position, spherical linear in the rotation.

    Parameters
    ----------
    p1, p2 : array_like, shape (3,) or (N, 3)
        Positions [m].
    R1, R2 : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrices from the body to the world frame.
    t : float or array_like, shape (N,)
        Interpolation parameter; 0 gives the first pose, 1 the second. A value outside [0, 1]
        extrapolates along the same line and geodesic.

    Returns
    -------
    p, R : numpy.ndarray, shape (3,) and (3, 3), or (N, 3) and (N, 3, 3)
        ``p = p1 + t (p2 - p1)`` and the rotation of `more_transformations.quaternion.slerp` between the
        quaternions of ``R1`` and ``R2``, along the shorter arc.

    Raises
    ------
    ValueError
        If a position is not a 3-vector, a rotation is not a 3 x 3 matrix, or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    References
    ----------
    .. [1] Shoemake (1985), sec. 3.3, p. 248.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import pose, rotations
    >>> p, R = pose.interpolate([0.0, 0.0, 0.0], np.eye(3), [2.0, 0.0, 0.0], rotations.Rz(np.pi / 2), 0.5)
    >>> p.tolist(), round(float(R[1, 0] ** 2), 3)
    ([1.0, 0.0, 0.0], 0.5)
    """
    p1 = vector_batch(p1, 3, "p1")
    p2 = vector_batch(p2, 3, "p2")
    R1 = matrix_batch(R1, 3, 3, "R1")
    R2 = matrix_batch(R2, 3, 3, "R2")
    t = _as_float(t)
    p1, p2, R1, R2, t = broadcast_batch((p1, 1), (p2, 1), (R1, 2), (R2, 2), (t, 0))
    q = _quaternion.slerp(_quaternion.from_R_bn(R1), _quaternion.from_R_bn(R2), t)
    return p1 + t[..., None] * (p2 - p1), _quaternion.R_bn(q)


def _coefficients(theta2: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
    """``a = (1 - cos t) / t^2``, ``b = (t - sin t) / t^3`` and ``c = 1 / t^2 - cot(t / 2) / (2 t)`` for ``t^2 = theta2``."""
    small = theta2 < _SMALL * _SMALL
    t2 = np.where(small, 1.0, theta2)  # a harmless value where the series is used
    t = np.sqrt(t2)
    a = (1.0 - np.cos(t)) / t2
    b = (t - np.sin(t)) / (t2 * t)
    c = 1.0 / t2 - np.cos(0.5 * t) / (2.0 * t * np.sin(0.5 * t))
    x = theta2
    a_s = 1 / 2 - x / 24 + x**2 / 720 - x**3 / 40320
    b_s = 1 / 6 - x / 120 + x**2 / 5040 - x**3 / 362880
    c_s = 1 / 12 + x / 720 + x**2 / 30240 + x**3 / 1209600
    return np.where(small, a_s, a), np.where(small, b_s, b), np.where(small, c_s, c)


def exp(xi: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Pose of a tangent vector, the exponential map of SE(3).

    Parameters
    ----------
    xi : array_like, shape (6,) or (N, 6)
        Tangent vector ``[rho; phi]``: the translational part ``rho`` [m] and the rotation vector ``phi`` [rad].

    Returns
    -------
    p, R : numpy.ndarray, shape (3,) and (3, 3), or (N, 3) and (N, 3, 3)
        ``R = Exp(phi)`` and ``p = V(phi) rho``, with ``V = I + (1 - cos t) / t^2 [phi]x + (t - sin t) / t^3 [phi]x^2``
        and ``t = |phi|``; a Taylor series is used for ``t < 0.05``.

    Raises
    ------
    ValueError
        If ``xi`` does not have six components on its last axis.
    TypeError
        If ``xi`` is not a number or a sequence of numbers.

    Notes
    -----
    A body moving with the constant twist ``xi`` for a unit time reaches the pose ``exp(xi)``. For a
    pure translation (``phi = 0``) ``V = I``, so ``p = rho``.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eqs. 172 and 174.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import pose
    >>> p, R = pose.exp([1.0, 0.0, 0.0, 0.0, 0.0, np.pi / 2])
    >>> p.round(6).tolist(), round(float(R[1, 0]), 6)
    ([0.63662, 0.63662, 0.0], 1.0)
    """
    xi = vector_batch(xi, 6, "xi")
    rho, phi = xi[..., :3], xi[..., 3:]
    K = _rotations.skew(phi)
    a, b, _ = _coefficients((phi * phi).sum(axis=-1))
    V = cast("np.ndarray[Any, np.dtype[np.float64]]", np.eye(3) + a[..., None, None] * K + b[..., None, None] * (K @ K))  # (Sola et al. 2018, eq. 174)
    return mat_vec(V, rho), _rotations.from_rotation_vector(phi)  # (eq. 172)


def log(p: ArrayLike, R: ArrayLike) -> NDArray[np.float64]:
    """Tangent vector of a pose, the logarithmic map of SE(3), the inverse of `exp`.

    Parameters
    ----------
    p : array_like, shape (3,) or (N, 3)
        Position [m].
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix from the body to the world frame.

    Returns
    -------
    numpy.ndarray, shape (6,) or (N, 6)
        ``[rho; phi]`` with ``phi = Log(R)``, of norm at most pi, and ``rho = V^-1(phi) p``,
        ``V^-1 = I - 1/2 [phi]x + (1 / t^2 - cot(t / 2) / (2 t)) [phi]x^2``, ``t = |phi|``.

    Raises
    ------
    ValueError
        If ``p`` is not a 3-vector, ``R`` is not a 3 x 3 matrix, or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    ``V`` equals the left Jacobian of SO(3) (Sola, Deray and Atchuthan 2018, eq. 145), so its inverse is
    eq. 146. The coefficient of ``[phi]x^2`` has the Taylor series ``1/12 + t^2/720 + t^4/30240`` used for
    ``t < 0.05``, and it is finite at ``t = pi``.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eqs. 135, 145-146, 173 and 174.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import pose
    >>> pose.log(*pose.exp([1.0, 2.0, 3.0, 0.1, 0.2, 0.3])).round(6).tolist()
    [1.0, 2.0, 3.0, 0.1, 0.2, 0.3]
    """
    p = vector_batch(p, 3, "p")
    R = matrix_batch(R, 3, 3, "R")
    p, R = broadcast_batch((p, 1), (R, 2))
    phi = _rotations.to_rotation_vector(R)  # (Sola et al. 2018, eq. 135)
    K = _rotations.skew(phi)
    _, _, c = _coefficients((phi * phi).sum(axis=-1))
    V_inv = cast("np.ndarray[Any, np.dtype[np.float64]]", np.eye(3) - 0.5 * K + c[..., None, None] * (K @ K))  # (eq. 146)
    return np.concatenate([mat_vec(V_inv, p), phi], axis=-1)  # (eq. 173)


def to_matrix(p: ArrayLike, R: ArrayLike) -> NDArray[np.float64]:
    """Homogeneous matrix of a pose, ``[[R, p], [0, 1]]``.

    Parameters
    ----------
    p : array_like, shape (3,) or (N, 3)
        Position [m].
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix from the body to the world frame.

    Returns
    -------
    numpy.ndarray, shape (4, 4) or (N, 4, 4)
        ``T`` with ``T[:3, :3] = R``, ``T[:3, 3] = p`` and the last row ``[0, 0, 0, 1]``. ``T @ [x; 1]`` is
        ``[p + R x; 1]``, and the matrix product of two such matrices is `compose`.

    Raises
    ------
    ValueError
        If ``p`` is not a 3-vector, ``R`` is not a 3 x 3 matrix, or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 168 (p. 16).

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import pose, rotations
    >>> pose.to_matrix([1.0, 2.0, 3.0], rotations.Rz(np.pi / 2)).round(6).tolist()
    [[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 0.0, 1.0]]
    """
    p = vector_batch(p, 3, "p")
    R = matrix_batch(R, 3, 3, "R")
    p, R = broadcast_batch((p, 1), (R, 2))
    T = np.zeros(R.shape[:-2] + (4, 4))
    T[..., :3, :3] = R  # (Sola et al. 2018, eq. 168)
    T[..., :3, 3] = p
    T[..., 3, 3] = 1.0
    return T


def from_matrix(T: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Pose of a homogeneous matrix, the inverse of `to_matrix`.

    Parameters
    ----------
    T : array_like, shape (4, 4) or (N, 4, 4)
        Homogeneous matrix ``[[R, p], [0, 1]]``.

    Returns
    -------
    p, R : numpy.ndarray, shape (3,) and (3, 3), or (N, 3) and (N, 3, 3)
        ``p = T[:3, 3]`` and ``R = T[:3, :3]``.

    Raises
    ------
    ValueError
        If ``T`` is not a 4 x 4 matrix, its last row differs from ``[0, 0, 0, 1]`` by more than 1e-12 in any
        entry, or its rotation block is not a rotation matrix: an entry of ``R^T R - I`` or ``det R - 1`` is
        larger than 1e-9 in magnitude (this also refuses a NaN).
    TypeError
        If ``T`` is not a number or a sequence of numbers.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 168 (p. 16).

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import pose, rotations
    >>> T = pose.to_matrix([1.0, 2.0, 3.0], rotations.Rz(np.pi / 2))
    >>> p, R = pose.from_matrix(T)
    >>> p.tolist(), bool(np.allclose(R, rotations.Rz(np.pi / 2)))
    ([1.0, 2.0, 3.0], True)
    """
    T = matrix_batch(T, 4, 4, "T")
    if not np.all(np.abs(T[..., 3, :] - np.array([0.0, 0.0, 0.0, 1.0])) <= _ROW_TOL):
        raise ValueError("The last row of T must be [0, 0, 0, 1]")
    R = T[..., :3, :3]
    if not (
        np.all(np.abs(_T(R) @ R - np.eye(3)) <= _ROTATION_TOL) and np.all(np.abs(np.linalg.det(R) - 1.0) <= _ROTATION_TOL)
    ):
        raise ValueError("The upper left 3 x 3 block of T is not a rotation matrix")
    return np.array(T[..., :3, 3]), np.array(R)


def adjoint(p: ArrayLike, R: ArrayLike) -> NDArray[np.float64]:
    """Adjoint matrix of a pose, ``[[R, [p]x R], [0, R]]``, for twists ordered ``[v; omega]``.

    With ``xi_body`` a twist (velocity ``v`` and angular velocity ``omega``, or a tangent vector ``[rho; phi]``
    as in `exp`) expressed in the body frame, ``adjoint(p, R) @ xi_body`` is the same twist expressed in the world
    frame. The matrix is the 6 x 6 ``Ad`` of the group element ``(p, R)`` for the ordering ``[v; omega]`` of
    Sola, Deray and Atchuthan (2018, eq. 175), whose tangent vector is ``[rho; theta]``. For the ordering
    ``[omega; v]`` the two halves of the twist swap places and the matrix becomes ``[[R, 0], [[p]x R, R]]``.

    Parameters
    ----------
    p : array_like, shape (3,) or (N, 3)
        Position [m].
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix from the body to the world frame.

    Returns
    -------
    numpy.ndarray, shape (6, 6) or (N, 6, 6)
        ``Ad``. It obeys ``adjoint(*compose(a, b)) = adjoint(a) @ adjoint(b)`` and
        ``adjoint(*invert(a)) = inv(adjoint(a))`` (Sola et al. 2018, eqs. 33-34), and
        ``exp(Ad xi) = X exp(xi) X^-1`` for ``X = (p, R)`` (eq. 20).

    Raises
    ------
    ValueError
        If ``p`` is not a 3-vector, ``R`` is not a 3 x 3 matrix, or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Wrenches ``[f; m]`` are the dual of twists, so a wrench in the body frame is moved to the world frame with
    the inverse transpose, ``adjoint(*invert(p, R)).T`` for one pose and
    ``np.swapaxes(adjoint(*invert(p, R)), -1, -2)`` for a batch (``.T`` would reverse all axes).
    For ``R = I`` the twist matrix is
    `more_transformations.rigid_body.transfer_twist` with ``r_op = -p`` and the wrench matrix is
    `more_transformations.rigid_body.transfer_wrench` with the same ``r_op``.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 175 and Example 6 (p. 7); eqs. 20, 33 and 34.
    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import pose, rotations
    >>> p, R = np.array([1.0, 2.0, 3.0]), rotations.Rz(np.pi / 2)
    >>> Ad = pose.adjoint(p, R)
    >>> Ad.shape, Ad[:3, :3].round(6).tolist() == R.round(6).tolist()
    ((6, 6), True)
    >>> bool(np.allclose(Ad @ pose.adjoint(*pose.invert(p, R)), np.eye(6)))
    True

    A wrench ``[f; m]`` in the body frame is moved to the world frame with the inverse transpose; a unit force
    along the body x axis becomes ``R f`` with the moment ``p x (R f)`` about the world origin:

    >>> wrench_body = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    >>> (pose.adjoint(*pose.invert(p, R)).T @ wrench_body).round(6) + 0.0
    array([ 0.,  1.,  0., -3.,  0.,  1.])
    """
    p = vector_batch(p, 3, "p")
    R = matrix_batch(R, 3, 3, "R")
    p, R = broadcast_batch((p, 1), (R, 2))
    Ad = np.zeros(R.shape[:-2] + (6, 6))
    Ad[..., :3, :3] = R  # (Sola et al. 2018, eq. 175)
    Ad[..., 3:, 3:] = R
    Ad[..., :3, 3:] = _rotations.skew(p) @ R
    return Ad


class Pose:
    """Namespace of the functions of `more_transformations.pose`."""

    compose = staticmethod(compose)
    invert = staticmethod(invert)
    transform_point = staticmethod(transform_point)
    interpolate = staticmethod(interpolate)
    exp = staticmethod(exp)
    log = staticmethod(log)
    to_matrix = staticmethod(to_matrix)
    from_matrix = staticmethod(from_matrix)
    adjoint = staticmethod(adjoint)
