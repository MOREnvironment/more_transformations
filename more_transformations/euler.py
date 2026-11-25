"""ZYX Euler angles, BODY (FRD) and NED.

``phi``, ``theta``, ``psi`` are roll, pitch and yaw of the BODY frame relative
to NED, in radians. ``R_bn`` rotates a BODY vector to NED.

Equations:

* ``R_bn = Rz(psi) Ry(theta) Rx(phi)`` (Fossen 2011, eqs. 2.16, 2.18, p. 22);
  ``R_nb = R_bn^T`` (eq. 2.17, p. 22); ``v_ned = R_bn v_body``, ``v_body =
  R_bn^T v_ned`` (eqs. 2.20, 2.24, p. 24).
* Euler angles from ``R_bn``: ``c = sqrt(R32^2 + R33^2) = cos(theta)``,
  ``theta = atan2(-R31, c)``, ``phi = atan2(R32, R33)``, ``psi = atan2(R21,
  R11)`` (Fossen 2011, Algorithm 2.3, eqs. 2.77-2.80, p. 33). Near
  ``cos(theta) = 0`` the branch ``phi = 0``, ``psi = atan2(-R12, R22)`` is
  used.
* ``T(phi, theta) = [[1, s_phi t_theta, c_phi t_theta], [0, c_phi, -s_phi],
  [0, s_phi / c_theta, c_phi / c_theta]]`` and its inverse (Fossen 2011,
  eq. 2.28, p. 25). ``|cos(theta)|`` is bounded below at 1e-12, so ``T`` is
  finite at ``theta = +-pi/2``.
* ``R_dot = R S(omega)`` (Fossen 2011, Theorem 2.2, eq. 2.33, p. 25); one step
  ``R(t + dt) = R(t) R(omega dt)`` (eq. 2.36, p. 26).
* Derivatives of ``R_bn v``, ``R_bn^T v`` and ``T omega`` with respect to the angles, from
  ``d(R(beta)) = R S(e) d(beta)`` for a rotation about the fixed axis ``e`` (Fossen 2011, eq. 2.33,
  p. 25) and the entries of eq. 2.28; relative velocity ``nu - [R_bn^T v_c; 0]``.
* ``J(eta) = diag(R_bn, T)``, ``eta_dot = J(eta) nu`` (Fossen 2011, eq. 2.40,
  p. 26); ``nu = J^-1(eta) eta_dot`` with ``diag(R_bn^T, T^-1)``.

Every function takes one attitude or a batch: the angles are () or (N,) and
broadcast, a vector or twist has its components on the last axis, (3,) or (N, 3),
(6,) or (N, 6), and a rotation matrix is (3, 3) or (N, 3, 3). The exponential and
logarithm of SO(3) are in `more_transformations.rotations`.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Section 2.2.1, eqs. 2.11-2.40, pp. 21-26;
   section 2.2.4, eqs. 2.77-2.80, p. 33.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations import rotations as _rotations
from more_transformations._shapes import as_float as _as_float, map_scalars, mat_vec, matrix_batch, non_negative_integer, vector_batch
from more_transformations.kernels.euler import (
    Rzyx_entries,
    T_euler_entries,
    T_euler_inv_entries,
    _T_from_trig,
    _T_inv_from_trig,
    _Rzyx_from_trig,
    euler_from_R_entries,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "R_bn",
    "R_nb",
    "R_bn_row3",
    "from_R_bn",
    "body_to_ned",
    "ned_to_body",
    "T_euler",
    "T_euler_inv",
    "J_body_to_eta",
    "J_eta_to_body",
    "eta_dot",
    "nu_from_eta_dot",
    "R_bn_dot",
    "integrate_R_bn",
    "R_bn_jacobian",
    "R_nb_jacobian",
    "T_euler_jacobian",
    "relative_velocity",
]


def _broadcast(*angles: ArrayLike) -> list[NDArray[np.float64]]:
    """The angles as float arrays of one broadcast shape."""
    return list(np.broadcast_arrays(*(_as_float(a) for a in angles)))


def _stack3x3(m: Sequence[Any], shape: Sequence[int]) -> NDArray[np.float64]:
    """Array of shape ``shape + (3, 3)`` from nine row-major entries (arrays of ``shape`` or scalars)."""
    out = np.empty(tuple(shape) + (3, 3))
    for k in range(9):
        out[..., k // 3, k % 3] = m[k]
    return out


def R_bn(phi: ArrayLike, theta: ArrayLike, psi: ArrayLike) -> NDArray[np.float64]:
    """Rotation matrix BODY to NED, ``Rz(psi) Ry(theta) Rx(phi)``.

    Parameters
    ----------
    phi, theta, psi : float or array_like, shape (N,)
        Roll, pitch and yaw [rad]. Scalars give one matrix; arrays are
        broadcast to a common shape ``s``.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3) for scalars, ``s + (3, 3)`` for arrays; ``v_ned = R v_body``.
        The matrix is finite at ``theta = +-pi/2``.

    Raises
    ------
    ValueError
        If the arrays cannot be broadcast together.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.16, 2.18, p. 22.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler
    >>> euler.R_bn(0.0, 0.0, np.pi / 2).round(3) + 0.0
    array([[ 0., -1.,  0.],
           [ 1.,  0.,  0.],
           [ 0.,  0.,  1.]])
    >>> euler.R_bn(np.zeros(5), 0.0, np.linspace(0.0, 1.0, 5)).shape
    (5, 3, 3)
    """
    if np.ndim(phi) == 0 and np.ndim(theta) == 0 and np.ndim(psi) == 0:
        m = Rzyx_entries(  # (Fossen 2011, eq. 2.18, p. 22)
            float(cast("float", phi)), float(cast("float", theta)), float(cast("float", psi))
        )
        return np.array([m[0:3], m[3:6], m[6:9]])
    phi, theta, psi = _broadcast(phi, theta, psi)
    m = _Rzyx_from_trig(np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi))
    return _stack3x3(m, phi.shape)


def R_nb(phi: ArrayLike, theta: ArrayLike, psi: ArrayLike) -> NDArray[np.float64]:
    """Rotation matrix NED to BODY, ``R_bn^T``.

    Parameters
    ----------
    phi, theta, psi : float or array_like, shape (N,)
        Roll, pitch and yaw [rad]; as in `R_bn`.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3) for scalars, ``s + (3, 3)`` for arrays;
        ``v_body = R v_ned``.

    Raises
    ------
    ValueError
        If the arrays cannot be broadcast together.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.17, p. 22.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler
    >>> euler.R_nb(0.0, 0.0, np.pi / 2).round(3) + 0.0
    array([[ 0.,  1.,  0.],
           [-1.,  0.,  0.],
           [ 0.,  0.,  1.]])
    """
    return np.swapaxes(R_bn(phi, theta, psi), -1, -2)  # (Fossen 2011, eq. 2.17, p. 22)


def R_bn_row3(phi: ArrayLike, theta: ArrayLike) -> NDArray[np.float64]:
    """Third row of `R_bn`, ``[-sin(theta), cos(theta) sin(phi), cos(theta) cos(phi)]``.

    It does not depend on ``psi`` and maps a BODY vector to its NED down
    component. It equals row 3 of `R_bn` bit for bit.

    Parameters
    ----------
    phi, theta : float or array_like, shape (N,)
        Roll and pitch [rad]; arrays are broadcast.

    Returns
    -------
    numpy.ndarray
        Shape (3,) for scalars, ``s + (3,)`` for arrays.

    Raises
    ------
    ValueError
        If the arrays cannot be broadcast together.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.18, p. 22.

    Examples
    --------
    >>> from more_transformations import euler
    >>> euler.R_bn_row3(0.0, 0.0) + 0.0
    array([0., 0., 1.])
    """
    if np.ndim(phi) == 0 and np.ndim(theta) == 0:
        return np.array(  # (Fossen 2011, eq. 2.18, p. 22)
            Rzyx_entries(float(cast("float", phi)), float(cast("float", theta)), 0.0)[6:9]
        )
    phi, theta = _broadcast(phi, theta)
    m = _Rzyx_from_trig(np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), 1.0, 0.0)
    return np.stack(np.broadcast_arrays(*m[6:9]), axis=-1)


def from_R_bn(R: ArrayLike) -> tuple[Any, Any, Any]:
    """ZYX Euler angles of a BODY-to-NED rotation matrix.

    Parameters
    ----------
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix BODY to NED, or a stack of them. For a NED-to-BODY matrix pass ``R.T``.

    Returns
    -------
    phi, theta, psi : float or numpy.ndarray, shape (N,)
        Roll, pitch and yaw [rad]; ``phi`` and ``psi`` in (-pi, pi], ``theta``
        in [-pi/2, pi/2]. For ``cos(theta) <= 1.5e-8`` the angles are
        ``phi = 0`` and ``psi = atan2(-R12, R22)``; the rebuilt matrix then
        differs from ``R`` by at most about ``2 cos(theta)`` per entry.

    Raises
    ------
    ValueError
        If ``R`` is not 3 x 3.

    References
    ----------
    .. [1] Fossen (2011), Algorithm 2.3, eqs. 2.77-2.81, p. 33.

    Examples
    --------
    >>> from more_transformations import euler
    >>> R = euler.R_bn(0.3, -0.2, 2.5)
    >>> tuple(round(float(a), 6) for a in euler.from_R_bn(R))
    (0.3, -0.2, 2.5)
    """
    R = matrix_batch(R, 3, 3, "Input")
    return map_scalars(  # one implementation of Algorithm 2.3 (kernels), applied to each matrix
        euler_from_R_entries, R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1], R[..., 2, 0], R[..., 2, 1],
        R[..., 2, 2], n_out=3)


def body_to_ned(v: ArrayLike, phi: ArrayLike, theta: ArrayLike, psi: ArrayLike) -> NDArray[np.float64]:
    """Rotate a vector from BODY to NED.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector in BODY.
    phi, theta, psi : float or array_like, shape (N,)
        Roll, pitch and yaw [rad].

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``R_bn v``, in the unit of ``v``.

    Raises
    ------
    ValueError
        If the shapes do not match for the product.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.20, 2.24, p. 24.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler
    >>> euler.body_to_ned([1.0, 0.0, 0.0], 0.0, 0.0, np.pi / 2).round(3)
    array([0., 1., 0.])
    """
    return mat_vec(R_bn(phi, theta, psi), vector_batch(v, 3, "v"))  # (Fossen 2011, eq. 2.20, p. 24)


def ned_to_body(v: ArrayLike, phi: ArrayLike, theta: ArrayLike, psi: ArrayLike) -> NDArray[np.float64]:
    """Rotate a vector from NED to BODY.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector in NED.
    phi, theta, psi : float or array_like, shape (N,)
        Roll, pitch and yaw [rad].

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``R_bn^T v``, in the unit of ``v``. Gravity in BODY is
        ``ned_to_body([0, 0, g], phi, theta, psi)``.

    Raises
    ------
    ValueError
        If the shapes do not match for the product.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.17, 2.24, pp. 22-24.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler
    >>> euler.ned_to_body([1.0, 0.0, 0.0], 0.0, 0.0, np.pi / 2).round(3)
    array([ 0., -1.,  0.])
    """
    return mat_vec(R_nb(phi, theta, psi), vector_batch(v, 3, "v"))  # (Fossen 2011, eq. 2.24, p. 24)


def T_euler(phi: ArrayLike, theta: ArrayLike) -> NDArray[np.float64]:
    """Matrix ``T`` from the BODY angular velocity to the Euler rates.

    ``[phi_dot, theta_dot, psi_dot] = T(phi, theta) [p, q, r]``. ``|cos(theta)|``
    is bounded below at 1e-12 with its sign kept, so the entries are finite
    (of order 1e12) at ``theta = +-pi/2``.

    Parameters
    ----------
    phi, theta : float or array_like, shape (N,)
        Roll and pitch [rad]; arrays are broadcast to a common shape ``s``.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3) for scalars, ``s + (3, 3)`` for arrays.

    Raises
    ------
    ValueError
        If the arrays cannot be broadcast together.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.28, p. 25.

    Examples
    --------
    >>> from more_transformations import euler
    >>> euler.T_euler(0.0, 0.0) + 0.0
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])
    """
    if np.ndim(phi) == 0 and np.ndim(theta) == 0:
        m = T_euler_entries(float(_as_float(phi)), float(_as_float(theta)))
        return np.array([m[0:3], m[3:6], m[6:9]], dtype=float)
    phi, theta = _broadcast(phi, theta)
    cth = np.cos(theta)
    # the guard of kernels.T_euler_entries, elementwise: |cos theta| >= 1e-12, sign kept, + at 0
    cth_guarded = np.where(np.abs(cth) > 1e-12, cth, np.copysign(1e-12, np.where(cth == 0.0, 1.0, cth)))
    return _stack3x3(_T_from_trig(np.sin(phi), np.cos(phi), np.sin(theta), cth_guarded), phi.shape)


def T_euler_inv(phi: ArrayLike, theta: ArrayLike) -> NDArray[np.float64]:
    """Matrix ``T^-1`` from the Euler rates to the BODY angular velocity.

    ``[p, q, r] = T^-1(phi, theta) [phi_dot, theta_dot, psi_dot]``. It has no
    singularity.

    Parameters
    ----------
    phi, theta : float or array_like, shape (N,)
        Roll and pitch [rad]; arrays are broadcast to a common shape ``s``.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3) for scalars, ``s + (3, 3)`` for arrays.

    Raises
    ------
    ValueError
        If the arrays cannot be broadcast together.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.27-2.28, p. 25.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler
    >>> T = euler.T_euler(0.3, -0.2)
    >>> bool(np.allclose(euler.T_euler_inv(0.3, -0.2) @ T, np.eye(3)))
    True
    """
    if np.ndim(phi) == 0 and np.ndim(theta) == 0:
        m = T_euler_inv_entries(float(_as_float(phi)), float(_as_float(theta)))  # (Fossen 2011, eq. 2.28, p. 25)
        return np.array([m[0:3], m[3:6], m[6:9]], dtype=float)
    phi, theta = _broadcast(phi, theta)
    return _stack3x3(_T_inv_from_trig(np.sin(phi), np.cos(phi), np.sin(theta), np.cos(theta)), phi.shape)


def J_body_to_eta(phi: ArrayLike, theta: ArrayLike, psi: ArrayLike) -> NDArray[np.float64]:
    """6 x 6 kinematic matrix ``J(eta) = diag(R_bn, T)``.

    ``eta_dot = J(eta) nu`` with ``eta = [x, y, z, phi, theta, psi]`` and
    ``nu = [u, v, w, p, q, r]``.

    Parameters
    ----------
    phi, theta, psi : float or array_like, shape (N,)
        Roll, pitch and yaw [rad].

    Returns
    -------
    numpy.ndarray, shape (6, 6) or (N, 6, 6)
        Block-diagonal matrix with `R_bn` and `T_euler`.

    Raises
    ------
    TypeError
        If an angle is not a scalar.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.40, p. 26.

    Examples
    --------
    >>> from more_transformations import euler
    >>> euler.J_body_to_eta(0.0, 0.0, 0.0).shape
    (6, 6)
    """
    Rm = R_bn(phi, theta, psi)
    J = np.zeros(Rm.shape[:-2] + (6, 6), dtype=float)
    J[..., :3, :3] = Rm  # (Fossen 2011, eq. 2.40, p. 26)
    J[..., 3:, 3:] = T_euler(phi, theta)
    return J


def J_eta_to_body(phi: ArrayLike, theta: ArrayLike, psi: ArrayLike) -> NDArray[np.float64]:
    """6 x 6 matrix ``J^-1(eta) = diag(R_bn^T, T^-1)``.

    ``nu = J^-1(eta) eta_dot``.

    Parameters
    ----------
    phi, theta, psi : float or array_like, shape (N,)
        Roll, pitch and yaw [rad].

    Returns
    -------
    numpy.ndarray, shape (6, 6) or (N, 6, 6)
        Block-diagonal matrix with `R_nb` and `T_euler_inv`.

    Raises
    ------
    TypeError
        If an angle is not a scalar.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.40, p. 26, inverse form (eqs. 2.24, 2.27).

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler
    >>> J = euler.J_body_to_eta(0.1, 0.2, 0.3)
    >>> bool(np.allclose(euler.J_eta_to_body(0.1, 0.2, 0.3) @ J, np.eye(6)))
    True
    """
    Rm = R_nb(phi, theta, psi)
    J = np.zeros(Rm.shape[:-2] + (6, 6), dtype=float)
    J[..., :3, :3] = Rm  # (Fossen 2011, eq. 2.40, p. 26)
    J[..., 3:, 3:] = T_euler_inv(phi, theta)
    return J


def eta_dot(eta: ArrayLike, nu: ArrayLike) -> NDArray[np.float64]:
    """Rates of the generalised position from the BODY twist.

    ``eta_dot = J(eta) nu``.

    Parameters
    ----------
    eta : array_like, shape (6,) or (N, 6)
        ``[x, y, z, phi, theta, psi]`` (NED position [m], angles [rad]).
    nu : array_like, shape (6,) or (N, 6)
        BODY twist ``[u, v, w, p, q, r]``.

    Returns
    -------
    numpy.ndarray, shape (6,) or (N, 6)
        ``[x_dot, y_dot, z_dot, phi_dot, theta_dot, psi_dot]``.

    Raises
    ------
    ValueError
        If ``eta`` or ``nu`` does not have six elements.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.40, p. 26.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler
    >>> eta = [0.0, 0.0, 0.0, 0.0, 0.0, np.pi / 2]
    >>> euler.eta_dot(eta, [1.0, 0.0, 0.0, 0.0, 0.0, 0.1]).round(3)
    array([0. , 1. , 0. , 0. , 0. , 0.1])
    """
    eta = vector_batch(eta, 6, "eta")
    nu = vector_batch(nu, 6, "nu")
    return mat_vec(J_body_to_eta(eta[..., 3], eta[..., 4], eta[..., 5]), nu)  # (Fossen 2011, eq. 2.40, p. 26)


def nu_from_eta_dot(eta: ArrayLike, eta_dot: ArrayLike) -> NDArray[np.float64]:
    """BODY twist from the rates of the generalised position.

    ``nu = J^-1(eta) eta_dot``.

    Parameters
    ----------
    eta : array_like, shape (6,) or (N, 6)
        ``[x, y, z, phi, theta, psi]``.
    eta_dot : array_like, shape (6,) or (N, 6)
        ``[x_dot, y_dot, z_dot, phi_dot, theta_dot, psi_dot]`` in NED.

    Returns
    -------
    numpy.ndarray, shape (6,) or (N, 6)
        BODY twist ``[u, v, w, p, q, r]``.

    Raises
    ------
    ValueError
        If ``eta`` or ``eta_dot`` does not have six elements.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.40, p. 26, inverse form (eqs. 2.24, 2.27, pp. 24-25).

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler
    >>> eta = [0.0, 0.0, 0.0, 0.1, 0.2, 0.3]
    >>> nu = [1.0, 0.5, 0.0, 0.1, 0.0, 0.2]
    >>> bool(np.allclose(euler.nu_from_eta_dot(eta, euler.eta_dot(eta, nu)), nu))
    True
    """
    eta = vector_batch(eta, 6, "eta")
    eta_dot = vector_batch(eta_dot, 6, "eta_dot")
    return mat_vec(J_eta_to_body(eta[..., 3], eta[..., 4], eta[..., 5]), eta_dot)  # (Fossen 2011, eqs. 2.24, 2.27, pp. 24-25)


def R_bn_dot(eta: ArrayLike, nu: ArrayLike) -> NDArray[np.float64]:
    """Time derivative of the BODY-to-NED rotation matrix.

    ``R_bn_dot = R_bn S(omega)`` with ``omega`` the BODY angular velocity.

    Parameters
    ----------
    eta : array_like, shape (6,) or (N, 6)
        ``[x, y, z, phi, theta, psi]``; only the angles are used.
    nu : array_like, shape (6,) or (N, 6)
        BODY twist ``[u, v, w, p, q, r]``; only ``[p, q, r]`` is used.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        ``R_bn_dot`` [1/s].

    Raises
    ------
    ValueError
        If ``eta`` or ``nu`` has fewer than six elements.

    References
    ----------
    .. [1] Fossen (2011), Theorem 2.2, eq. 2.33, p. 25.

    Examples
    --------
    >>> from more_transformations import euler
    >>> euler.R_bn_dot([0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1.0]) + 0.0
    array([[ 0., -1.,  0.],
           [ 1.,  0.,  0.],
           [ 0.,  0.,  0.]])
    """
    eta = vector_batch(eta, 6, "eta")
    omega = vector_batch(nu, 6, "nu")[..., 3:6]
    return R_bn(eta[..., 3], eta[..., 4], eta[..., 5]) @ _rotations.skew(omega)  # (Fossen 2011, eq. 2.33, p. 25)


def integrate_R_bn(
    R: ArrayLike,
    nu: ArrayLike,
    dt: ArrayLike,
    *,
    step: Optional[int] = None,
) -> NDArray[np.float64]:
    """One step of the rotation kinematics ``R(t + dt) = R(t) exp(S(omega dt))``.

    The result is re-orthonormalised with `more_transformations.rotations.normalize`.

    Parameters
    ----------
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix BODY to NED at time ``t``.
    nu : array_like, shape (3,), (6,), (N, 3) or (N, 6)
        BODY angular velocity ``[p, q, r]`` [rad/s]; for a twist
        ``[u, v, w, p, q, r]`` of shape (6,) or (N, 6) the last three elements are
        used.
    dt : float or array_like, shape (N,)
        Step [s].
    step : int, optional
        Step counter passed to `more_transformations.rotations.normalize` for the periodic projection.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        Rotation matrix at ``t + dt``.

    Raises
    ------
    ValueError
        If ``nu`` has neither three nor six elements.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.36-2.39, p. 26.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler
    >>> R = euler.integrate_R_bn(np.eye(3), [0.0, 0.0, 1.0], np.pi / 2)
    >>> bool(np.allclose(R, euler.R_bn(0.0, 0.0, np.pi / 2)))
    True
    """
    nu = vector_batch(nu, (3, 6), "nu")
    omega = nu[..., 3:6] if nu.shape[-1] == 6 else nu
    R = matrix_batch(R, 3, 3, "R")
    step = None if step is None else non_negative_integer(step, "step")
    # R(dt) = R_{lambda, dbeta}, dbeta lambda = omega dt (Fossen 2011, eqs. 2.37-2.39, p. 26)
    Rincr = _rotations.from_rotation_vector(omega * _as_float(dt)[..., None])
    R_next = R @ Rincr  # (Fossen 2011, eq. 2.36, p. 26)
    return _rotations.normalize(R_next, step=step)



_E1, _E2, _E3 = np.eye(3)


def R_bn_jacobian(v: ArrayLike, phi: ArrayLike, theta: ArrayLike, psi: ArrayLike) -> NDArray[np.float64]:
    """Jacobian of the rotated vector ``R_bn v`` with respect to the Euler angles.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector in BODY.
    phi, theta, psi : float or array_like, shape (N,)
        Roll, pitch and yaw [rad]; broadcast with ``v``.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        ``d(R_bn v) / d(phi, theta, psi)``: column ``j`` is the derivative with respect to the
        ``j``-th angle, in the unit of ``v`` per radian.

    Raises
    ------
    ValueError
        If ``v`` is not a 3-vector or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    A rotation about the fixed axis ``e`` by the angle ``beta`` has the derivative ``R S(e)`` (Fossen
    2011, Theorem 2.2, eq. 2.33, p. 25, with ``omega = beta_dot e``), and ``S(e)`` commutes with that
    rotation. With ``R_bn = Rz(psi) Ry(theta) Rx(phi)`` the three columns are
    ``Rz Ry (e1 x Rx v)``, ``Rz (e2 x Ry Rx v)`` and ``e3 x (R_bn v)``.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.16, 2.18, p. 22, and Theorem 2.2, eq. 2.33, p. 25.

    Examples
    --------
    >>> from more_transformations import euler
    >>> (euler.R_bn_jacobian([1.0, 0.0, 0.0], 0.0, 0.0, 0.0) + 0.0).tolist()
    [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
    """
    v = vector_batch(v, 3, "v")
    phi, theta, psi = _broadcast(phi, theta, psi)
    Rx, Ry, Rz = _rotations.Rx(phi), _rotations.Ry(theta), _rotations.Rz(psi)
    x = mat_vec(Rx, v)  # Rx v
    y = mat_vec(Ry, x)  # Ry Rx v
    d_phi = mat_vec(Rz, mat_vec(Ry, np.cross(_E1, x)))  # Rz Ry (e1 x Rx v)
    d_theta = mat_vec(Rz, np.cross(_E2, y))  # Rz (e2 x Ry Rx v)
    d_psi = np.cross(_E3, mat_vec(Rz, y))  # e3 x (R_bn v)
    return np.stack([d_phi, d_theta, d_psi], axis=-1)


def R_nb_jacobian(v: ArrayLike, phi: ArrayLike, theta: ArrayLike, psi: ArrayLike) -> NDArray[np.float64]:
    """Jacobian of the rotated vector ``R_bn^T v`` with respect to the Euler angles.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector in NED.
    phi, theta, psi : float or array_like, shape (N,)
        Roll, pitch and yaw [rad]; broadcast with ``v``.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        ``d(R_bn^T v) / d(phi, theta, psi)``: column ``j`` is the derivative with respect to the
        ``j``-th angle.

    Raises
    ------
    ValueError
        If ``v`` is not a 3-vector or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    The transpose of a rotation about the fixed axis ``e`` has the derivative ``-S(e) R^T`` (Fossen 2011,
    Theorem 2.2, eq. 2.33, p. 25, transposed). With ``R_bn^T = Rx^T Ry^T Rz^T`` the columns are
    ``-e1 x (R_bn^T v)``, ``Rx^T (-e2 x Ry^T Rz^T v)`` and ``Rx^T Ry^T (-e3 x Rz^T v)``.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.16, 2.17, p. 22, and Theorem 2.2, eq. 2.33, p. 25.

    Examples
    --------
    >>> from more_transformations import euler
    >>> (euler.R_nb_jacobian([0.0, 1.0, 0.0], 0.0, 0.0, 0.0)[:, 2] + 0.0).tolist()
    [1.0, 0.0, 0.0]
    """
    v = vector_batch(v, 3, "v")
    phi, theta, psi = _broadcast(phi, theta, psi)
    Rxt = np.swapaxes(_rotations.Rx(phi), -1, -2)
    Ryt = np.swapaxes(_rotations.Ry(theta), -1, -2)
    Rzt = np.swapaxes(_rotations.Rz(psi), -1, -2)
    z = mat_vec(Rzt, v)  # Rz^T v
    y = mat_vec(Ryt, z)  # Ry^T Rz^T v
    d_phi = -np.cross(_E1, mat_vec(Rxt, y))  # -e1 x (R_bn^T v)
    d_theta = mat_vec(Rxt, -np.cross(_E2, y))
    d_psi = mat_vec(Rxt, mat_vec(Ryt, -np.cross(_E3, z)))
    return np.stack([d_phi, d_theta, d_psi], axis=-1)


def T_euler_jacobian(omega: ArrayLike, phi: ArrayLike, theta: ArrayLike) -> NDArray[np.float64]:
    """Jacobian of the Euler rates ``T(Theta) omega`` with respect to the Euler angles.

    Parameters
    ----------
    omega : array_like, shape (3,) or (N, 3)
        BODY angular velocity [rad/s].
    phi, theta : float or array_like, shape (N,)
        Roll and pitch [rad]; broadcast with ``omega``.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        ``d(T(Theta) omega) / d(phi, theta, psi)`` [1/s]. The ``psi`` column is zero, since ``T``
        does not depend on the yaw. ``|cos(theta)|`` is bounded below at 1e-12 as in `T_euler`, and inside that
        band the derivative is that of the bounded expression (see Notes).

    Raises
    ------
    ValueError
        If ``omega`` is not a 3-vector or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Differentiating the entries of ``T`` (Fossen 2011, eq. 2.28, p. 25) gives
    ``dT/dphi = [[0, c_phi t, -s_phi t], [0, -s_phi, -c_phi], [0, c_phi / c, -s_phi / c]]`` and
    ``dT/dtheta = [[0, s_phi / c^2, c_phi / c^2], [0, 0, 0], [0, s_phi t / c, c_phi t / c]]`` with
    ``c = cos(theta)`` and ``t = tan(theta)``; the columns are ``dT/dphi omega`` and ``dT/dtheta omega``.

    `T_euler` replaces ``cos(theta)`` by the constant ``k = +-1e-12`` (the sign of the cosine, ``+`` at zero) where
    ``|cos(theta)| <= 1e-12``, so there ``T`` is ``[[1, s_phi s_theta / k, c_phi s_theta / k], [0, c_phi, -s_phi],
    [0, s_phi / k, c_phi / k]]`` and only ``s_theta`` depends on ``theta``. The Jacobian is the derivative of the
    branch ``T_euler`` evaluates: ``dT/dphi`` has the same form with ``c = k``, and
    ``dT/dtheta = [[0, s_phi c_theta / k, c_phi c_theta / k], [0, 0, 0], [0, 0, 0]]`` (the entries ``s_phi / k`` and
    ``c_phi / k`` are constant). Outside the band the formulas above hold.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.28, p. 25.

    Examples
    --------
    >>> from more_transformations import euler
    >>> (euler.T_euler_jacobian([1.0, 2.0, 3.0], 0.0, 0.0) + 0.0).tolist()
    [[0.0, 3.0, 0.0], [-3.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    """
    omega = vector_batch(omega, 3, "omega")
    phi, theta = np.broadcast_arrays(*(_as_float(a) for a in (phi, theta)))
    sp, cp, st = np.sin(phi), np.cos(phi), np.sin(theta)
    c0 = np.cos(theta)
    inside = np.abs(c0) > 1e-12  # outside the guard band: the plain cosine
    c = np.where(inside, c0, np.copysign(1e-12, np.where(c0 == 0.0, 1.0, c0)))  # the guard of T_euler
    t = st / c
    # d/dtheta of tan(theta) = sin(theta) / c and of 1 / c: in the guard band ``c`` is a constant, so the first is
    # cos(theta) / c and the second is zero
    zero = np.zeros(phi.shape)
    dT_phi = np.stack([np.stack([zero, cp * t, -sp * t], -1), np.stack([zero, -sp, -cp], -1), np.stack([zero, cp / c, -sp / c], -1)], -2)
    dT_theta = np.stack(
        [
            np.stack([zero, np.where(inside, sp / c**2, sp * c0 / c), np.where(inside, cp / c**2, cp * c0 / c)], -1),
            np.stack([zero, zero, zero], -1),
            np.stack([zero, np.where(inside, sp * t / c, zero), np.where(inside, cp * t / c, zero)], -1),
        ],
        -2,
    )
    d_phi, d_theta = mat_vec(dT_phi, omega), mat_vec(dT_theta, omega)
    return np.stack([d_phi, d_theta, np.zeros(d_phi.shape)], axis=-1)


def relative_velocity(nu: ArrayLike, v_c: ArrayLike, phi: ArrayLike, theta: ArrayLike, psi: ArrayLike) -> NDArray[np.float64]:
    """Velocity relative to the water: the BODY twist minus the current in BODY.

    Parameters
    ----------
    nu : array_like, shape (6,) or (N, 6)
        BODY twist ``[u, v, w, p, q, r]`` over ground.
    v_c : array_like, shape (3,) or (N, 3)
        Current velocity in NED [m/s].
    phi, theta, psi : float or array_like, shape (N,)
        Roll, pitch and yaw [rad].

    Returns
    -------
    numpy.ndarray, shape (6,) or (N, 6)
        ``nu - [R_bn^T v_c; 0]``: the current is subtracted from the linear part only.

    Raises
    ------
    ValueError
        If ``nu`` does not have six components, ``v_c`` does not have three, or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    The current in BODY is ``nu_c = [R_bn^T v_c; 0]`` and the relative velocity ``nu_r = nu - nu_c``
    (Fossen 2011 and 2021, the current-induced relative velocity, no equation number).

    References
    ----------
    .. [1] Fossen (2021), the relative velocity ``nu_r = nu - nu_c`` (no equation number).

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import euler
    >>> (euler.relative_velocity([1.0, 0.0, 0.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0], 0.0, 0.0, np.pi / 2).round(6) + 0.0).tolist()
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.1]
    """
    nu = vector_batch(nu, 6, "nu")
    v_c = vector_batch(v_c, 3, "v_c")
    current = mat_vec(R_nb(phi, theta, psi), v_c)  # R_bn^T v_c, the current in BODY
    return nu - np.concatenate([current, np.zeros(current.shape)], axis=-1)


class Euler:
    """Namespace of the functions of `more_transformations.euler`."""

    R_bn = staticmethod(R_bn)
    R_nb = staticmethod(R_nb)
    R_bn_row3 = staticmethod(R_bn_row3)
    from_R_bn = staticmethod(from_R_bn)
    body_to_ned = staticmethod(body_to_ned)
    ned_to_body = staticmethod(ned_to_body)
    T_euler = staticmethod(T_euler)
    T_euler_inv = staticmethod(T_euler_inv)
    J_body_to_eta = staticmethod(J_body_to_eta)
    J_eta_to_body = staticmethod(J_eta_to_body)
    eta_dot = staticmethod(eta_dot)
    nu_from_eta_dot = staticmethod(nu_from_eta_dot)
    R_bn_dot = staticmethod(R_bn_dot)
    integrate_R_bn = staticmethod(integrate_R_bn)
    R_bn_jacobian = staticmethod(R_bn_jacobian)
    R_nb_jacobian = staticmethod(R_nb_jacobian)
    T_euler_jacobian = staticmethod(T_euler_jacobian)
    relative_velocity = staticmethod(relative_velocity)
