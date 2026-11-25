"""Unit quaternions ``q = (w, x, y, z)``, scalar first, BODY and NED.

The quaternion ``q = [eta, eps]`` of the rotation BODY to NED has the scalar
part ``eta`` and the vector part ``eps``. Rotation matrices are BODY to NED.

Equations:

* ``eta = cos(beta/2)``, ``eps = lambda sin(beta/2)``, ``q^T q = 1`` (Fossen
  2011, eqs. 2.51-2.55, p. 28); normalisation ``q / |q|`` (Fossen 2011,
  Algorithm 2.1, step 3, p. 31).
* ``R(q) = I + 2 eta S(eps) + 2 S(eps)^2`` (Fossen 2011, eq. 2.56, p. 28),
  written out in eq. 2.58, p. 29; ``v_ned = R(q) v_body`` (eq. 2.57, p. 28).
* ``q`` from ``R``: Shepperd's extraction (Fossen 2011, Algorithm 2.2, p. 32),
  canonical form ``eta >= 0``.
* ``q_dot = T(q) omega``, ``T(q) = 1/2 [-eps^T; eta I + S(eps)]`` (Fossen 2011,
  eqs. 2.62-2.63, p. 29, and 2.68, p. 30); ``J(q) = diag(R(q), T(q))`` (eq.
  2.69, p. 30).
* Euler step ``q + h T(q) omega`` and normalisation (Fossen 2011, Algorithm
  2.1, eq. 2.71, p. 31); feedback ``q_dot = T(q) omega + gamma/2 (1 - q^T q) q``
  (eq. 2.73, p. 31).
* Product ``q1 x q2 = [eta1 eta2 - eps1^T eps2; eta1 eps2 + eta2 eps1 +
  S(eps1) eps2]`` (Fossen 2011, eq. 11.278, p. 338); conjugate ``[eta, -eps]``.
* Rotation vector and Gibbs vector: Sola (2017), eqs. 101, 105-106, pp. 22-23.
* Error quaternion ``q_ref* x q`` and its angle ``2 atan2(|v|, |w|)``: Sola (2017), eqs.
  124-125, 104-105; ``q_dot = 1/2 Omega(omega) q`` with the matrix ``Omega`` of eq. 199.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Eqs. 2.51-2.73 and Algorithms 2.1-2.2,
   pp. 28-32; eq. 11.278, p. 338.
.. [2] Sola, J. (2017). Quaternion kinematics for the error-state Kalman
   filter. arXiv:1711.02508. Eqs. 101, 105-106, pp. 22-23.
"""

from __future__ import annotations

from typing import Any, Optional, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations import rotations as _rotations
from more_transformations._shapes import as_float as _as_float, finite_scalar, map_scalars, mat_vec, matrix_batch, vector as _vector, vector_batch
from more_transformations.kernels.euler import euler_from_R_entries

__all__ = [
    "normalize",
    "conjugate",
    "multiply",
    "between_vectors",
    "R_bn",
    "R_nb",
    "from_R_bn",
    "from_euler",
    "to_euler",
    "body_to_ned",
    "ned_to_body",
    "T_quat",
    "q_dot",
    "integrate",
    "from_rotation_vector",
    "to_rotation_vector",
    "from_double_gibbs",
    "to_double_gibbs",
    "slerp",
    "mean",
    "J_body_to_eta",
    "J_eta_to_body",
    "eta_dot",
    "nu_from_eta_dot",
    "normalization_feedback",
    "to_xyzw",
    "from_xyzw",
    "angle_between",
    "error",
    "omega_matrix",
]


def normalize(q: ArrayLike) -> NDArray[np.float64]:
    """Normalise a quaternion to unit length.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``.

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        ``q / |q|``.

    Raises
    ------
    ValueError
        If ``|q| < 1e-15``.

    References
    ----------
    .. [1] Fossen (2011), Algorithm 2.1, step 3, p. 31.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.normalize([2.0, 0.0, 0.0, 0.0])
    array([1., 0., 0., 0.])
    """
    q = vector_batch(q, 4, "q")
    n = np.linalg.norm(q, axis=-1)
    if np.any(n < 1e-15):
        raise ValueError("Zero-norm quaternion.")
    return np.asarray(q / n[..., None])  # (Fossen 2011, Algorithm 2.1, step 3, p. 31)


def conjugate(q: ArrayLike) -> NDArray[np.float64]:
    """Quaternion conjugate ``q* = [eta, -eps]``.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``.

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        The conjugate; for a unit quaternion, the inverse rotation.

    Raises
    ------
    IndexError
        If ``q`` has fewer than four elements.

    References
    ----------
    .. [1] Fossen (2011), p. 338.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.conjugate([1.0, 2.0, 3.0, 4.0])
    array([ 1., -2., -3., -4.])
    """
    q = vector_batch(q, 4, "q")
    return np.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def multiply(q1: ArrayLike, q2: ArrayLike) -> NDArray[np.float64]:
    """Hamilton product ``q1 x q2``.

    Parameters
    ----------
    q1, q2 : array_like, shape (4,) or (N, 4)
        Quaternions ``(w, x, y, z)``.

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        ``[eta1 eta2 - eps1.eps2, eta1 eps2 + eta2 eps1 + eps1 x eps2]``.

    Raises
    ------
    IndexError
        If an input has fewer than four elements.

    References
    ----------
    .. [1] Fossen (2011), eq. 11.278, p. 338.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.multiply([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])
    array([0., 0., 0., 1.])
    """
    q1 = vector_batch(q1, 4, "q1")
    q2 = vector_batch(q2, 4, "q2")

    eta1, eps1 = q1[..., 0], q1[..., 1:]
    eta2, eps2 = q2[..., 0], q2[..., 1:]

    S1 = _rotations.skew(eps1)  # S(eps1), the cross-product operator (Fossen 2011, eq. 2.10, p. 20)

    eta = eta1 * eta2 - (eps1 * eps2).sum(axis=-1)  # (Fossen 2011, eq. 11.278, p. 338)
    eps = eta1[..., None] * eps2 + eta2[..., None] * eps1 + mat_vec(S1, eps2)  # (Fossen 2011, eq. 11.278, p. 338)

    return np.concatenate([eta[..., None], eps], axis=-1)


def between_vectors(a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Shortest-arc unit quaternion that rotates vector ``a`` onto vector ``b``.

    ``R(q) a/|a| = b/|b|`` with the smallest rotation angle. The half-way
    construction ``q ~ [1 + a.b, a x b]`` (unit vectors) is used; for
    (nearly) antiparallel inputs the half-turn axis is chosen orthogonal to
    ``a`` deterministically.

    Parameters
    ----------
    a, b : array_like, shape (3,) or (N, 3)
        Non-zero vectors; they need not have unit length.

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        Unit quaternion ``(w, x, y, z)`` with ``w >= 0``.

    Raises
    ------
    ValueError
        If a vector is zero or an input is not a 3-vector.

    Notes
    -----
    With ``a.b = cos(beta)`` and ``a x b = lambda sin(beta)``, the vector
    ``[1 + a.b, a x b]`` equals ``2 cos(beta/2) [cos(beta/2), lambda
    sin(beta/2)]``, the quaternion of Fossen (2011), eqs. 2.51-2.52, p. 28,
    up to a positive scale.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.51-2.52, p. 28.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.between_vectors([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).round(3)
    array([0.707, 0.   , 0.   , 0.707])
    """
    a = vector_batch(a, 3, "a")
    b = vector_batch(b, 3, "b")
    a, b = cast("list[NDArray[np.float64]]", np.broadcast_arrays(a, b))
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    if np.any(na < 1e-15) or np.any(nb < 1e-15):
        raise ValueError("between_vectors requires non-zero vectors")
    a, b = cast(
        "tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]]", (a / na[..., None], b / nb[..., None])
    )

    d = (a * b).sum(axis=-1)
    anti = 1.0 + d < 1e-14
    out = np.empty(a.shape[:-1] + (4,))

    # antiparallel: half turn about any axis orthogonal to a
    aa = a[anti]
    axis = np.cross(aa, np.array([1.0, 0.0, 0.0]))
    other = np.linalg.norm(axis, axis=-1) < 1e-6
    axis[other] = np.cross(aa[other], np.array([0.0, 1.0, 0.0]))
    axis /= np.linalg.norm(axis, axis=-1)[..., None]
    out[anti] = np.concatenate([np.zeros(axis.shape[:-1] + (1,)), axis], axis=-1)

    g = ~anti
    q = np.concatenate([(1.0 + d[g])[..., None], np.cross(a[g], b[g])], axis=-1)
    out[g] = q / np.linalg.norm(q, axis=-1)[..., None]  # unit length (Fossen 2011, eq. 2.55, p. 28)
    return out


def R_bn(q: ArrayLike) -> NDArray[np.float64]:
    """BODY-to-NED rotation matrix of a quaternion.

    ``R(q) = I + 2 eta S(eps) + 2 S(eps)^2``. The input is normalised first.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        Rotation matrix with ``v_ned = R v_body``.

    Raises
    ------
    ValueError
        If ``|q| < 1e-15``.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.56, p. 28; written out in eq. 2.58, p. 29.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import quaternion
    >>> q = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
    >>> quaternion.R_bn(q).round(3)
    array([[ 0., -1.,  0.],
           [ 1.,  0.,  0.],
           [ 0.,  0.,  1.]])
    """
    q = normalize(q)
    eta, eps = q[..., 0], q[..., 1:]
    S = _rotations.skew(eps)
    return np.asarray(np.eye(3) + (2 * eta)[..., None, None] * S + 2 * (S @ S))  # (Fossen 2011, eq. 2.56, p. 28)


def _R_bn_explicit(q: ArrayLike) -> NDArray[np.float64]:
    """``R(q)`` from the written-out form (Fossen 2011, eq. 2.58, p. 29)."""
    q = _vector(q, 4, "q")
    q = q / np.linalg.norm(q)  # (Fossen 2011, Algorithm 2.1, step 3, p. 31)

    eta, e1, e2, e3 = q

    return np.array([  # (Fossen 2011, eq. 2.58, p. 29)
        [1 - 2 * (e2**2 + e3**2), 2 * (e1 * e2 - eta * e3), 2 * (e1 * e3 + eta * e2)],
        [2 * (e1 * e2 + eta * e3), 1 - 2 * (e1**2 + e3**2), 2 * (e2 * e3 - eta * e1)],
        [2 * (e1 * e3 - eta * e2), 2 * (e2 * e3 + eta * e1), 1 - 2 * (e1**2 + e2**2)],
    ], dtype=float)


def R_nb(q: ArrayLike) -> NDArray[np.float64]:
    """NED-to-BODY rotation matrix of a quaternion, ``R(q)^T``.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        Rotation matrix with ``v_body = R v_ned``.

    Raises
    ------
    ValueError
        If ``|q| < 1e-15``.

    References
    ----------
    .. [1] Fossen (2011), Property 2.1, p. 20, and p. 29.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import quaternion
    >>> q = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
    >>> quaternion.R_nb(q).round(3)
    array([[ 0.,  1.,  0.],
           [-1.,  0.,  0.],
           [ 0.,  0.,  1.]])
    """
    return np.swapaxes(R_bn(q), -1, -2)  # R^-1 = R^T (Fossen 2011, Property 2.1, p. 20)


def from_R_bn(R: ArrayLike) -> NDArray[np.float64]:
    """Unit quaternion of a BODY-to-NED rotation matrix.

    Shepperd's singularity-free method: the best-conditioned of four
    equivalent extractions is selected from the largest of
    ``{tr R, R11, R22, R33}``. Since ``q`` and ``-q`` give the same rotation,
    the canonical form ``w >= 0`` is returned.

    Parameters
    ----------
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix BODY to NED.

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        Unit quaternion ``(w, x, y, z)``.

    Raises
    ------
    ValueError
        If ``R`` is not 3 x 3.

    References
    ----------
    .. [1] Fossen (2011), Algorithm 2.2, p. 32.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import quaternion
    >>> q = quaternion.from_rotation_vector([0.0, 0.0, 0.5])
    >>> bool(np.allclose(quaternion.from_R_bn(quaternion.R_bn(q)), q))
    True
    """
    R = matrix_batch(R, 3, 3, "Input")
    lead = R.shape[:-2]
    R = R.reshape((-1, 3, 3))
    count = len(R)
    R00, R11, R22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]

    # Algorithm 2.2: s = 2 p_i with p_i = sqrt(1 + 2 R_ii - R44) (step 4, positive sign),
    # the other p_j from step 5, q = p / 2 (step 6)
    tr = R00 + R11 + R22  # R44 = tr R (step 2)

    i4 = tr > np.maximum(np.maximum(R00, R11), R22)  # i = 4 (step 3)
    i1 = ~i4 & (R00 >= R11) & (R00 >= R22)  # i = 1
    i2 = ~i4 & ~i1 & (R11 >= R22)  # i = 2
    i3 = ~(i4 | i1 | i2)  # i = 3
    q = np.empty((count, 4))

    m = R[i4]
    s = 2.0 * np.sqrt(1.0 + tr[i4])
    q[i4] = np.stack([0.25 * s, (m[:, 2, 1] - m[:, 1, 2]) / s, (m[:, 0, 2] - m[:, 2, 0]) / s,
                      (m[:, 1, 0] - m[:, 0, 1]) / s], axis=-1)
    m = R[i1]
    s = 2.0 * np.sqrt(1.0 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2])
    q[i1] = np.stack([(m[:, 2, 1] - m[:, 1, 2]) / s, 0.25 * s, (m[:, 0, 1] + m[:, 1, 0]) / s,
                      (m[:, 0, 2] + m[:, 2, 0]) / s], axis=-1)
    m = R[i2]
    s = 2.0 * np.sqrt(1.0 + m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2])
    q[i2] = np.stack([(m[:, 0, 2] - m[:, 2, 0]) / s, (m[:, 0, 1] + m[:, 1, 0]) / s, 0.25 * s,
                      (m[:, 1, 2] + m[:, 2, 1]) / s], axis=-1)
    m = R[i3]
    s = 2.0 * np.sqrt(1.0 + m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1])
    q[i3] = np.stack([(m[:, 1, 0] - m[:, 0, 1]) / s, (m[:, 0, 2] + m[:, 2, 0]) / s, (m[:, 1, 2] + m[:, 2, 1]) / s,
                      0.25 * s], axis=-1)

    # Not part of Algorithm 2.2 (exact for R in SO(3)): a guard against round-off in R
    q = q / np.linalg.norm(q, axis=-1)[:, None]
    q = np.where(q[:, :1] < 0.0, -q, q)  # either sign of p_i is allowed (step 4); eta >= 0 is chosen
    return np.asarray(q.reshape(lead + (4,)))


def from_euler(phi: ArrayLike, theta: ArrayLike, psi: ArrayLike) -> NDArray[np.float64]:
    """Unit quaternion of ZYX Euler angles.

    Half-angle products; the result is normalised against round-off.

    Parameters
    ----------
    phi, theta, psi : float or array_like, shape (N,)
        Roll, pitch and yaw [rad].

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        Unit quaternion ``(w, x, y, z)`` of the rotation BODY to NED.

    Raises
    ------
    TypeError
        If an angle is not a scalar.

    Notes
    -----
    With ``c`` and ``s`` the cosine and sine of the half angles,

    ``eta  = c_phi c_th c_psi + s_phi s_th s_psi``,
    ``eps1 = s_phi c_th c_psi - c_phi s_th s_psi``,
    ``eps2 = c_phi s_th c_psi + s_phi c_th s_psi``,
    ``eps3 = c_phi c_th s_psi - s_phi s_th c_psi``.

    This is the quaternion that Shepperd's extraction gives from the
    rotation of Fossen (2011), eq. 2.18, p. 22 (Algorithm 2.2, p. 32).

    References
    ----------
    .. [1] Fossen (2011), eq. 2.18, p. 22; Algorithm 2.2, p. 32.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import quaternion
    >>> quaternion.from_euler(0.0, 0.0, np.pi / 2).round(3)
    array([0.707, 0.   , 0.   , 0.707])
    """
    phi, theta, psi = np.broadcast_arrays(*(_as_float(a) for a in (phi, theta, psi)))
    cphi, sphi = np.cos(phi / 2), np.sin(phi / 2)
    cth, sth = np.cos(theta / 2), np.sin(theta / 2)
    cpsi, spsi = np.cos(psi / 2), np.sin(psi / 2)

    eta = cphi * cth * cpsi + sphi * sth * spsi
    eps1 = sphi * cth * cpsi - cphi * sth * spsi
    eps2 = cphi * sth * cpsi + sphi * cth * spsi
    eps3 = cphi * cth * spsi - sphi * sth * cpsi

    q = np.stack([eta, eps1, eps2, eps3], axis=-1)
    return np.asarray(q / np.linalg.norm(q, axis=-1)[..., None])  # unit length (Fossen 2011, eq. 2.55, p. 28)


def to_euler(q: ArrayLike) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64], float | NDArray[np.float64]]:
    """ZYX Euler angles of a unit quaternion.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``; it is normalised first.

    Returns
    -------
    phi, theta, psi : float or numpy.ndarray, shape (N,)
        Roll, pitch and yaw [rad]; ``phi`` and ``psi`` in (-pi, pi].
        Near ``theta = +-90 deg`` (``cos(theta) <= 1.5e-8``) ``phi = 0`` and
        ``psi`` takes the whole rotation; the recovered rotation then differs
        from ``R(q)`` by at most about ``2 cos(theta)`` per entry.

    Raises
    ------
    ValueError
        If ``|q| < 1e-15``.

    Notes
    -----
    The entries of ``R(q)`` (Fossen 2011, eq. 2.58, p. 29) go to the Euler
    extraction of `more_transformations.euler.from_R_bn` (Algorithm 2.3,
    eqs. 2.77-2.81, p. 33).

    References
    ----------
    .. [1] Fossen (2011), eq. 2.58, p. 29; Algorithm 2.3, eqs. 2.77-2.81, p. 33.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> q = quaternion.from_euler(0.3, -0.2, 2.5)
    >>> tuple(round(float(a), 6) for a in quaternion.to_euler(q))
    (0.3, -0.2, 2.5)
    """
    q = normalize(q)
    eta, e1, e2, e3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    return map_scalars(  # one implementation of Algorithm 2.3 (kernels), applied to each quaternion
        euler_from_R_entries,
        1 - 2 * (e2**2 + e3**2), 2 * (e1 * e2 - eta * e3),  # R11, R12
        2 * (e1 * e2 + eta * e3), 1 - 2 * (e1**2 + e3**2),  # R21, R22
        2 * (e1 * e3 - eta * e2), 2 * (e2 * e3 + eta * e1), 1 - 2 * (e1**2 + e2**2),  # R31, R32, R33
        n_out=3,
    )


def body_to_ned(v: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """Rotate a vector from BODY to NED with a quaternion.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector in BODY.
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)`` of the rotation BODY to NED.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``R(q) v``.

    Raises
    ------
    ValueError
        If ``|q| < 1e-15``.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.57, p. 28.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import quaternion
    >>> q = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
    >>> quaternion.body_to_ned([1.0, 0.0, 0.0], q).round(3)
    array([0., 1., 0.])
    """
    v = vector_batch(v, 3, "v")
    return mat_vec(R_bn(q), v)  # (Fossen 2011, eq. 2.57, p. 28)


def ned_to_body(v: ArrayLike, q: ArrayLike) -> NDArray[np.float64]:
    """Rotate a vector from NED to BODY with a quaternion.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector in NED.
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)`` of the rotation BODY to NED.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``R(q)^T v``.

    Raises
    ------
    ValueError
        If ``|q| < 1e-15``.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.57, p. 28, with Property 2.1, p. 20.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import quaternion
    >>> q = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
    >>> quaternion.ned_to_body([1.0, 0.0, 0.0], q).round(3)
    array([ 0., -1.,  0.])
    """
    v = vector_batch(v, 3, "v")
    return mat_vec(R_nb(q), v)  # (Fossen 2011, eq. 2.57, p. 28; inverse by Property 2.1, p. 20)


def T_quat(q: ArrayLike) -> NDArray[np.float64]:
    """Matrix ``T(q)`` of the quaternion kinematics ``q_dot = T(q) omega``.

    ``T(q) = 1/2 [-eps^T; eta I + S(eps)]``.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``.

    Returns
    -------
    numpy.ndarray, shape (4, 3) or (N, 4, 3)
        The matrix; ``omega`` is the BODY angular velocity.

    Raises
    ------
    IndexError
        If ``q`` has fewer than four elements.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.63, p. 29, and eq. 2.68, p. 30.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.T_quat([1.0, 0.0, 0.0, 0.0]) + 0.0
    array([[0. , 0. , 0. ],
           [0.5, 0. , 0. ],
           [0. , 0.5, 0. ],
           [0. , 0. , 0.5]])
    """
    q = vector_batch(q, 4, "q")
    eta, eps = q[..., 0], q[..., 1:]
    T = np.empty(q.shape[:-1] + (4, 3))
    T[..., 0, :] = -eps
    T[..., 1:, :] = eta[..., None, None] * np.eye(3) + _rotations.skew(eps)
    return np.asarray(0.5 * T)  # (Fossen 2011, eq. 2.68, p. 30)


def q_dot(q: ArrayLike, omega: ArrayLike) -> NDArray[np.float64]:
    """Quaternion derivative ``q_dot = T(q) omega``.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``.
    omega : array_like, shape (3,) or (N, 3)
        BODY angular velocity [rad/s].

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        ``q_dot`` [1/s].

    Raises
    ------
    ValueError
        If ``omega`` is not a 3-vector.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.62, p. 29.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.q_dot([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0])
    array([0., 0., 0., 1.])
    """
    return mat_vec(T_quat(q), vector_batch(omega, 3, "omega"))  # (Fossen 2011, eq. 2.62, p. 29)


def integrate(q: ArrayLike, omega: ArrayLike, dt: ArrayLike) -> NDArray[np.float64]:
    """One explicit Euler step of the quaternion kinematics, normalised.

    ``q[k+1] = q[k] + dt T(q[k]) omega[k]``, then ``q[k+1] / |q[k+1]|``.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``.
    omega : array_like, shape (3,) or (N, 3)
        BODY angular velocity [rad/s].
    dt : float or array_like, shape (N,)
        Step [s].

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        Unit quaternion after the step.

    Raises
    ------
    ValueError
        If the updated quaternion has a norm below 1e-15.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.71 and Algorithm 2.1, step 3, p. 31.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.integrate([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.01).round(6)
    array([0.999988, 0.      , 0.      , 0.005   ])
    """
    q = vector_batch(q, 4, "q")
    dq = q_dot(q, omega)
    q_next = q + _as_float(dt)[..., None] * dq  # (Fossen 2011, eq. 2.71, p. 31)
    return normalize(q_next)


def from_rotation_vector(phi: ArrayLike) -> NDArray[np.float64]:
    """Unit quaternion of a rotation vector (the exponential map).

    ``q = [cos(|phi|/2), sin(|phi|/2) phi/|phi|]``, exactly unit length. The
    limit ``phi -> 0`` is ``[1, phi/2]``. With ``q_true = q x Exp(dtheta)``,
    ``dtheta`` is the rotation of the body frame.

    Parameters
    ----------
    phi : array_like, shape (3,) or (N, 3)
        Rotation vector [rad].

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``.

    Raises
    ------
    ValueError
        If ``phi`` is not a 3-vector.

    References
    ----------
    .. [1] Sola (2017), eq. 101, p. 22.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import quaternion
    >>> quaternion.from_rotation_vector([0.0, 0.0, np.pi]).round(3)
    array([0., 0., 0., 1.])
    """
    phi = vector_batch(phi, 3, "phi")
    half = 0.5 * np.linalg.norm(phi, axis=-1)
    # (Sola 2017, eq. 101, p. 22)
    return np.concatenate([np.cos(half)[..., None], (0.5 * np.sinc(half / np.pi))[..., None] * phi], axis=-1)


def to_rotation_vector(q: ArrayLike) -> NDArray[np.float64]:
    """Rotation vector of a quaternion, the inverse of `from_rotation_vector`.

    ``q`` and ``-q`` give the same vector, with ``|phi| <= pi``.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``; it is normalised first.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        Rotation vector [rad].

    Raises
    ------
    ValueError
        If ``|q| < 1e-15``.

    Notes
    -----
    ``phi = 2 atan2(|eps|, eta) eps/|eps|`` for ``eta >= 0``, and
    ``phi ~ 2 eps/eta (1 - |eps|^2 / (3 eta^2))`` for ``|eps| < 1e-8``.

    References
    ----------
    .. [1] Sola (2017), eqs. 105a-b and 106, p. 23.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> q = quaternion.from_rotation_vector([0.1, -0.2, 0.3])
    >>> quaternion.to_rotation_vector(q).round(6)
    array([ 0.1, -0.2,  0.3])
    """
    q = normalize(q)
    q = np.where(q[..., :1] < 0.0, -q, q)  # the shorter of the two rotations (angle <= pi)
    q0, v = q[..., 0], q[..., 1:]
    n = np.linalg.norm(v, axis=-1)
    small = n < 1e-8
    q0s = np.where(small, q0, 1.0)  # harmless values where the other branch is used
    ns = np.where(small, 1.0, n)
    series = 2.0 * v / q0s[..., None] * (1.0 - n * n / (3.0 * q0s**2))[..., None]  # (Sola 2017, eq. 106, p. 23)
    full = 2.0 * np.arctan2(n, q0)[..., None] * v / ns[..., None]  # (Sola 2017, eq. 105a-b, p. 23)
    return np.asarray(np.where(small[..., None], series, full))


def from_double_gibbs(a: ArrayLike) -> NDArray[np.float64]:
    """Unit quaternion of a double Gibbs vector.

    ``a = 2 tan(phi/2) u`` (``u`` the axis, ``phi`` the angle) gives
    ``q = [2, a] / sqrt(4 + a^T a)``.

    Parameters
    ----------
    a : array_like, shape (3,) or (N, 3)
        Double Gibbs vector.

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``.

    Raises
    ------
    ValueError
        If ``a`` is not a 3-vector.

    Notes
    -----
    The Gibbs (Rodrigues) vector ``g = tan(phi/2) u`` is the vector part of
    ``Exp(phi u)`` divided by its scalar part (Sola 2017, eq. 101, p. 22), so
    ``q`` is proportional to ``[1, g] = [1, a/2]``. It differs from
    ``from_rotation_vector(a)`` by the cube of the angle:
    ``phi = 2 atan(|a|/2) = |a| - |a|^3/12 + ...``.

    References
    ----------
    .. [1] Sola, J. (2017), eq. 101, p. 22.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.from_double_gibbs([0.0, 0.0, 0.0])
    array([1., 0., 0., 0.])
    """
    a = vector_batch(a, 3, "a")
    return np.concatenate([np.full(a.shape[:-1] + (1,), 2.0), a], axis=-1) / np.sqrt(4.0 + (a * a).sum(axis=-1))[..., None]


def slerp(q1: ArrayLike, q2: ArrayLike, t: ArrayLike) -> NDArray[np.float64]:
    """Spherical linear interpolation along the shorter arc, exact for every real ``t``.

    ``slerp(q1, q2, t) = q1 (q1* x q2)^t`` (Shoemake 1985, sec. 3.3, p. 248). The sign of ``q2``
    is flipped when ``q1 . q2 < 0``, so the relative rotation turns by at most half a turn.

    Parameters
    ----------
    q1, q2 : array_like, shape (4,) or (N, 4)
        Quaternions ``(w, x, y, z)``; they are normalised first.
    t : float or array_like, shape (N,)
        Interpolation parameter; 0 gives ``q1``, 1 gives ``q2``. A value
        outside [0, 1] extrapolates along the same geodesic, for any real value.

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        One quaternion for each broadcast pair of ``q1``, ``q2`` and ``t``.

    Raises
    ------
    ValueError
        If an input quaternion does not have four elements or has a norm below 1e-15.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    With the relative quaternion ``r = q1* x q2 = (w, v)``, ``w >= 0``, and its half angle
    ``phi = atan2(|v|, w)``, the power is ``r^t = (cos t phi, v sin(t phi) / |v|)``. Since
    ``|v| = sin phi`` for a unit ``r``, ``sin(t phi) / |v| = t sinc(t phi) / sinc(phi)`` with
    ``sinc(x) = sin(x) / x``, which stays finite and exact as ``phi -> 0`` (the identity rotation,
    ``r^t = (1, 0)``); this is the evaluation used, with no switch to linear interpolation. The
    form of the power is the group identity of Shoemake (1985); its stable evaluation by ``sinc``
    is the library's own rewrite.

    References
    ----------
    .. [1] Shoemake, K. (1985). Animating rotation with quaternion curves. *SIGGRAPH Computer
       Graphics*, 19(3), 245-254, sec. 3.3, p. 248.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> q0 = [1.0, 0.0, 0.0, 0.0]
    >>> q1 = quaternion.from_rotation_vector([0.0, 0.0, 1.0])
    >>> quaternion.slerp(q0, q1, 0.5).round(6)
    array([0.968912, 0.      , 0.      , 0.247404])
    """
    q1 = normalize(q1)
    q2 = normalize(q2)
    t = _as_float(t)

    r = multiply(conjugate(q1), q2)  # relative rotation r = q1* x q2 (Shoemake 1985, sec. 3.3, p. 248)
    r = np.where(r[..., :1] < 0.0, -r, r)  # q and -q are the same rotation: take the shorter arc
    w, v = r[..., 0], r[..., 1:]
    phi = np.arctan2(np.linalg.norm(v, axis=-1), w)  # half angle of r, in [0, pi/2]

    # r^t = (cos t phi, v sin(t phi) / |v|), with |v| = sin phi (see Notes); np.sinc(x / pi) = sin(x) / x
    scale = t * np.sinc(t * phi / np.pi) / np.sinc(phi / np.pi)
    r_t = np.concatenate([np.cos(t * phi)[..., None], scale[..., None] * v], axis=-1)

    w0, x0, y0, z0 = (q1[..., k] for k in range(4))
    left = np.stack([  # left multiplication by q1, q1 x r_t (Fossen 2011, eq. 11.278, p. 338)
        np.stack([w0, -x0, -y0, -z0], axis=-1),
        np.stack([x0, w0, -z0, y0], axis=-1),
        np.stack([y0, z0, w0, -x0], axis=-1),
        np.stack([z0, -y0, x0, w0], axis=-1),
    ], axis=-2)
    return mat_vec(left, r_t)


def mean(qs: ArrayLike, weights: Optional[ArrayLike] = None) -> NDArray[np.float64]:
    """Weighted average rotation of unit quaternions.

    The principal eigenvector of ``M = sum_i w_i q_i q_i^T`` (Markley's
    method), insensitive to the sign ambiguity ``q <-> -q``. One mean per
    call: the N quaternions are the samples of that problem.

    Parameters
    ----------
    qs : array_like, shape (N, 4)
        Quaternions ``(w, x, y, z)``, ``N >= 1``.
    weights : array_like, shape (N,), optional
        Non-negative weights; equal by default.

    Returns
    -------
    numpy.ndarray, shape (4,)
        Average unit quaternion, canonical form ``w >= 0``.

    Raises
    ------
    ValueError
        If ``qs`` is not (N, 4) with ``N >= 1``, a weight is negative, or the
        weights do not have N elements.

    References
    ----------
    .. [1] Markley, F. L., Cheng, Y., Crassidis, J. L., Oshman, Y. (2007).
       Averaging quaternions. *Journal of Guidance, Control, and Dynamics*,
       30(4):1193-1197.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> qs = [quaternion.from_rotation_vector([0.0, 0.0, a]) for a in (0.1, 0.3)]
    >>> quaternion.mean(qs).round(6)[[0, 3]]
    array([0.995004, 0.099833])
    """
    qs = _as_float(qs)
    if qs.ndim != 2 or qs.shape[1] != 4 or qs.shape[0] < 1:
        raise ValueError(f"qs must be an (N, 4) array with N >= 1, got {qs.shape}")
    if weights is None:
        w = np.ones(qs.shape[0])
    else:
        w = _as_float(weights).reshape(qs.shape[0])
        if np.any(w < 0):
            raise ValueError("weights must be non-negative")

    qn = qs / np.linalg.norm(qs, axis=1, keepdims=True)  # unit inputs (Fossen 2011, eq. 2.55, p. 28)
    M = (qn * w[:, None]).T @ qn  # accumulator M = sum w_i q_i q_i^T
    _, vecs = np.linalg.eigh(M)
    q = vecs[:, -1]
    q = q / np.linalg.norm(q)
    if q[0] < 0.0:  # q and -q are the same rotation: eta >= 0
        q = -q
    return q


def _quaternion_of(eta: ArrayLike) -> NDArray[np.float64]:
    """The quaternion of a pose ``(x, y, z, w, x, y, z)`` or of a bare ``(w, x, y, z)``."""
    eta = vector_batch(eta, (7, 4), "eta")  # (x, y, z, w, x, y, z) or (w, x, y, z)
    return eta[..., 3:7] if eta.shape[-1] == 7 else eta


def J_body_to_eta(q: ArrayLike) -> NDArray[np.float64]:
    """Kinematic Jacobian ``J(q)`` of the quaternion pose.

    ``[p_dot; q_dot] = J(q) [v; omega]`` with ``J(q) = diag(R(q), T(q))``.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``; it is normalised first.

    Returns
    -------
    numpy.ndarray, shape (7, 6) or (N, 7, 6)
        The Jacobian; the blocks are ``R(q)`` (3 x 3) and ``T(q)`` (4 x 3).

    Raises
    ------
    ValueError
        If ``|q| < 1e-15``.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.69, p. 30.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.J_body_to_eta([1.0, 0.0, 0.0, 0.0]).shape
    (7, 6)
    """
    q = normalize(q)
    R = R_bn(q)
    Tq = T_quat(q)  # 4 x 3

    J = np.zeros(q.shape[:-1] + (7, 6))
    J[..., :3, :3] = R
    J[..., 3:, 3:] = Tq
    return J


def J_eta_to_body(q: ArrayLike) -> NDArray[np.float64]:
    """Pseudo-inverse of the quaternion Jacobian.

    ``[v; omega] = J(q)^+ [p_dot; q_dot]``. The lower block of ``J`` is 4 x 3,
    so the inverse is the Moore-Penrose pseudo-inverse.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``; it is normalised first.

    Returns
    -------
    numpy.ndarray, shape (6, 7) or (N, 6, 7)
        The pseudo-inverse of `J_body_to_eta`.

    Raises
    ------
    ValueError
        If ``|q| < 1e-15``.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.69, p. 30 (inverse form).

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import quaternion
    >>> q = [0.9, 0.1, -0.3, 0.2]
    >>> J = quaternion.J_body_to_eta(q)
    >>> bool(np.allclose(quaternion.J_eta_to_body(q) @ J, np.eye(6)))
    True
    """
    return np.linalg.pinv(J_body_to_eta(q))


def normalization_feedback(q: ArrayLike, omega: ArrayLike, *, gamma: float = 100.0) -> NDArray[np.float64]:
    """Quaternion derivative with norm-correcting feedback.

    ``q_dot = T(q) omega + gamma/2 (1 - q^T q) q`` drives ``|q|`` to 1
    exponentially.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``.
    omega : array_like, shape (3,) or (N, 3)
        BODY angular velocity [rad/s].
    gamma : float, optional
        Feedback gain [1/s].

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        ``q_dot`` [1/s].

    Raises
    ------
    ValueError
        If ``omega`` is not a 3-vector.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.73-2.75, p. 31.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.normalization_feedback([2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], gamma=2.0)
    array([-6.,  0.,  0.,  0.])
    """
    q = vector_batch(q, 4, "q")
    gamma = finite_scalar(gamma, "gamma")
    dq = q_dot(q, omega)
    correction = ((gamma / 2.0) * (1.0 - (q * q).sum(axis=-1)))[..., None] * q  # (Fossen 2011, eq. 2.73, p. 31)
    return dq + correction


def eta_dot(eta: ArrayLike, nu: ArrayLike) -> NDArray[np.float64]:
    """Rates of the quaternion pose from the BODY twist.

    ``[p_dot; q_dot] = J(q) nu``.

    Parameters
    ----------
    eta : array_like, shape (7,), (4,), (N, 7) or (N, 4)
        Pose ``(x, y, z, w, x, y, z)``. The position does not enter, so the
        quaternion ``(w, x, y, z)`` alone is accepted too.
    nu : array_like, shape (6,) or (N, 6)
        BODY twist ``[u, v, w, p, q, r]``.

    Returns
    -------
    numpy.ndarray, shape (7,) or (N, 7)
        ``[x_dot, y_dot, z_dot, w_dot, x_dot, y_dot, z_dot]``.

    Raises
    ------
    ValueError
        If ``eta`` or ``nu`` has the wrong size.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.69, p. 30.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.eta_dot([0, 0, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0.2])
    array([1. , 0. , 0. , 0. , 0. , 0. , 0.1])
    """
    q = _quaternion_of(eta)
    nu = vector_batch(nu, 6, "nu")
    return mat_vec(J_body_to_eta(q), nu)  # (Fossen 2011, eq. 2.69, p. 30)


def nu_from_eta_dot(eta: ArrayLike, eta_dot: ArrayLike) -> NDArray[np.float64]:
    """BODY twist from the rates of the quaternion pose.

    ``nu = J(q)^+ [p_dot; q_dot]`` with the pseudo-inverse of `J_body_to_eta`.

    Parameters
    ----------
    eta : array_like, shape (7,), (4,), (N, 7) or (N, 4)
        Pose ``(x, y, z, w, x, y, z)`` or the quaternion ``(w, x, y, z)``.
    eta_dot : array_like, shape (7,) or (N, 7)
        Pose rates ``[x_dot, y_dot, z_dot, w_dot, x_dot, y_dot, z_dot]``.

    Returns
    -------
    numpy.ndarray, shape (6,) or (N, 6)
        BODY twist ``[u, v, w, p, q, r]``.

    Raises
    ------
    ValueError
        If ``eta`` or ``eta_dot`` has the wrong size.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.69, p. 30 (inverse form).

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import quaternion
    >>> eta = [0, 0, 0, 1, 0, 0, 0]
    >>> nu = [1.0, 0.0, 0.0, 0.0, 0.0, 0.2]
    >>> bool(np.allclose(quaternion.nu_from_eta_dot(eta, quaternion.eta_dot(eta, nu)), nu))
    True
    """
    q = _quaternion_of(eta)
    eta_dot = vector_batch(eta_dot, 7, "eta_dot")
    return mat_vec(J_eta_to_body(q), eta_dot)  # pseudo-inverse of (Fossen 2011, eq. 2.69, p. 30)


def to_xyzw(q: ArrayLike) -> NDArray[np.float64]:
    """Scalar-first ``(w, x, y, z)`` to the ROS order ``(x, y, z, w)``.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion, or one per row.

    Returns
    -------
    numpy.ndarray
        Same shape as ``q``; the order of the ``geometry_msgs/Quaternion``
        fields.

    Raises
    ------
    ValueError
        If the last dimension is not 4.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.to_xyzw([1.0, 2.0, 3.0, 4.0])
    array([2., 3., 4., 1.])
    """
    q = _as_float(q)
    if q.ndim < 1 or q.shape[-1] != 4:
        raise ValueError(f"Quaternion must have last dimension 4, got {q.shape}")
    return q[..., [1, 2, 3, 0]]


def from_xyzw(q: ArrayLike) -> NDArray[np.float64]:
    """ROS order ``(x, y, z, w)`` to scalar-first ``(w, x, y, z)``.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion, or one per row.

    Returns
    -------
    numpy.ndarray
        Same shape as ``q``.

    Raises
    ------
    ValueError
        If the last dimension is not 4.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.from_xyzw([2.0, 3.0, 4.0, 1.0])
    array([1., 2., 3., 4.])
    """
    q = _as_float(q)
    if q.ndim < 1 or q.shape[-1] != 4:
        raise ValueError(f"Quaternion must have last dimension 4, got {q.shape}")
    return q[..., [3, 0, 1, 2]]



def angle_between(q1: ArrayLike, q2: ArrayLike) -> float | NDArray[np.float64]:
    """Angle of the rotation that takes ``q1`` to ``q2``, in [0, pi] [rad].

    The rotation angle of the relative quaternion ``q1* x q2``; it does not depend on the sign of
    either quaternion or on their norms.

    Parameters
    ----------
    q1, q2 : array_like, shape (4,) or (N, 4)
        Quaternions ``(w, x, y, z)``.

    Returns
    -------
    float or numpy.ndarray, shape (N,)
        ``2 atan2(|v|, |w|)`` of ``q1* x q2 = (w, v)`` [rad].

    Raises
    ------
    ValueError
        If an argument does not have four components on its last axis.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    The relative rotation is ``dq = q1* x q2`` (Sola 2017, eq. 124) and its angle is the norm of
    ``Log(dq)``, ``2 atan2(|v|, w)`` (Sola 2017, eqs. 125 and 104, 105). Taking ``|w|`` keeps the
    angle on the shorter arc, in [0, pi], for ``q`` and ``-q`` alike. This equals the angle of
    ``R_bn(q1)^T R_bn(q2)``.

    References
    ----------
    .. [1] Sola (2017), eqs. 124-125, p. 27, and 104-105, p. 23.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> q = quaternion.from_rotation_vector([0.0, 0.0, 0.5])
    >>> round(float(quaternion.angle_between([1.0, 0.0, 0.0, 0.0], q)), 6)
    0.5
    """
    r = multiply(conjugate(vector_batch(q1, 4, "q1")), vector_batch(q2, 4, "q2"))
    return cast("float | NDArray[np.float64]", 2.0 * np.arctan2(np.linalg.norm(r[..., 1:], axis=-1), np.abs(r[..., 0])))


def error(q: ArrayLike, q_ref: ArrayLike) -> NDArray[np.float64]:
    """Error quaternion ``q_ref* x q`` of an attitude relative to a reference.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        The quaternion ``(w, x, y, z)``.
    q_ref : array_like, shape (4,) or (N, 4)
        The reference quaternion.

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        ``q_ref* x q``; the identity ``(1, 0, 0, 0)`` when ``q = q_ref``. The sign is not made canonical.

    Raises
    ------
    ValueError
        If an argument does not have four components on its last axis.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    The error ``dq = q0* x q1`` of Sola (2017), eq. 124, with ``q0 = q_ref`` and ``q1 = q``, so that
    ``q = q_ref x dq``. The vector part of the result, doubled, is the small-angle attitude error.

    References
    ----------
    .. [1] Sola (2017), eq. 124, p. 27.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.error([0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
    array([1., 0., 0., 0.])
    """
    return multiply(conjugate(vector_batch(q_ref, 4, "q_ref")), vector_batch(q, 4, "q"))


def to_double_gibbs(q: ArrayLike) -> NDArray[np.float64]:
    """Double Gibbs vector of a quaternion, the inverse of `from_double_gibbs`.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Quaternion ``(w, x, y, z)``; it need not be normalised.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``a = 2 v / w = 2 tan(phi/2) u``. ``q`` and ``-q`` give the same vector; for a half turn
        (``w = 0``) the components are infinite or ``nan``.

    Raises
    ------
    ValueError
        If ``q`` does not have four components on its last axis.
    TypeError
        If ``q`` is not a number or a sequence of numbers.

    Notes
    -----
    `from_double_gibbs` gives ``q = [2, a] / sqrt(4 + a^T a)``, which is ``[1, g]`` up to a positive factor
    with ``g = a / 2`` the Gibbs vector, the vector part of ``Exp(phi u)`` over its scalar part
    (Sola 2017, eq. 101, p. 22). Hence ``a = 2 v / w``.

    References
    ----------
    .. [1] Sola (2017), eq. 101, p. 22.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.to_double_gibbs(quaternion.from_double_gibbs([0.1, -0.2, 0.3])).round(12)
    array([ 0.1, -0.2,  0.3])
    """
    q = vector_batch(q, 4, "q")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(2.0 * q[..., 1:] / q[..., :1])


def omega_matrix(omega: ArrayLike) -> NDArray[np.float64]:
    """Matrix ``Omega(omega)`` with ``q_dot = 1/2 Omega(omega) q``.

    Parameters
    ----------
    omega : array_like, shape (3,) or (N, 3)
        BODY angular velocity [rad/s].

    Returns
    -------
    numpy.ndarray, shape (4, 4) or (N, 4, 4)
        ``[[0, -omega^T], [omega, -S(omega)]]``, skew-symmetric. It satisfies
        ``1/2 Omega(omega) q = q_dot(q, omega)``.

    Raises
    ------
    ValueError
        If ``omega`` does not have three components on its last axis.
    TypeError
        If ``omega`` is not a number or a sequence of numbers.

    Notes
    -----
    The product ``q x omega`` (``omega`` a pure quaternion) is linear in ``q``; its matrix is the
    ``Omega(omega)`` of Sola (2017), eq. 199, and ``q_dot = 1/2 q x omega = 1/2 Omega(omega) q`` for a
    BODY rate (Sola 2017, eq. 200). This is the same map as ``T(q) omega`` of `q_dot`.

    References
    ----------
    .. [1] Sola (2017), eqs. 199-200, p. 46.

    Examples
    --------
    >>> from more_transformations import quaternion
    >>> quaternion.omega_matrix([1.0, 2.0, 3.0])[0]
    array([ 0., -1., -2., -3.])
    """
    w = vector_batch(omega, 3, "omega")
    out = np.zeros(w.shape[:-1] + (4, 4))
    out[..., 0, 1:] = -w
    out[..., 1:, 0] = w
    out[..., 1:, 1:] = -_rotations.skew(w)  # (Sola 2017, eq. 199)
    return out


class Quaternion:
    """Namespace of the functions of `more_transformations.quaternion`."""

    normalize = staticmethod(normalize)
    conjugate = staticmethod(conjugate)
    multiply = staticmethod(multiply)
    between_vectors = staticmethod(between_vectors)
    R_bn = staticmethod(R_bn)
    R_nb = staticmethod(R_nb)
    from_R_bn = staticmethod(from_R_bn)
    from_euler = staticmethod(from_euler)
    to_euler = staticmethod(to_euler)
    body_to_ned = staticmethod(body_to_ned)
    ned_to_body = staticmethod(ned_to_body)
    T_quat = staticmethod(T_quat)
    q_dot = staticmethod(q_dot)
    integrate = staticmethod(integrate)
    from_rotation_vector = staticmethod(from_rotation_vector)
    to_rotation_vector = staticmethod(to_rotation_vector)
    from_double_gibbs = staticmethod(from_double_gibbs)
    slerp = staticmethod(slerp)
    mean = staticmethod(mean)
    J_body_to_eta = staticmethod(J_body_to_eta)
    J_eta_to_body = staticmethod(J_eta_to_body)
    eta_dot = staticmethod(eta_dot)
    nu_from_eta_dot = staticmethod(nu_from_eta_dot)
    normalization_feedback = staticmethod(normalization_feedback)
    to_xyzw = staticmethod(to_xyzw)
    from_xyzw = staticmethod(from_xyzw)
    angle_between = staticmethod(angle_between)
    error = staticmethod(error)
    to_double_gibbs = staticmethod(to_double_gibbs)
    omega_matrix = staticmethod(omega_matrix)
