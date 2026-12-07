"""Static attitude and pose determination from vector observations.

- `quest`: optimal rotation between paired vector sets (QUEST, Davenport's
  q-method, Wahba's problem);
- `pose_from_markers`: 6-DOF pose from three marker measurements;
- `roll_pitch_from_acc`: static roll and pitch from the specific force;
- `roll_pitch_yaw_static`: adds the tilt-compensated magnetometer yaw;
- `tilt_compensated_heading`: the same heading from a magnetometer and a known roll and pitch;
- `pitch_heading_from_baseline`: pitch and heading of a two-antenna baseline.

Angles are in radians.

Equations:

* Roll and pitch at rest from the specific force ``f = f_imu - b_acc``:
  ``phi = atan2(-f_y, -f_z)``, ``theta = atan2(f_x, sqrt(f_y^2 + f_z^2))``
  (Fossen 2011, eqs. 11.266-11.269, p. 337, where the measured acceleration
  is ``a = -f``).
* Yaw from the tilt-compensated magnetometer ``[m_x, m_y, m_z] = R_y(theta)
  R_x(phi) m_imu`` (the principal rotations of Fossen 2011, eq. 2.15, p. 22),
  ``psi = atan2(-m_y, m_x) + declination`` (magnetic to true heading,
  ``psi_true = ssa(psi + delta)``). A level vehicle with its nose east reads
  +90 degrees, the NED yaw of Fossen (2011), p. 17 and eqs. 2.15-2.16, p. 22.
* QUEST / Davenport q-method: ``B = 1/N sum w_i v_i^T``, ``S = B + B^T``,
  ``rho = tr B``, ``Z = 1/N sum w_i x v_i``, ``K = [[S - rho I, Z], [Z^T,
  rho]]``, ``q`` the eigenvector of the largest eigenvalue, made scalar-first
  with a conjugation; ``R = R(q)`` (Fossen 2011, eq. 2.58, p. 29).
* 6-DOF pose from three markers: difference vectors, QUEST, and the mean
  position ``r_camera + (y1 + y2 + y3 - R (m1 + m2 + m3)) / 3``.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Eqs. 2.15-2.16, p. 22, and eq. 2.58, p. 29;
   section 11.5.2, eqs. 11.266-11.269, p. 337.
.. [2] Shuster, M. D. and Oh, S. D. (1981). Three-axis attitude determination
   from vector observations. *Journal of Guidance and Control*, 4(1):70-77.
.. [3] Groves, P. D. (2013). *Principles of GNSS, Inertial, and Multisensor
   Integrated Navigation Systems*, 2nd ed. Artech House, Boston. Attitude from two
   GNSS antennas (cited without equation numbers).
"""

from __future__ import annotations

from typing import Any, Optional, Union, cast, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations import quaternion as _quaternion
from more_transformations._shapes import as_float as _as_float
from more_transformations._shapes import broadcast_batch, finite_scalar, vector_batch
from more_transformations.kernels import body_to_ned, ssa

__all__ = [
    "quest",
    "pose_from_markers",
    "roll_pitch_from_acc",
    "roll_pitch_yaw_static",
    "tilt_compensated_heading",
    "pitch_heading_from_baseline",
]

FloatOrArray = Union[float, NDArray[np.float64]]


def quest(W: ArrayLike, V: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Optimal rotation between two sets of paired vectors (Wahba's problem).

    Finds ``R(q)`` with ``W ~ R(q) V`` in the least-squares sense with equal
    weights, by Davenport's q-method: the optimal quaternion is the
    eigenvector of the 4 x 4 K-matrix of the largest eigenvalue.
    One problem per call: the N vector pairs are the samples of that problem.

    Parameters
    ----------
    W : array_like, shape (3, N)
        N observed vectors, stacked as columns (``N >= 2``, non-collinear).
    V : array_like, shape (3, N)
        The same vectors in the reference frame.

    Returns
    -------
    R : numpy.ndarray, shape (3, 3)
        Rotation matrix with ``W = R V`` for noise-free input.
    q : numpy.ndarray, shape (4,)
        Unit quaternion ``(w, x, y, z)`` with ``w >= 0``.

    Raises
    ------
    ValueError
        If ``W`` is not 3 x N, ``V`` does not match it, ``N < 2``, or the vectors of ``W`` or of ``V`` are
        collinear (or zero): the gap between the two largest eigenvalues of the K-matrix, ``2 (s2 + s3)`` in the
        singular values of ``W V^T / N``, is at most ``16 eps`` times the largest eigenvalue.

    References
    ----------
    .. [1] Shuster and Oh (1981); Fossen (2011), eq. 2.58, p. 29.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import attitude_determination as ad, euler
    >>> R = euler.R_bn(0.2, -0.1, 1.0)
    >>> V = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).T
    >>> R_est, q = ad.quest(R @ V, V)
    >>> bool(np.allclose(R_est, R, atol=1e-9))
    True
    """
    W = _as_float(W)
    V = _as_float(V)
    if W.ndim != 2 or W.shape[0] != 3:
        raise ValueError(f"W must be 3xN, got {W.shape}")
    if V.shape != W.shape:
        raise ValueError(f"V must match W's shape {W.shape}, got {V.shape}")
    N = W.shape[1]
    if N < 2:
        raise ValueError("At least two vector pairs are required")

    a = 1.0 / N
    B = a * (W @ V.T)
    S = B + B.T
    rho = np.trace(B)
    Z = a * np.cross(W.T, V.T).sum(axis=0)

    K = np.zeros((4, 4))
    K[:3, :3] = S - rho * np.eye(3)
    K[:3, 3] = Z
    K[3, :3] = Z
    K[3, 3] = rho

    # eigenvector of the largest eigenvalue (K is symmetric; eigh sorts ascending)
    lam, E = np.linalg.eigh(K)
    # Collinear sets (Shuster and Oh 1981). With the weights summing to 1, the singular values s1 >= s2 >= s3 of B
    # and s3' = sign(det B) s3, the eigenvalues of K are s1+s2+s3', s1-s2-s3', -s1+s2-s3', -s1-s2+s3'. The gap
    # between the largest two is 2 (s2 + s3'); it is 0 exactly when B has rank 1, i.e. when the W or the V vectors
    # are collinear, and then the maximiser of the quadratic form q^T K q is a whole plane of quaternions, so the
    # rotation is not determined. K carries a rounding error of eps |K| (|K| = lam_max, of the size of the weight
    # sum times the vector lengths), and eigh adds a few more eps |K|, so a gap of at most 16 eps lam_max is
    # indistinguishable from 0. Zero vectors give lam_max = 0 and are refused by the same test.
    if lam[-1] - lam[-2] <= 16.0 * np.finfo(np.float64).eps * np.max(np.abs(lam)):
        raise ValueError("The vectors are collinear (in W or in V): the rotation is not determined")
    qq = E[:, -1]
    qq = qq / np.linalg.norm(qq)

    # K is built vector-first; convert to scalar-first with a conjugation so that W = R(q) V
    q = np.hstack((qq[3], -qq[:3]))
    if q[0] < 0.0:  # q and -q give the same R (Fossen 2011, eq. 2.58, p. 29): w >= 0
        q = -q

    R = _quaternion._R_bn_explicit(q)  # (Fossen 2011, eq. 2.58, p. 29)
    return R, q


def pose_from_markers(
    y: ArrayLike, mb: ArrayLike, r_camera: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """6-DOF pose from three marker position measurements, using QUEST.

    One pose per call: the three markers are the samples of that problem.

    Parameters
    ----------
    y : array_like, shape (9,)
        Three stacked camera measurements ``[y1; y2; y3]`` in NED, where
        ``y_i = r_cg - r_camera + R mb_i`` [m].
    mb : array_like, shape (9,)
        Three stacked marker positions ``[m1; m2; m3]`` in BODY [m].
    r_camera : array_like, shape (3,)
        Camera position in NED [m].

    Returns
    -------
    eta : numpy.ndarray, shape (6,)
        NED position [m] and ZYX Euler angles [rad], ``[x, y, z, phi, theta, psi]``.
    q : numpy.ndarray, shape (4,)
        Unit quaternion ``(w, x, y, z)``, ``w >= 0``.
    R : numpy.ndarray, shape (3, 3)
        Rotation matrix BODY to NED.

    Raises
    ------
    ValueError
        If an input has the wrong number of elements.

    References
    ----------
    .. [1] Shuster and Oh (1981); Fossen (2011), eq. 2.58, p. 29.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import attitude_determination as ad, euler
    >>> R = euler.R_bn(0.1, 0.2, 0.3)
    >>> mb = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    >>> r_cg = np.array([5.0, 1.0, -2.0])
    >>> y = np.concatenate([r_cg + R @ mb[i:i + 3] for i in (0, 3, 6)])
    >>> eta, q, R_est = ad.pose_from_markers(y, mb, np.zeros(3))
    >>> eta.round(6)
    array([ 5. ,  1. , -2. ,  0.1,  0.2,  0.3])
    """
    y = _as_float(y).reshape(9)
    mb = _as_float(mb).reshape(9)
    r_camera = _as_float(r_camera).reshape(3)

    y1, y2, y3 = y[0:3], y[3:6], y[6:9]
    m1, m2, m3 = mb[0:3], mb[3:6], mb[6:9]

    # position difference vectors cancel the unknown translation
    W = np.column_stack((y1 - y3, y2 - y3, y1 - y2))
    V = np.column_stack((m1 - m3, m2 - m3, m1 - m2))

    R, q = quest(W, V)

    pos = r_camera + (y1 + y2 + y3 - R @ (m1 + m2 + m3)) / 3.0  # mean position from the three markers
    phi, theta, psi = _quaternion.to_euler(q)

    eta = np.hstack((pos, phi, theta, psi))
    return eta, q, R


def roll_pitch_from_acc(
    f: ArrayLike, *, b_acc: Optional[ArrayLike] = None
) -> tuple[FloatOrArray, FloatOrArray]:
    """Static roll and pitch from 3-axis specific force.

    At rest in NED an IMU measures ``f = R_bn^T [0, 0, -g]``, from which
    ``phi = atan2(-f_y, -f_z)`` and ``theta = atan2(f_x, sqrt(f_y^2 + f_z^2))``.

    Parameters
    ----------
    f : array_like, shape (3,) or (N, 3)
        Specific force ``[fx, fy, fz]`` in BODY.
    b_acc : array_like, shape (3,) or (N, 3), optional
        Accelerometer bias; the force used is ``f - b_acc``. It broadcasts with ``f``: a single
        3-vector is shared by every row of a batch ``f``, and a single ``f`` by every row of a batch ``b_acc``.

    Returns
    -------
    phi, theta : float or numpy.ndarray
        Roll and pitch [rad]: floats for one measurement, (N,) arrays
        otherwise.

    Raises
    ------
    ValueError
        If ``f`` or ``b_acc`` does not have three components on its last axis, or their batch shapes cannot be
        broadcast together.

    References
    ----------
    .. [1] Fossen (2011), eqs. 11.266-11.269, p. 337 (with ``a = -f``).

    Examples
    --------
    >>> from more_transformations import attitude_determination as ad
    >>> phi, theta = ad.roll_pitch_from_acc([1.0, 1.0, -1.0])
    >>> round(phi, 4), round(theta, 4)
    (-0.7854, 0.6155)
    """
    f = vector_batch(f, 3, "f")
    if b_acc is not None:
        b = vector_batch(b_acc, 3, "b_acc")
        f, b = broadcast_batch((f, 1), (b, 1))
        f = f - b  # bias-compensated specific force

    phi = ssa(np.arctan2(-f[..., 1], -f[..., 2]))  # (Fossen 2011, eq. 11.268, p. 337), in (-pi, pi]
    theta = np.arctan2(f[..., 0], np.sqrt(f[..., 1] ** 2 + f[..., 2] ** 2))  # (Fossen 2011, eq. 11.269, p. 337)

    if f.ndim == 1:
        return float(phi), float(theta)
    return phi, theta


@overload
def roll_pitch_yaw_static(
    f: ArrayLike, m: None = None, *, declination: float = 0.0
) -> tuple[FloatOrArray, FloatOrArray]: ...


@overload
def roll_pitch_yaw_static(
    f: ArrayLike, m: ArrayLike, *, declination: float = 0.0
) -> tuple[FloatOrArray, FloatOrArray, FloatOrArray]: ...


def roll_pitch_yaw_static(
    f: ArrayLike, m: Optional[ArrayLike] = None, *, declination: float = 0.0
) -> tuple[FloatOrArray, ...]:
    """Static roll, pitch and optionally yaw from specific force and magnetometer.

    For a rigid body at rest. Roll and pitch follow `roll_pitch_from_acc`. Yaw
    uses the tilt-compensated magnetometer reading
    ``[mx, my, mz] = R_y(theta) R_x(phi) m`` and
    ``psi = ssa(atan2(-my, mx) + declination)``, where the declination
    ``delta = atan2(m_E, m_N)`` of the local NED field rotates magnetic heading
    to true heading. The sign makes ``psi`` round-trip against
    `more_transformations.euler.R_bn`.

    Parameters
    ----------
    f : array_like, shape (3,) or (N, 3)
        Specific force ``[fx, fy, fz]`` in BODY.
    m : array_like, shape (3,) or (N, 3), optional
        Magnetometer measurement ``[mx, my, mz]`` in BODY, shaped like ``f``; a single 3-vector is shared by
        every row of a batch ``f``, and a single ``f`` by every row of a batch ``m``.
        If omitted, only ``(phi, theta)`` are returned.
    declination : float, optional
        Local magnetic declination, east positive [rad]; see
        `more_transformations.magnetic.declination` with ``unit="rad"``.

    Returns
    -------
    phi, theta : float or numpy.ndarray
        If ``m`` is ``None``. Roll and pitch [rad].
    phi, theta, psi : float or numpy.ndarray
        If ``m`` is given; ``psi`` is the yaw [rad] in (-pi, pi]. Floats for
        one measurement, (N,) arrays otherwise.

    Raises
    ------
    ValueError
        If ``f`` does not have three columns or ``m`` does not match ``f``.

    References
    ----------
    .. [1] Fossen (2011), eqs. 11.266-11.269, p. 337 (with ``a = -f``), and eqs. 2.15-2.16, p. 22.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import attitude_determination as ad, euler
    >>> phi, theta, psi = 0.1, -0.2, 0.7
    >>> R = euler.R_bn(phi, theta, psi)
    >>> f = R.T @ np.array([0.0, 0.0, -9.81])
    >>> m = R.T @ np.array([1.0, 0.0, 0.5])
    >>> tuple(round(a, 6) for a in ad.roll_pitch_yaw_static(f, m))
    (0.1, -0.2, 0.7)
    """
    declination = finite_scalar(declination, "declination")
    f_arr = _as_float(f)
    if m is None:
        return roll_pitch_from_acc(f)

    m = _as_float(m)
    if f_arr.ndim == 1 and m.ndim == 2:  # a shared specific force against a batch of magnetometer readings
        f_arr = np.array(np.broadcast_to(f_arr, m.shape)) if m.shape[1] == 3 else f_arr
    elif f_arr.ndim == 2 and m.ndim == 1:  # a shared magnetometer reading against a batch of specific forces
        m = np.array(np.broadcast_to(m, f_arr.shape)) if f_arr.shape[1] == 3 else m
    single = f_arr.ndim == 1
    phi, theta = roll_pitch_from_acc(f_arr)
    if m.ndim != f_arr.ndim or np.atleast_2d(m).shape != np.atleast_2d(f_arr).shape:
        raise ValueError("f and m must have the same shape, or one of them a single 3-vector")
    m = np.atleast_2d(m)
    phi = np.atleast_1d(phi)
    theta = np.atleast_1d(theta)

    # tilt-compensated horizontal field components: [mx, my, mz]' = R_y(theta) R_x(phi) m
    # = rows 1-2 of R_bn(phi, theta, 0) m (psi = 0: R_z = I; Fossen 2011, eqs. 2.15, 2.18, p. 22), i.e.
    # mx = m1 cos(theta) + m2 sin(phi) sin(theta) + m3 cos(phi) sin(theta)
    # my = m2 cos(phi) - m3 sin(phi)
    mx, my, _ = body_to_ned(phi, theta, 0.0, m[:, 0], m[:, 1], m[:, 2])

    psi = np.arctan2(-my, mx) + declination  # magnetic heading plus declination
    psi = ssa(psi)  # (-pi, pi]

    if single:
        return float(phi[0]), float(theta[0]), float(psi[0])
    return phi, theta, psi



def tilt_compensated_heading(
    m: ArrayLike, phi: ArrayLike, theta: ArrayLike, *, declination: float = 0.0
) -> FloatOrArray:
    """True heading from a magnetometer reading and the roll and pitch.

    Parameters
    ----------
    m : array_like, shape (3,) or (N, 3)
        Magnetometer measurement ``[mx, my, mz]`` in BODY.
    phi, theta : float or array_like, shape (N,)
        Roll and pitch [rad]; broadcast with ``m``.
    declination : float, optional
        Local magnetic declination, east positive [rad]; see `more_transformations.magnetic.declination`
        with ``unit="rad"``.

    Returns
    -------
    float or numpy.ndarray, shape (N,)
        The heading ``psi`` [rad] in (-pi, pi], clockwise from true north.

    Raises
    ------
    ValueError
        If ``m`` does not have three components on its last axis or the shapes cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    The reading is rotated into the level plane, ``h = R_y(theta) R_x(phi) m`` (the principal rotations of
    Fossen 2011, eq. 2.15, p. 22); with the yaw ``psi`` the level field is ``h = R_z(psi)^T B`` with
    ``B`` pointing to magnetic north, so ``h_x = |B| cos(psi)`` and ``h_y = -|B| sin(psi)``, and
    ``psi = ssa(atan2(-h_y, h_x) + declination)`` (Fossen 2011, eqs. 2.15-2.16, p. 22). The same yaw is
    computed by `roll_pitch_yaw_static`.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.15-2.16, p. 22.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import attitude_determination as ad, euler
    >>> R = euler.R_bn(0.1, -0.2, 0.7)
    >>> round(float(ad.tilt_compensated_heading(R.T @ [1.0, 0.0, 0.5], 0.1, -0.2)), 6)
    0.7
    """
    declination = finite_scalar(declination, "declination")
    m = vector_batch(m, 3, "m")
    phi, theta = (_as_float(a) for a in (phi, theta))
    sp, cp, st, ct = np.sin(phi), np.cos(phi), np.sin(theta), np.cos(theta)
    hx = m[..., 0] * ct + m[..., 1] * sp * st + m[..., 2] * cp * st  # first row of R_y(theta) R_x(phi) m
    hy = m[..., 1] * cp - m[..., 2] * sp  # second row
    return ssa(np.arctan2(-hy, hx) + declination)  # (Fossen 2011, eqs. 2.15-2.16, p. 22)


def pitch_heading_from_baseline(
    b_ned: ArrayLike, b_body: ArrayLike, *, length: Optional[ArrayLike] = None
) -> tuple[FloatOrArray, FloatOrArray]:
    """Pitch and heading from a two-antenna baseline, with the roll taken as 0.

    Parameters
    ----------
    b_ned : array_like, shape (3,) or (N, 3)
        The baseline from the first to the second antenna in NED [m], from the carrier-phase solution.
    b_body : array_like, shape (3,) or (N, 3)
        The same baseline in BODY, from the antenna positions [m]; not along the body y axis.
    length : float or array_like, shape (N,), optional
        The true baseline length [m], keyword only. When given, the down component of ``b_ned``
        is taken at this length, ``b_d length / |b_ned|``, in place of the measured length
        ``|b_ned|``, which carries the receiver noise. ``None`` (the default) uses ``b_ned``
        as measured.

    Returns
    -------
    theta, psi : float or numpy.ndarray, shape (N,)
        Pitch and heading [rad], ``psi`` in (-pi, pi]. Two antennas fix two angles, so the roll is
        taken as 0. Of the two pitch angles that satisfy the vertical component the one with the
        smaller ``|theta|`` is returned.

    Raises
    ------
    ValueError
        If an argument does not have three components on its last axis, or ``b_body`` lies along the body y axis, or
        within ``16 eps |b_body|`` of it in ``hypot(bx, bz)`` (the pitch is then not determined, or only rounding noise),
        or ``length`` is given and is not finite and positive, or ``b_ned`` is zero (no direction to scale).
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    With the roll 0 the baseline obeys ``b_ned = R_z(psi) R_y(theta) b_body`` (Fossen 2011, eq. 2.18,
    p. 22). Its down component ``b_d = -bx sin(theta) + bz cos(theta) = r sin(a - theta)`` with
    ``r = hypot(bx, bz)`` and ``a = atan2(bz, bx)`` gives ``theta = a - asin(b_d / r)`` or
    ``a - pi + asin(b_d / r)``. The horizontal part of ``R_y(theta) b_body`` is ``(bx cos(theta) + bz sin(theta), by)``
    and ``R_z(psi)`` turns it onto ``(b_n, b_e)``, so ``psi = atan2(b_e, b_n) - atan2(by, bx cos(theta) + bz sin(theta))``.
    For ``b_body`` along the body x axis this is ``theta = atan2(-b_d, hypot(b_n, b_e))`` and ``psi = atan2(b_e, b_n)``.
    The lengths of the two baselines are not compared; the ratio ``b_d / r`` is limited to [-1, 1].
    With ``length`` the measurement is used for its direction only: the down component of the unit
    vector ``b_ned / |b_ned|`` times the true length, ``b_d length / |b_ned| = length sin(-eps)`` with
    ``eps`` the elevation of the measured baseline, enters the pitch equation [3]_. The result then does
    not depend on the measured length: the heading equation uses ``atan2(b_e, b_n)``, which a scaling
    of ``b_ned`` leaves unchanged, and the pitch.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.18, p. 22.
    .. [2] Groves, P. D. (2013). *Principles of GNSS, Inertial, and Multisensor Integrated Navigation
       Systems*, 2nd ed. Artech House: attitude from two GNSS antennas (no equation number).
    .. [3] Teunissen, P. J. G. (2010). Integer least-squares theory for the GNSS compass. *Journal of
       Geodesy*, 84(7), 433-447: heading and elevation of the baseline, eq. (2), p. 435; the a priori
       known baseline length of the GNSS compass, sec. 1, p. 434.

    Examples
    --------
    >>> from more_transformations import attitude_determination as ad
    >>> theta, psi = ad.pitch_heading_from_baseline([0.0, 2.0, 0.0], [2.0, 0.0, 0.0])
    >>> round(float(theta), 6), round(float(psi), 6)
    (0.0, 1.570796)
    """
    bn = vector_batch(b_ned, 3, "b_ned")
    bb = vector_batch(b_body, 3, "b_body")
    bx, by, bz = bb[..., 0], bb[..., 1], bb[..., 2]
    r = np.hypot(bx, bz)
    # Conditioning of a = atan2(bz, bx): da = (bx dbz - bz dbx) / r^2, so a component error of
    # eps |b| (the rounding a baseline carries from the product that made it) moves a by up to
    # eps |b| / r. Once r <= 16 eps |b| (16 = a few ulp of that product) the error of a is of the order of a
    # radian, so a, and with it theta and psi, are rounding noise. The test is relative to the baseline norm;
    # it also covers r = 0 and b_body = 0.
    if np.any(r <= 16.0 * np.finfo(np.float64).eps * np.linalg.norm(bb, axis=-1)):
        raise ValueError("b_body lies along the body y axis (to rounding): the pitch is not determined")
    b_d = bn[..., 2]
    if length is not None:
        L = np.broadcast_to(_as_float(length), b_d.shape) if np.ndim(length) else _as_float(length)
        if not np.all(np.isfinite(L) & (L > 0.0)):
            raise ValueError("length must be finite and positive")
        n = np.linalg.norm(bn, axis=-1)
        if np.any(n == 0.0):
            raise ValueError("b_ned is zero: its direction, and so the scaled down component, is undefined")
        b_d = b_d * L / n  # the down component at the true length
    a = np.arctan2(bz, bx)
    s = np.arcsin(np.clip(b_d / r, -1.0, 1.0))
    th1, th2 = ssa(a - s), ssa(a - np.pi + s)
    theta = np.where(np.abs(th1) <= np.abs(th2), th1, th2)[()]  # a number for one baseline
    psi = ssa(np.arctan2(bn[..., 1], bn[..., 0]) - np.arctan2(by, bx * np.cos(theta) + bz * np.sin(theta)))
    return theta, psi


class AttitudeDetermination:
    """Namespace of the functions of `more_transformations.attitude_determination`."""

    quest = staticmethod(quest)
    pose_from_markers = staticmethod(pose_from_markers)
    roll_pitch_from_acc = staticmethod(roll_pitch_from_acc)
    roll_pitch_yaw_static = staticmethod(roll_pitch_yaw_static)
    tilt_compensated_heading = staticmethod(tilt_compensated_heading)
    pitch_heading_from_baseline = staticmethod(pitch_heading_from_baseline)
