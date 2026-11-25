"""CasADi form of `more_transformations.frames`: NED/FRD and ENU/FLU (ROS REP-103).

Same names and signatures as the NumPy module, without batches: a vector is one
column of 3 or 6 elements, a rotation one 3 x 3 matrix. Vectors, quaternions and
Euler angles come back as columns, also when given as a row. ``R_NED_ENU``,
``R_FRD_FLU`` and the matrices of `R_world` and `R_body` are ``casadi.DM``
constants; do not modify them. See the NumPy module for the equations and the
references.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Section 2.1, p. 17; eq. 2.8, p. 20; eq. 2.56,
   p. 28; Algorithm 2.2, p. 32.
.. [2] Foote, T., Purvis, M. (2010). ROS Enhancement Proposal 103, "Standard
   Units of Measure and Coordinate Conventions".
   https://www.ros.org/reps/rep-0103.html
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import casadi as ca

from more_transformations.casadi import angles, euler, quaternion
from more_transformations.casadi.utils import (
    _CASADI_TYPES,
    _frame_name,
    _plain,
    _mat,
    _vec,
    as_matrix,
    as_vector,
)
from more_transformations._triads import _BODY_AXES, _WORLD_AXES, _key, _triad_rows

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike

__all__ = [
    "frame_name",
    "ned_to_enu",
    "enu_to_ned",
    "frd_to_flu",
    "flu_to_frd",
    "R_to_enu_flu",
    "R_from_enu_flu",
    "q_to_enu_flu",
    "q_from_enu_flu",
    "R_world",
    "R_body",
    "to_frame",
    "from_frame",
    "covariance_to_frame",
    "covariance_from_frame",
    "yaw_to_enu",
    "yaw_from_enu",
    "euler_to_enu_flu",
    "euler_from_enu_flu",
]

#: World-frame axis swap NED to ENU (its own inverse).
R_NED_ENU = ca.DM([
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
])
#: Body-frame axis swap FRD to FLU (its own inverse).
R_FRD_FLU = ca.DM([
    [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
])

_KINDS = ("world", "body", "rotation", "quat", "euler")


def _swap(R: Any, v: CasadiLike) -> Casadi:
    """``R v`` for one vector, or ``R v_i`` for each row of an (N, 3) matrix (returned (N, 3))."""
    if getattr(v, "ndim", None) == 2 and v.shape[1] == 3 and not isinstance(v, _CASADI_TYPES):
        return ca.DM(v) @ R.T  # a numpy (N, 3) array
    if isinstance(v, _CASADI_TYPES) and v.shape[1] == 3:
        return v @ R.T
    return R @ _vec(v, 3, "v")


def frame_name(frame: str) -> str:
    """Normalised world-frame name.

    Parameters
    ----------
    frame : str
        ``"NED"`` or ``"ENU"``, in any case.

    Returns
    -------
    str
        ``"NED"`` or ``"ENU"``.

    Raises
    ------
    ValueError
        If ``frame`` is not one of them.

    Notes
    -----
    Twin of `more_transformations.frames.frame_name`.
    """
    return _frame_name(frame)


def ned_to_enu(v: CasadiLike) -> Casadi:
    """Swap a world-frame vector from NED to ENU: ``[n, e, d]`` to ``[e, n, u]``.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Three elements, or an (N, 3) matrix of N row vectors.

    Returns
    -------
    SX, MX or DM
        Column of three elements, or an (N, 3) matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.frames.ned_to_enu`.

    References
    ----------
    .. [1] Fossen (2011), p. 17; REP-103, "Axis Orientation".

    Examples
    --------
    >>> from more_transformations.casadi import frames
    >>> [float(x) for x in frames.ned_to_enu([1.0, 2.0, 3.0]).nz]
    [2.0, 1.0, -3.0]
    """
    return _swap(R_NED_ENU, v)


def enu_to_ned(v: CasadiLike) -> Casadi:
    """Swap a world-frame vector from ENU to NED: ``[e, n, u]`` to ``[n, e, d]``.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Three elements, or an (N, 3) matrix of N row vectors.

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.frames.enu_to_ned`.

    References
    ----------
    .. [1] Fossen (2011), p. 17; REP-103, "Axis Orientation".
    """
    return ned_to_enu(v)


def frd_to_flu(v: CasadiLike) -> Casadi:
    """Swap a body-frame vector from FRD to FLU: ``[f, r, d]`` to ``[f, l, u]``.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Three elements, or an (N, 3) matrix of N row vectors.

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.frames.frd_to_flu`.

    References
    ----------
    .. [1] Fossen (2011), p. 17; REP-103, "Axis Orientation".
    """
    return _swap(R_FRD_FLU, v)


def flu_to_frd(v: CasadiLike) -> Casadi:
    """Swap a body-frame vector from FLU to FRD.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Three elements, or an (N, 3) matrix of N row vectors.

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.frames.flu_to_frd`.

    References
    ----------
    .. [1] Fossen (2011), p. 17; REP-103, "Axis Orientation".
    """
    return frd_to_flu(v)


def R_to_enu_flu(R_bn: CasadiLike) -> Casadi:
    """Attitude BODY(FRD) to NED as BODY(FLU) to ENU, ``R_NED_ENU R_bn R_FRD_FLU``.

    Parameters
    ----------
    R_bn : SX, MX, DM or nested sequence
        3x3 rotation matrix.

    Returns
    -------
    SX, MX or DM
        3x3 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.frames.R_to_enu_flu`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.8, p. 20; Property 2.1, p. 20.
    """
    return R_NED_ENU @ _mat(R_bn, 3, 3, "R_bn") @ R_FRD_FLU


def R_from_enu_flu(R: CasadiLike) -> Casadi:
    """Inverse of `R_to_enu_flu`; the same sandwich formula, since both swaps are involutions.

    Parameters
    ----------
    R : SX, MX, DM or nested sequence
        3x3 rotation matrix, BODY(FLU) to ENU.

    Returns
    -------
    SX, MX or DM
        3x3 matrix, BODY(FRD) to NED.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.frames.R_from_enu_flu`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.8, p. 20; Property 2.1, p. 20.
    """
    return R_NED_ENU @ _mat(R, 3, 3, "R") @ R_FRD_FLU


def q_to_enu_flu(q: CasadiLike) -> Casadi:
    """Quaternion BODY(FRD) to NED as BODY(FLU) to ENU, with ``w >= 0``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements ``(w, x, y, z)``.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.frames.q_to_enu_flu`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.56, p. 28; Algorithm 2.2, p. 32.
    """
    return quaternion.from_R_bn(R_to_enu_flu(quaternion.R_bn(q)))


def q_from_enu_flu(q: CasadiLike) -> Casadi:
    """Inverse of `q_to_enu_flu`, with ``w >= 0``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements ``(w, x, y, z)``.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.frames.q_from_enu_flu`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.56, p. 28; Algorithm 2.2, p. 32.
    """
    return quaternion.from_R_bn(R_from_enu_flu(quaternion.R_bn(q)))


def R_world(frame: str) -> Casadi:
    """Axis matrix of a world frame: ``v_frame = R_world(frame) @ v_ned``.

    Parameters
    ----------
    frame : str
        Three letters from ``N``, ``E``, ``S``, ``W``, ``U``, ``D`` in any case.

    Returns
    -------
    DM
        3x3 constant; row ``k`` is axis ``k`` of the frame in NED coordinates.

    Raises
    ------
    TypeError
        If ``frame`` is not a string.
    ValueError
        If ``frame`` is not three such letters, uses one axis line twice, or is left-handed.

    Notes
    -----
    Twin of `more_transformations.frames.R_world`.

    References
    ----------
    .. [1] REP-103, "Axis Orientation"; Fossen (2011), section 2.1, p. 17.

    Examples
    --------
    >>> from more_transformations.casadi import frames
    >>> float(frames.R_world("ENU")[0, 1])
    1.0
    """
    return ca.DM(_triad_rows(_key(frame), _WORLD_AXES, "world frame"))


def R_body(body: str) -> Casadi:
    """Axis matrix of a body frame: ``v_body = R_body(body) @ v_frd``.

    Parameters
    ----------
    body : str
        Three letters from ``F``, ``B``, ``R``, ``L``, ``D``, ``U`` in any case.

    Returns
    -------
    DM
        3x3 constant; row ``k`` is axis ``k`` of the body in FRD coordinates.

    Raises
    ------
    TypeError
        If ``body`` is not a string.
    ValueError
        If ``body`` is not three such letters, uses one axis line twice, or is left-handed.

    Notes
    -----
    Twin of `more_transformations.frames.R_body`.

    References
    ----------
    .. [1] REP-103, "Axis Orientation"; Fossen (2011), section 2.1, p. 17.

    Examples
    --------
    >>> from more_transformations.casadi import frames
    >>> float(frames.R_body("FLU")[1, 1])
    -1.0
    """
    return ca.DM(_triad_rows(_key(body), _BODY_AXES, "body frame"))


def _column(x: CasadiLike, sizes: CasadiLike) -> Casadi:
    """Column vector of one of ``sizes`` elements; a batch (several rows and columns) is refused."""
    x = _plain(x)
    if isinstance(x, _CASADI_TYPES):
        if x.shape[0] > 1 and x.shape[1] > 1:
            raise ValueError(f"a batch is not supported in the CasADi layer, got shape {x.shape}")
    elif isinstance(x, (list, tuple)) and any(isinstance(r, (list, tuple)) and len(r) > 1 for r in x):
        raise ValueError("a batch is not supported in the CasADi layer")
    v = as_vector(x)
    if v.shape[0] not in sizes:
        raise ValueError(f"expected {' or '.join(map(str, sizes))} elements, got {v.shape[0]}")
    return v


def _blockdiag(R: CasadiLike, n: int) -> Casadi:
    return R if n == 3 else ca.diagcat(R, R)


def _matrices(frame: str, body: str, to: bool) -> Casadi:
    Rw, Rb = R_world(frame), R_body(body)
    return (Rw, Rb) if to else (Rw.T, Rb.T)


def _convert(x: CasadiLike, kind: str, frame: str, body: str, to: bool) -> Casadi:
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS} (lower case), got {kind!r}")
    Rw, Rb = _matrices(frame, body, to)
    if kind in ("world", "body"):
        v = _column(x, (3, 6))
        return _blockdiag(Rw if kind == "world" else Rb, v.shape[0]) @ v
    if kind == "rotation":
        R = as_matrix(x)
        if R.shape != (3, 3):
            raise ValueError(f"a rotation must have shape (3, 3), got {R.shape}")
        return Rw @ R @ Rb.T
    if kind == "quat":
        return quaternion.from_R_bn(Rw @ quaternion.R_bn(_column(x, (4,))) @ Rb.T)
    e = _column(x, (3,))
    return ca.vertcat(*euler.from_R_bn(Rw @ euler.R_bn(e[0], e[1], e[2]) @ Rb.T))


def _convert_covariance(P: CasadiLike, kind: str, frame: str, body: str, to: bool) -> Casadi:
    if kind not in ("world", "body"):
        raise ValueError(
            f"kind must be 'world' or 'body', got {kind!r}; the covariance of a rotation, quaternion "
            "or Euler angles needs the Jacobian of the conversion at the state")
    Rw, Rb = _matrices(frame, body, to)
    P = as_matrix(P)
    n = P.shape[0]
    if n not in (3, 6) or P.shape[1] != n:
        raise ValueError(f"a covariance must have shape (n, n) with n = 3 or 6, got {P.shape}")
    T = _blockdiag(Rw if kind == "world" else Rb, n)
    return T @ P @ T.T


def _scalar(x: CasadiLike) -> Casadi:
    """A CasADi object as is; a number or a sequence as a ``DM``, so every result is a CasADi type."""
    x = _plain(x)
    if isinstance(x, _CASADI_TYPES):
        return x
    return as_vector(x) if isinstance(x, (list, tuple)) else ca.DM(float(x))


def to_frame(x: CasadiLike, *, kind: str, frame: str = "NED", body: str = "FRD") -> Casadi:
    """Convert from NED/FRD to the world frame ``frame`` and the body frame ``body``.

    Parameters
    ----------
    x : SX, MX, DM or sequence
        Vector (3 or 6 elements, stacked [linear; angular]), 3x3 rotation
        ``R_bn``, scalar-first quaternion (4) or ZYX Euler angles (3). No
        batches.
    kind : {"world", "body", "rotation", "quat", "euler"}
        Lower case only.
    frame : str, optional
        World triad, see `R_world`. Default ``"NED"``.
    body : str, optional
        Body triad, see `R_body`. Default ``"FRD"``.

    Returns
    -------
    SX, MX or DM
        A column for a vector, quaternion or Euler angles, also when ``x`` is
        a row; a 3x3 matrix for a rotation.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, a triad is invalid, the size does not fit
        ``kind``, or a batch is given.
    TypeError
        If a triad is not a string.

    Notes
    -----
    Twin of `more_transformations.frames.to_frame`, which states the Euler
    angles near gimbal lock.

    References
    ----------
    .. [1] REP-103, "Axis Orientation"; Fossen (2011), eq. 2.8, p. 20.

    Examples
    --------
    >>> from more_transformations.casadi import frames
    >>> [float(v) for v in frames.to_frame([1.0, 2.0, 3.0], kind="world", frame="ENU").nz]
    [2.0, 1.0, -3.0]
    """
    return _convert(x, kind, frame, body, to=True)


def from_frame(x: CasadiLike, *, kind: str, frame: str = "NED", body: str = "FRD") -> Casadi:
    """Convert from (``frame``, ``body``) to NED/FRD, the inverse of `to_frame`.

    Parameters
    ----------
    x : SX, MX, DM or sequence
        The quantity in (``frame``, ``body``).
    kind, frame, body
        As in `to_frame`.

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError, TypeError
        As in `to_frame`.

    Notes
    -----
    Twin of `more_transformations.frames.from_frame`.

    References
    ----------
    .. [1] REP-103, "Axis Orientation"; Fossen (2011), eq. 2.8, p. 20.
    """
    return _convert(x, kind, frame, body, to=False)


def covariance_to_frame(
    P: CasadiLike, *, kind: str, frame: str = "NED", body: str = "FRD"
) -> Casadi:
    """Convert a covariance from NED/FRD to the world frame ``frame`` or the body frame ``body``: ``T P T^T``.

    Parameters
    ----------
    P : SX, MX, DM or nested sequence
        3x3 or 6x6 covariance. No batches.
    kind : {"world", "body"}
        Lower case only.
    frame : str, optional
        World triad, see `R_world`. Default ``"NED"``.
    body : str, optional
        Body triad, see `R_body`. Default ``"FRD"``.

    Returns
    -------
    SX, MX or DM
        Matrix of the shape of ``P``.

    Raises
    ------
    ValueError
        If ``kind`` is not ``"world"`` or ``"body"``, a triad is invalid, or
        ``P`` is not square with 3 or 6 rows.
    TypeError
        If a triad is not a string.

    Notes
    -----
    Twin of `more_transformations.frames.covariance_to_frame`.

    References
    ----------
    .. [1] REP-103, "Axis Orientation"; Fossen (2011), eq. 2.8, p. 20.

    Examples
    --------
    >>> from more_transformations.casadi import frames
    >>> P = frames.covariance_to_frame([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]], kind="world", frame="ENU")
    >>> [float(P[i, i]) for i in range(3)]
    [2.0, 1.0, 3.0]
    """
    return _convert_covariance(P, kind, frame, body, to=True)


def covariance_from_frame(
    P: CasadiLike, *, kind: str, frame: str = "NED", body: str = "FRD"
) -> Casadi:
    """Convert a covariance from (``frame``, ``body``) to NED/FRD, the inverse of `covariance_to_frame`.

    Parameters
    ----------
    P : SX, MX, DM or nested sequence
        3x3 or 6x6 covariance.
    kind, frame, body
        As in `covariance_to_frame`.

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError, TypeError
        As in `covariance_to_frame`.

    Notes
    -----
    Twin of `more_transformations.frames.covariance_from_frame`.

    References
    ----------
    .. [1] REP-103, "Axis Orientation"; Fossen (2011), eq. 2.8, p. 20.
    """
    return _convert_covariance(P, kind, frame, body, to=False)


def yaw_to_enu(psi: CasadiLike, *, unit: str = "rad") -> Casadi:
    """ENU yaw of a NED heading: ``ssa(pi/2 - psi)``, ``90 - psi`` for degrees.

    Parameters
    ----------
    psi : SX, MX, DM, float or sequence
        Heading in NED, applied elementwise.
    unit : {"rad", "deg"}, optional
        Unit of ``psi`` and of the result.

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    Notes
    -----
    Twin of `more_transformations.frames.yaw_to_enu`.

    References
    ----------
    .. [1] REP-103, "Rotation Representation".
    """
    quarter = 90.0 if unit == "deg" else math.pi / 2
    return angles.ssa(quarter - _scalar(psi), unit=unit)


def yaw_from_enu(yaw: CasadiLike, *, unit: str = "rad") -> Casadi:
    """NED heading of an ENU yaw, the inverse of `yaw_to_enu`.

    Parameters
    ----------
    yaw : SX, MX, DM, float or sequence
        Yaw in ENU, applied elementwise.
    unit : {"rad", "deg"}, optional
        Unit of ``yaw`` and of the result.

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    Notes
    -----
    Twin of `more_transformations.frames.yaw_from_enu`.

    References
    ----------
    .. [1] REP-103, "Rotation Representation".
    """
    return yaw_to_enu(yaw, unit=unit)


def euler_to_enu_flu(
    phi: CasadiLike, theta: CasadiLike, psi: CasadiLike, *, unit: str = "rad"
) -> tuple[Casadi, Casadi, Casadi]:
    """Euler angles of BODY(FRD) to NED as those of BODY(FLU) to ENU: ``(ssa(phi), -theta, ssa(pi/2 - psi))``.

    Parameters
    ----------
    phi, theta, psi : SX, MX, DM, float or sequence
        Roll, pitch and yaw in NED/FRD.
    unit : {"rad", "deg"}, optional
        Unit of the angles and of the result.

    Returns
    -------
    roll, pitch, yaw : SX, MX or DM
        All three are CasADi objects; roll and yaw are wrapped to (-pi, pi].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    Notes
    -----
    Twin of `more_transformations.frames.euler_to_enu_flu`, which gives the derivation.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.16, 2.18, p. 22; REP-103, "Axis Orientation".
    """
    return angles.ssa(_scalar(phi), unit=unit), -_scalar(theta), yaw_to_enu(psi, unit=unit)


def euler_from_enu_flu(
    roll: CasadiLike, pitch: CasadiLike, yaw: CasadiLike, *, unit: str = "rad"
) -> Casadi:
    """Inverse of `euler_to_enu_flu`: ``(ssa(roll), -pitch, ssa(pi/2 - yaw))``.

    Parameters
    ----------
    roll, pitch, yaw : SX, MX, DM, float or sequence
        Euler angles in ENU/FLU.
    unit : {"rad", "deg"}, optional
        Unit of the angles and of the result.

    Returns
    -------
    phi, theta, psi : SX, MX or DM

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    Notes
    -----
    Twin of `more_transformations.frames.euler_from_enu_flu`.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.16, 2.18, p. 22; REP-103, "Axis Orientation".
    """
    return euler_to_enu_flu(roll, pitch, yaw, unit=unit)


class Frames:
    """Namespace of the functions of `more_transformations.casadi.frames`."""

    frame_name = staticmethod(frame_name)
    ned_to_enu = staticmethod(ned_to_enu)
    enu_to_ned = staticmethod(enu_to_ned)
    frd_to_flu = staticmethod(frd_to_flu)
    flu_to_frd = staticmethod(flu_to_frd)
    R_to_enu_flu = staticmethod(R_to_enu_flu)
    R_from_enu_flu = staticmethod(R_from_enu_flu)
    q_to_enu_flu = staticmethod(q_to_enu_flu)
    q_from_enu_flu = staticmethod(q_from_enu_flu)
    R_world = staticmethod(R_world)
    R_body = staticmethod(R_body)
    to_frame = staticmethod(to_frame)
    from_frame = staticmethod(from_frame)
    covariance_to_frame = staticmethod(covariance_to_frame)
    covariance_from_frame = staticmethod(covariance_from_frame)
    yaw_to_enu = staticmethod(yaw_to_enu)
    yaw_from_enu = staticmethod(yaw_from_enu)
    euler_to_enu_flu = staticmethod(euler_to_enu_flu)
    euler_from_enu_flu = staticmethod(euler_from_enu_flu)
