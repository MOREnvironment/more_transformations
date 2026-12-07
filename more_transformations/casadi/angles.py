"""CasADi form of `more_transformations.angles`.

Same names and signatures as the NumPy module, except that ``circular_mean``
has no ``axis`` argument and that ``unwrap_sequence`` takes a vector only (its
``axis`` must be ``-1`` or ``0``). See the NumPy module for the equations and the
references.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Definition 2.4, p. 39.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi.utils import (
    _CASADI_TYPES,
    _check_unit,
    _check_wrap,
    _frame_name,
    _wrap_0_2pi,
    _wrap_0_360,
    _wrap_pm_180,
    _wrap_pm_pi,
    _same_shape,
    _scalars,
    _vec,
    as_vector,
)

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike
__all__ = [
    "ssa",
    "wrap_0_2pi",
    "unwrap",
    "unwrap_sequence",
    "circular_mean",
    "course_of",
    "bearing_and_range",
    "flow_angles",
    "from_flow_angles",
    "azimuth_elevation",
    "from_azimuth_elevation",
    "path_error",
    "destination",
]


def _arg(x: CasadiLike) -> Casadi:
    """A CasADi object as it is (elementwise operations keep its shape); anything else as a column."""
    return x if isinstance(x, _CASADI_TYPES) else as_vector(x)


def ssa(x: CasadiLike, *, unit: str = "rad") -> Casadi:
    """Smallest signed angle, in (-pi, pi] or (-180, 180].

    Parameters
    ----------
    x : SX, MX, DM, float or sequence
        Angle in ``unit``; applied elementwise.
    unit : {"rad", "deg"}, optional
        Unit of ``x`` and of the result.

    Returns
    -------
    SX, MX or DM
        Same shape as ``x`` (a number or sequence gives a column).

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    Notes
    -----
    Twin of `more_transformations.angles.ssa`.

    References
    ----------
    .. [1] Fossen, T. I. (2021). *Handbook of Marine Craft Hydrodynamics and Motion
       Control*, 2nd ed. Wiley, Hoboken. Ch. 2 (the smallest signed angle).

    Examples
    --------
    ``4 - 2 pi`` to the nearest binary64 (``4.0 - fl(2 pi)`` would be 1 ulp
    off):

    >>> from more_transformations.casadi import angles
    >>> float(angles.ssa(4.0))
    -2.2831853071795867
    """
    _check_unit(unit)
    x = _arg(x)
    return _wrap_pm_pi(x) if unit == "rad" else _wrap_pm_180(x)


def wrap_0_2pi(x: CasadiLike, *, unit: str = "rad") -> Casadi:
    """Wrap an angle to [0, 2 pi) or [0, 360).

    Parameters
    ----------
    x : SX, MX, DM, float or sequence
        Angle in ``unit``; applied elementwise.
    unit : {"rad", "deg"}, optional

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    Notes
    -----
    Twin of `more_transformations.angles.wrap_0_2pi`.
    """
    _check_unit(unit)
    x = _arg(x)
    return _wrap_0_2pi(x) if unit == "rad" else _wrap_0_360(x)


def unwrap(x: CasadiLike, previous: CasadiLike, *, unit: str = "rad") -> Casadi:
    """Continuous angle ``previous + ssa(x - previous)``.

    Parameters
    ----------
    x, previous : SX, MX, DM, float or sequence
        Angles in ``unit``.
    unit : {"rad", "deg"}, optional

    Returns
    -------
    SX, MX or DM
        A column.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.
        Also if ``x`` and ``previous`` have different shapes.

    Notes
    -----
    Twin of `more_transformations.angles.unwrap`.
    """
    _check_unit(unit)
    a, p = _same_shape(as_vector(x), as_vector(previous), "x", "previous")
    return p + ssa(a - p, unit=unit)


def unwrap_sequence(x: CasadiLike, *, axis: int = -1, unit: str = "rad") -> Casadi:
    """Continuous angle sequence: wrapped angles without jumps of a full turn.

    Parameters
    ----------
    x : SX, MX, DM, float or sequence
        Vector of wrapped angles in ``unit``.
    axis : int, optional
        Axis of the sequence; ``-1`` or ``0``, the vector being one axis.
    unit : {"rad", "deg"}, optional

    Returns
    -------
    SX, MX or DM
        A column.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.
        Also if ``x`` is a matrix or ``axis`` is not ``-1`` or ``0``.

    Notes
    -----
    Twin of `more_transformations.angles.unwrap_sequence`.
    """
    _check_unit(unit)
    if axis not in (-1, 0):
        raise ValueError(f"axis must be -1 or 0 for a vector, got {axis}")
    v = as_vector(x)
    n = v.shape[0]
    if n < 2:
        return v
    half_turn = math.pi if unit == "rad" else 180.0
    dx = v[1:] - v[:-1]
    correction = ca.if_else(ca.fabs(dx) < half_turn, 0.0, ssa(dx, unit=unit) - dx)
    return ca.vertcat(v[0], v[1:] + ca.cumsum(correction))


def circular_mean(x: CasadiLike, weights: CasadiLike | None = None, *, signed_weights: bool = False) -> Casadi:
    """Circular (weighted) mean of a vector of angles, in (-pi, pi].

    ``atan2(sum w sin a, sum w cos a)``; 0 when the resultant length is at
    most ``1e-12 sum(|w|)`` or all weights are zero.

    Parameters
    ----------
    x : SX, MX, DM or sequence
        Angles [rad].
    weights : SX, MX, DM, float or sequence, optional
        Weights; non-negative unless ``signed_weights`` is true (checked for numeric
        weights, not in a graph). A scalar weight applies to every angle.
    signed_weights : bool, optional
        Accept weights of either sign (the unscented transform), keyword only.

    Returns
    -------
    SX, MX or DM
        Scalar [rad].

    Raises
    ------
    ValueError
        If ``weights`` does not have the shape of ``x``, or a numeric weight is
        negative and ``signed_weights`` is false.

    Notes
    -----
    Twin of `more_transformations.angles.circular_mean`. Differences: no
    ``axis`` argument (the mean is over all elements); symbolic weights are
    not checked for sign.

    The mean direction is the direction of the weighted resultant of the unit vectors
    ``(cos a, sin a)``, ``(sum w cos a, sum w sin a)``; its angle is the
    ``atan2`` of the two sums.

    References
    ----------
    .. [1] Mardia, K. V., Jupp, P. E. (2000). *Directional Statistics*. Wiley. Chapter 2.
    .. [2] Julier, S. J., Uhlmann, J. K. (2004). Unscented filtering and nonlinear estimation.
       *Proceedings of the IEEE*, 92(3), 401-422, sec. III-A, eqs. (8)-(9), p. 405.
    """
    if not isinstance(signed_weights, bool):
        raise TypeError("signed_weights must be True or False")
    a = as_vector(x)
    if a.shape[0] == 0:
        raise ValueError("x must have at least one angle")
    w = ca.DM.ones(a.shape[0]) if weights is None else as_vector(weights)
    if w.shape[0] == 1 and a.shape[0] != 1:
        w = ca.repmat(w, a.shape[0], 1)  # a scalar weight for every angle
    if w.shape != a.shape:
        raise ValueError(f"weights must have the shape of x {a.shape}, got {w.shape}")
    if isinstance(w, ca.DM) and not signed_weights and float(ca.mmin(w)) < 0.0:
        raise ValueError("weights must be non-negative (signed_weights=True accepts either sign)")
    # scale by the largest magnitude: max(w) for non-negative weights; dividing by a negative max(w) would turn the
    # mean by pi
    w_max = ca.mmax(ca.fabs(w))
    w = w / (w_max + (w_max == 0))  # scale-free mean; all-zero weights stay zero
    S = ca.sum1(w * ca.sin(a))
    C = ca.sum1(w * ca.cos(a))
    W = ca.sum1(ca.fabs(w))
    return ca.if_else(ca.hypot(S, C) > 1e-12 * W, _wrap_pm_pi(ca.atan2(S, C)), 0.0)


def course_of(v: CasadiLike, *, frame: str = "NED", wrap: str = "signed") -> Casadi:
    """Course of a planar vector, clockwise from north, in (-pi, pi].

    Parameters
    ----------
    v : SX, MX, DM or sequence
        ``(n, e, ...)`` for ``"NED"``, ``(e, n, ...)`` for ``"ENU"``.
    frame : {"NED", "ENU"}, optional
        Any case.
    wrap : {"signed", "positive"}, optional
        ``"signed"`` gives the course in (-pi, pi], ``"positive"`` in [0, 2 pi).

    Returns
    -------
    SX, MX or DM
        Scalar [rad]; 0 for the zero vector.

    Raises
    ------
    ValueError
        If ``frame`` is not ``"NED"`` or ``"ENU"``, or ``wrap`` is not ``"signed"`` or ``"positive"``.
        Also if ``v`` does not have 2 or 3 elements.

    Notes
    -----
    Twin of `more_transformations.angles.course_of`.

    References
    ----------
    .. [1] Fossen (2011), Definition 2.4, p. 39.
    """
    _check_wrap(wrap)
    v = _vec(v, (2, 3), "v")
    i_n, i_e = (0, 1) if _frame_name(frame) == "NED" else (1, 0)
    n, e = v[i_n], v[i_e]
    # atan2(-0, -1) = -pi wraps to pi; the zero vector (any sign) gives 0
    course = ca.if_else(ca.logic_or(n != 0, e != 0), _wrap_pm_pi(ca.atan2(e, n)), 0.0)
    return course if wrap == "signed" else _wrap_0_2pi(course)


def bearing_and_range(
    p: CasadiLike, p0: CasadiLike, *, frame: str = "NED", wrap: str = "signed"
) -> tuple[Casadi, Casadi]:
    """Bearing and horizontal range of the point ``p`` seen from the reference ``p0``.

    Parameters
    ----------
    p, p0 : SX, MX, DM or sequence
        The point and the reference in the world frame ``frame``; the vertical part is ignored.
    frame : {"NED", "ENU"}, optional
    wrap : {"signed", "positive"}, optional
        ``"signed"`` gives the bearing in (-pi, pi], ``"positive"`` in [0, 2 pi).

    Returns
    -------
    bearing, range : SX, MX or DM
        Bearing [rad] clockwise from north, in (-pi, pi] or [0, 2 pi), and range [m].

    Raises
    ------
    ValueError
        If ``frame`` is neither ``"NED"`` nor ``"ENU"`` (any case), or ``wrap`` is neither ``"signed"`` nor ``"positive"``.
        Also if ``p`` and ``p0`` do not have 2 or 3 elements each, or differ in length.

    Notes
    -----
    Twin of `more_transformations.angles.bearing_and_range`.

    References
    ----------
    .. [1] Fossen (2011), Definition 2.4, p. 39.
    """
    p, p0 = _same_shape(_vec(p, (2, 3), "p"), _vec(p0, (2, 3), "p0"), "p", "p0")
    d = p - p0
    i_n, i_e = (0, 1) if _frame_name(frame) == "NED" else (1, 0)
    return course_of(d, frame=frame, wrap=wrap), ca.hypot(d[i_n], d[i_e])



def _ned_components(v: Casadi, frame: str) -> list[Casadi]:
    """Components ``[n, e, d]`` (or ``[n, e]``) of the column ``v`` given in ``frame``."""
    comp = [v[i] for i in range(v.shape[0])]
    if _frame_name(frame) == "NED":
        return comp
    return [comp[1], comp[0]] + ([-comp[2]] if len(comp) == 3 else [])


def flow_angles(v: CasadiLike) -> tuple[Casadi, Casadi, Casadi]:
    """Speed, angle of attack and sideslip angle of a body velocity.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Body velocity ``(u, v, w)`` [m/s].

    Returns
    -------
    speed, alpha, beta : SX, MX or DM
        ``|v|`` [m/s], ``atan2(w, u)`` in (-pi, pi] and ``asin(v / |v|)`` [rad]; ``alpha = beta = 0`` for a zero velocity.

    Raises
    ------
    ValueError
        If ``v`` does not have 3 elements.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.angles.flow_angles`; no batch form.

    References
    ----------
    .. [1] Fossen (2021), the angle of attack and the sideslip angle (no equation number).
    """
    v = _vec(v, 3, "v")
    n2 = ca.dot(v, v)
    speed = ca.if_else(n2 > 0.0, ca.sqrt(ca.if_else(n2 > 0.0, n2, 1.0)), 0.0)  # finite derivative at 0
    ratio = ca.if_else(n2 > 0.0, v[1] / ca.if_else(n2 > 0.0, speed, 1.0), 0.0)
    # alpha = 0 for a zero velocity, of either sign of zero (the arguments of atan2 are then 1 and 0, with a finite derivative)
    alpha = _wrap_pm_pi(ca.atan2(ca.if_else(n2 > 0.0, v[2], 0.0), ca.if_else(n2 > 0.0, v[0], 1.0)))
    return speed, alpha, ca.asin(ca.fmin(1.0, ca.fmax(-1.0, ratio)))


def from_flow_angles(speed: CasadiLike, alpha: CasadiLike, beta: CasadiLike) -> Casadi:
    """Body velocity of a speed, an angle of attack and a sideslip angle.

    Parameters
    ----------
    speed, alpha, beta : SX, MX, DM or float
        Speed [m/s] and the angles [rad].

    Returns
    -------
    SX, MX or DM
        Column ``U (cos alpha cos beta, sin beta, sin alpha cos beta)``.

    Raises
    ------
    ValueError
        If an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.angles.from_flow_angles`; no batch form.

    References
    ----------
    .. [1] Fossen (2021), the angle of attack and the sideslip angle (no equation number).
    """
    U, a, b = _scalars(speed=speed, alpha=alpha, beta=beta)
    return ca.vertcat(U * ca.cos(a) * ca.cos(b), U * ca.sin(b), U * ca.sin(a) * ca.cos(b))


def azimuth_elevation(v: CasadiLike, *, frame: str = "NED") -> tuple[Casadi, Casadi, Casadi]:
    """Azimuth, elevation and range of a vector.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        ``(n, e, d)`` for ``"NED"``, ``(e, n, u)`` for ``"ENU"`` [m].
    frame : {"NED", "ENU"}, optional
        Any case.

    Returns
    -------
    azimuth, elevation, range : SX, MX or DM
        Azimuth [rad] clockwise from north in (-pi, pi] (0 for a vertical or zero vector), elevation [rad]
        positive up, and ``|v|`` [m].

    Raises
    ------
    ValueError
        If ``frame`` is neither ``"NED"`` nor ``"ENU"``, or ``v`` does not have 3 elements.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.angles.azimuth_elevation`; no batch form.

    References
    ----------
    .. [1] Groves (2013), the azimuth and elevation of a line of sight (no equation number).
    """
    v = _vec(v, 3, "v")
    n, e, d = _ned_components(v, frame)
    n2 = ca.dot(v, v)
    rng = ca.if_else(n2 > 0.0, ca.sqrt(ca.if_else(n2 > 0.0, n2, 1.0)), 0.0)
    return course_of(v, frame=frame), ca.atan2(-d, ca.hypot(n, e)), rng


def from_azimuth_elevation(
    azimuth: CasadiLike, elevation: CasadiLike, range: CasadiLike, *, frame: str = "NED"
) -> Casadi:
    """Vector of an azimuth, an elevation and a range.

    Parameters
    ----------
    azimuth, elevation, range : SX, MX, DM or float
        Azimuth clockwise from north [rad], elevation positive up [rad], length [m].
    frame : {"NED", "ENU"}, optional
        Frame of the result, any case.

    Returns
    -------
    SX, MX or DM
        Column ``(n, e, d)`` for ``"NED"``, ``(e, n, u)`` for ``"ENU"``.

    Raises
    ------
    ValueError
        If ``frame`` is neither ``"NED"`` nor ``"ENU"``, or an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.angles.from_azimuth_elevation`; no batch form.

    References
    ----------
    .. [1] Groves (2013), the azimuth and elevation of a line of sight (no equation number).
    """
    ned = _frame_name(frame) == "NED"
    az, el, r = _scalars(azimuth=azimuth, elevation=elevation, range=range)
    n, e, u = r * ca.cos(el) * ca.cos(az), r * ca.cos(el) * ca.sin(az), r * ca.sin(el)
    return ca.vertcat(n, e, -u) if ned else ca.vertcat(e, n, u)


def path_error(p: CasadiLike, p0: CasadiLike, p1: CasadiLike, *, frame: str = "NED") -> tuple[Casadi, ...]:
    """Along-track, cross-track and vertical-track error of a point relative to a straight path.

    Parameters
    ----------
    p, p0, p1 : SX, MX, DM or sequence
        The point and the start and end of the path, with 2 or 3 elements each (the same number), in ``frame``.
    frame : {"NED", "ENU"}, optional
        Any case.

    Returns
    -------
    tuple of SX, MX or DM
        ``(along, cross)`` for two elements, ``(along, cross, vertical)`` for three [m]; ``cross`` is
        positive to the right of the direction of travel, ``vertical`` positive below the path.

    Raises
    ------
    ValueError
        If ``frame`` is neither ``"NED"`` nor ``"ENU"``, the points differ in length, or ``p0`` equals ``p1``.
        The last is checked only for numeric (``DM``) arguments, not in a graph.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.angles.path_error`, which gives the derivation; no batch form.

    References
    ----------
    .. [1] Breivik and Fossen (2005), the path-fixed frame (no equation number).
    .. [2] Fossen (2021), the guidance chapter on path following (no equation number).
    """
    p, p0, p1 = _vec(p, (2, 3), "p"), _vec(p0, (2, 3), "p0"), _vec(p1, (2, 3), "p1")
    if not p.shape[0] == p0.shape[0] == p1.shape[0]:
        raise ValueError("p, p0 and p1 must have the same number of elements")
    pn, p0n, p1n = (_ned_components(x, frame) for x in (p, p0, p1))
    t = [b - a for a, b in zip(p0n, p1n)]
    d = [x - a for x, a in zip(pn, p0n)]
    length2 = sum(c * c for c in t)
    if isinstance(length2, ca.DM) and float(length2) == 0.0:
        raise ValueError("p0 and p1 coincide: the path has no direction")
    h2 = t[0] * t[0] + t[1] * t[1]
    flat = h2 == 0.0
    horizontal = ca.sqrt(ca.if_else(flat, 1.0, h2))
    cg = ca.if_else(flat, 1.0, t[0] / horizontal)
    sg = ca.if_else(flat, 0.0, t[1] / horizontal)
    x1 = cg * d[0] + sg * d[1]
    y1 = -sg * d[0] + cg * d[1]
    if p.shape[0] == 2:
        return x1, y1
    length = ca.sqrt(ca.if_else(length2 == 0.0, 1.0, length2))
    cu = ca.if_else(flat, 0.0, horizontal) / length
    su = -t[2] / length
    return cu * x1 - su * d[2], y1, su * x1 + cu * d[2]


def destination(p0: CasadiLike, bearing: CasadiLike, distance: CasadiLike, *, frame: str = "NED") -> Casadi:
    """Point reached from ``p0`` along a bearing for a distance, in the local plane.

    Parameters
    ----------
    p0 : SX, MX, DM or sequence
        Start point with 2 or 3 elements in ``frame`` [m].
    bearing : SX, MX, DM or float
        Bearing clockwise from north [rad].
    distance : SX, MX, DM or float
        Horizontal distance [m].
    frame : {"NED", "ENU"}, optional
        Any case.

    Returns
    -------
    SX, MX or DM
        Column like ``p0``, with the vertical element unchanged.

    Raises
    ------
    ValueError
        If ``frame`` is neither ``"NED"`` nor ``"ENU"``, ``p0`` does not have 2 or 3 elements, or an angle or distance is not a scalar.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.angles.destination`; no batch form.

    References
    ----------
    .. [1] Fossen (2011), Definition 2.4, p. 39.
    """
    p0 = _vec(p0, (2, 3), "p0")
    brg, dist = _scalars(bearing=bearing, distance=distance)
    i_n, i_e = (0, 1) if _frame_name(frame) == "NED" else (1, 0)
    step = [0.0] * p0.shape[0]
    step[i_n], step[i_e] = dist * ca.cos(brg), dist * ca.sin(brg)
    return p0 + ca.vertcat(*step)


class Angles:
    """Namespace of the functions of `more_transformations.casadi.angles`."""

    ssa = staticmethod(ssa)
    wrap_0_2pi = staticmethod(wrap_0_2pi)
    unwrap = staticmethod(unwrap)
    unwrap_sequence = staticmethod(unwrap_sequence)
    circular_mean = staticmethod(circular_mean)
    course_of = staticmethod(course_of)
    bearing_and_range = staticmethod(bearing_and_range)
    flow_angles = staticmethod(flow_angles)
    from_flow_angles = staticmethod(from_flow_angles)
    azimuth_elevation = staticmethod(azimuth_elevation)
    from_azimuth_elevation = staticmethod(from_azimuth_elevation)
    path_error = staticmethod(path_error)
    destination = staticmethod(destination)
