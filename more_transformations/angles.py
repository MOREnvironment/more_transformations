"""Angle wrapping, unwrapping, circular mean, course and bearing.

Angles are in radians unless ``unit="deg"`` is given. Course and bearing are
measured clockwise from north.

Equations:

* ``ssa``: the smallest signed angle in ``(-pi, pi]`` (``(-180, 180]``); pi is
  included and -pi is not, so an angle of exactly half a turn is +pi in both
  directions. In radians the result is the binary64 number nearest the
  exact ``x - 2 pi k`` with the true ``2 pi``: the reduction is done in parts
  (Cody and Waite 1980; see ``ssa``), and an angle already in range is
  returned unchanged. In degrees the period 360 is exact and ``fmod`` alone
  reduces it.
* ``wrap_0_2pi``: the same reduction into ``[0, 2 pi)`` (``[0, 360)``); an
  exact value nearer ``2 pi`` than the largest binary64 below it gives 0.
* ``unwrap``: ``previous + ssa(x - previous)``, the sample-by-sample
  continuous angle.
* ``unwrap_sequence``: the array form of ``unwrap`` for a whole sequence,
  ``x[k] + sum_{j<=k} c[j]``, ``c[j] = ssa(dx[j]) - dx[j]`` for a step
  ``dx[j] = x[j] - x[j-1]`` of at least half a turn in size and 0 otherwise
  (the structure of `numpy.unwrap`, with the package wrap).
* ``circular_mean``: ``atan2(sum w sin a, sum w cos a)``, the direction of
  the resultant of the unit vectors ``(cos a, sin a)``.
* ``course_of`` and ``bearing_and_range``: the angle from the north axis of a
  planar vector, ``atan2(e, n)`` (Fossen 2011, Definition 2.4, p. 39); with
  ``wrap="positive"`` the angle in ``[0, 2 pi)`` (``[0, 360)``) instead.
* ``flow_angles``, ``from_flow_angles``: angle of attack ``alpha = atan2(w, u)`` and
  sideslip ``beta = asin(v / U)`` of a body velocity.
* ``azimuth_elevation``, ``from_azimuth_elevation``: azimuth clockwise from
  north, elevation above the horizontal plane and range of a vector.
* ``path_error``: the error ``Ry(upsilon)^T Rz(gamma)^T (p - p0)`` in the frame
  of the straight path from ``p0`` to ``p1`` (Breivik and Fossen 2005).
* ``destination``: ``p0`` plus ``distance (cos(bearing), sin(bearing))`` in the
  north-east plane.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Definition 2.4, p. 39.
.. [2] Fossen, T. I. (2021). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*, 2nd ed. Wiley, Hoboken. The angle of attack and the sideslip angle, and
   the guidance chapter on the path-fixed frame (cited without equation numbers).
.. [3] Breivik, M. and Fossen, T. I. (2005). Principles of guidance-based path
   following in 2D and 3D. *Proc. 44th IEEE Conference on Decision and Control*,
   pp. 627-634: the path-fixed frame and its along-track, cross-track and
   vertical-track errors (cited without equation numbers).
.. [4] Groves, P. D. (2013). *Principles of GNSS, Inertial, and Multisensor
   Integrated Navigation Systems*, 2nd ed. Artech House, Boston. The azimuth and
   elevation of a line of sight (cited without equation numbers).
"""

from __future__ import annotations

from typing import Optional, overload

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations import frames as _frames
from more_transformations._shapes import as_float as _as_float, check_wrap as _check_wrap, planar_batch as _planar_batch, vector_batch as _vector_batch
from more_transformations.kernels.angles import (
    bearing_range as _bearing_range,
    course_of as _course_of,
    ssa as _ssa,
    ssa_deg as _ssa_deg,
    wrap_0_2pi as _wrap_0_2pi,
    wrap_0_360 as _wrap_0_360,
)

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


def _check_angle_unit(unit: str) -> None:
    if unit not in ("rad", "deg"):
        raise ValueError("Unit must be 'rad' or 'deg'.")


def _angle(x: ArrayLike) -> float | NDArray[np.float64]:
    """``x`` unchanged if it is a Python number or a numeric array, else a float array (``TypeError`` for a non-number)."""
    if isinstance(x, (int, float)) or (isinstance(x, np.ndarray) and x.dtype.kind in "fiub"):
        return x
    return _as_float(x)


@overload
def ssa(x: float, *, unit: str = "rad") -> float: ...


@overload
def ssa(x: Sequence[float], *, unit: str = "rad") -> NDArray[np.float64]: ...


@overload
def ssa(x: ArrayLike, *, unit: str = "rad") -> float | NDArray[np.float64]: ...


def ssa(x: ArrayLike, *, unit: str = "rad") -> float | NDArray[np.float64]:
    """Smallest signed angle, in (-pi, pi] or (-180, 180].

    Parameters
    ----------
    x : float or array_like, shape (N,)
        Angle.
    unit : {"rad", "deg"}, optional
        Unit of ``x`` and of the result.

    Returns
    -------
    float or numpy.ndarray
        The angle congruent to ``x`` in (-pi, pi] (``(-180, 180]`` for
        degrees); ``ssa(pi) = pi`` and ``ssa(-pi) = pi``. An angle already in
        range is returned unchanged, ``nan`` and ``inf`` give ``nan``.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    Notes
    -----
    In radians the result is the binary64 number nearest the exact
    ``x - 2 pi k`` for ``|x|`` below ``8.4e8``. The binary64 ``2 pi``,
    ``T = fl(2 pi)``, is ``2.449e-16`` below ``2 pi``; reducing by ``T``
    alone (as up to 1.1.1) is off by that much per period, more than half an
    ulp for every result below 4 in magnitude. So ``r = fmod(x, T)``
    (exact), a whole ``T`` is added or taken away (exact) to bring the exact
    value into range, and the remaining ``n (2 pi - T)`` is subtracted with
    ``2 pi - T`` in three parts and one final rounding (Cody and Waite 1980,
    [2]_). For ``|x| >= 8.4e8`` the reduction is by ``T`` alone. The binary64
    ``-pi`` gives ``pi``. The degree form uses the exact periods 180 and 360.

    References
    ----------
    .. [1] Fossen, T. I. (2021). *Handbook of Marine Craft Hydrodynamics and Motion
       Control*, 2nd ed. Wiley, Hoboken. Ch. 2 (the smallest signed angle).
    .. [2] Cody, W. J. and Waite, W. (1980). *Software Manual for the Elementary
       Functions*. Prentice-Hall, Englewood Cliffs. Ch. 8 (argument reduction).

    Examples
    --------
    The binary64 ``3 * pi / 2`` is not exactly ``3 pi / 2``; its smallest
    signed angle is ``fl(3 pi / 2) - 2 pi``, not ``-fl(pi) / 2``:

    >>> import numpy as np
    >>> from more_transformations import angles
    >>> float(angles.ssa(3 * np.pi / 2))
    -1.5707963267948968
    >>> float(angles.ssa(190.0, unit="deg"))
    -170.0
    """
    _check_angle_unit(unit)
    x = _angle(x)
    return _ssa(x) if unit == "rad" else _ssa_deg(x)


@overload
def wrap_0_2pi(x: float, *, unit: str = "rad") -> float: ...


@overload
def wrap_0_2pi(x: Sequence[float], *, unit: str = "rad") -> NDArray[np.float64]: ...


@overload
def wrap_0_2pi(x: ArrayLike, *, unit: str = "rad") -> float | NDArray[np.float64]: ...


def wrap_0_2pi(x: ArrayLike, *, unit: str = "rad") -> float | NDArray[np.float64]:
    """Angle in [0, 2 pi) or [0, 360).

    Parameters
    ----------
    x : float or array_like, shape (N,)
        Angle.
    unit : {"rad", "deg"}, optional
        Unit of ``x`` and of the result.

    Returns
    -------
    float or numpy.ndarray
        The angle congruent to ``x`` in ``[0, 2 pi)`` (``[0, 360)``), the
        binary64 number nearest the exact value, reduced as in ``ssa``. The
        binary64 ``2 pi`` lies below ``2 pi`` and is in the range
        (``wrap_0_2pi(fl(2 pi))`` is ``fl(2 pi)``); an exact value nearer
        ``2 pi`` (the same point as 0) than it gives 0, so a tiny negative
        angle gives 0. ``nan`` and ``inf`` give ``nan``.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    Examples
    --------
    >>> from more_transformations import angles
    >>> float(angles.wrap_0_2pi(-90.0, unit="deg"))
    270.0
    >>> float(angles.wrap_0_2pi(-1e-20))
    0.0
    """
    _check_angle_unit(unit)
    x = _angle(x)
    return _wrap_0_2pi(x) if unit == "rad" else _wrap_0_360(x)


@overload
def unwrap(x: float, previous: float, *, unit: str = "rad") -> float: ...


@overload
def unwrap(x: Sequence[float], previous: ArrayLike, *, unit: str = "rad") -> NDArray[np.float64]: ...


@overload
def unwrap(x: ArrayLike, previous: ArrayLike, *, unit: str = "rad") -> float | NDArray[np.float64]: ...


def unwrap(x: ArrayLike, previous: ArrayLike, *, unit: str = "rad") -> float | NDArray[np.float64]:
    """Continuous angle: the value congruent to ``x`` that lies within a half turn of ``previous``.

    ``previous + ssa(x - previous)``, so a sequence of wrapped angles becomes
    one without jumps of a full turn, one sample at a time (the
    sample-by-sample form of `numpy.unwrap`).

    Parameters
    ----------
    x : float or array_like, shape (N,)
        New angle.
    previous : float or array_like, shape (N,)
        Previous continuous angle; broadcast with ``x``.
    unit : {"rad", "deg"}, optional
        Unit of both angles and of the result.

    Returns
    -------
    float or numpy.ndarray
        The continuous angle.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    Examples
    --------
    >>> from more_transformations import angles
    >>> float(angles.unwrap(-179.0, 179.0, unit="deg"))
    181.0
    """
    x = _as_float(x)
    previous = _as_float(previous)
    return previous + ssa(x - previous, unit=unit)


def unwrap_sequence(x: ArrayLike, *, axis: int = -1, unit: str = "rad") -> NDArray[np.float64]:
    """Continuous angle sequence: wrapped angles without jumps of a full turn.

    The array form of `unwrap`. Every output is ``x[k]`` plus a multiple of
    the turn, and no step of the output is larger than half a turn in size.
    The first sample is unchanged.

    Parameters
    ----------
    x : array_like
        Wrapped angles in ``unit``, with at least one axis.
    axis : int, optional
        Axis of the sequence.
    unit : {"rad", "deg"}, optional
        Unit of ``x`` and of the result.

    Returns
    -------
    numpy.ndarray
        Array of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``, if ``x`` is a scalar, or if ``axis`` is out of range.

    Notes
    -----
    Each step ``dx[k] = x[k] - x[k-1]`` is corrected by ``ssa(dx[k]) - dx[k]``
    when ``|dx[k]|`` is at least half a turn and by 0 below it; the corrections
    are summed from the first step on and added to ``x`` (the structure of
    `numpy.unwrap`, which uses ``mod(dx + pi, 2 pi) - pi``). The step is wrapped
    with `ssa`, so a step of exactly ``-pi`` counts as ``+pi``: the output
    step is ``+pi`` where `numpy.unwrap` keeps ``-pi``. A step of ``+pi`` is
    kept. The result equals the repeated `unwrap` of each sample against the
    previous output, up to rounding of the sum.

    Examples
    --------
    >>> from more_transformations import angles
    >>> angles.unwrap_sequence([170.0, -170.0, -160.0], unit="deg")
    array([170., 190., 200.])
    """
    _check_angle_unit(unit)
    x = _as_float(x)
    if x.ndim == 0:
        raise ValueError("x must have at least one axis")
    half_turn = np.pi if unit == "rad" else 180.0
    dx = np.diff(x, axis=axis)  # raises AxisError (a ValueError) for an axis out of range
    correction = np.where(np.abs(dx) < half_turn, 0.0, ssa(dx, unit=unit) - dx)
    shifted = np.cumsum(correction, axis=axis)
    out = np.array(x, dtype=np.float64, copy=True)
    index = [slice(None)] * x.ndim
    index[axis] = slice(1, None)
    out[tuple(index)] = x[tuple(index)] + shifted
    return out


def circular_mean(
    x: ArrayLike,
    weights: Optional[ArrayLike] = None,
    *,
    axis: Optional[int] = None,
    signed_weights: bool = False,
) -> float | NDArray[np.float64]:
    """Circular (weighted) mean of angles, in radians.

    ``atan2(sum w sin a, sum w cos a)`` wrapped to (-pi, pi]. The weights are
    first divided by their largest magnitude (over ``axis``), which leaves the
    mean unchanged and keeps the sums finite for any finite weights. One mean per call:
    the angles along ``axis`` are the samples of that problem (``axis=-1`` of an array gives one mean
    per row).

    Parameters
    ----------
    x : array_like
        Angles [rad].
    weights : array_like, optional
        Weights, broadcast to ``x``; equal by default. They need not sum to 1.
        Non-negative unless ``signed_weights`` is true.
    axis : int, optional
        Axis to reduce, as in NumPy; ``None`` reduces all elements.
    signed_weights : bool, optional
        Accept weights of either sign, keyword only. The sigma-point weights
        of the unscented transform "can be positive or negative", and the
        statistics of a function of the state are the weighted sums of its
        values at the sigma points [2]_; the mean of an angle is then the
        ``atan2`` of the weighted sums of its sine and cosine.

    Returns
    -------
    float or numpy.ndarray
        The mean direction [rad]; a float when all elements are reduced.
        When the resultant length of the scaled weights is at most
        ``1e-12 * sum(|w|)`` (for example ``[0, pi]``), or all weights are
        zero, the direction is undefined and 0.0 is returned.

    Raises
    ------
    ValueError
        If a weight is negative and ``signed_weights`` is false.

    Notes
    -----
    The mean direction is the direction of the weighted resultant of the unit vectors
    ``(cos a, sin a)``, ``(sum w cos a, sum w sin a)``; its angle is the
    ``atan2`` of the two sums.

    References
    ----------
    .. [1] Mardia, K. V., Jupp, P. E. (2000). *Directional Statistics*. Wiley. Chapter 2.
    .. [2] Julier, S. J., Uhlmann, J. K. (2004). Unscented filtering and nonlinear estimation.
       *Proceedings of the IEEE*, 92(3), 401-422, sec. III-A, eqs. (8)-(9), p. 405.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import angles
    >>> round(angles.circular_mean([np.pi - 0.1, -np.pi + 0.1]), 12) == round(np.pi, 12)
    True
    >>> angles.circular_mean([0.0, np.pi])
    0.0
    """
    a = _as_float(x)
    w = np.ones_like(a) if weights is None else np.broadcast_to(_as_float(weights), a.shape)
    if not isinstance(signed_weights, bool):
        raise TypeError("signed_weights must be True or False")
    if not signed_weights and np.any(w < 0.0):
        raise ValueError("weights must be non-negative (signed_weights=True accepts either sign)")
    w_max = np.max(np.abs(w), axis=axis, keepdims=True)  # max(w) for non-negative weights
    w = np.divide(w, w_max, out=np.zeros(a.shape), where=w_max > 0.0)  # scale-free mean
    S = np.sum(w * np.sin(a), axis=axis)
    C = np.sum(w * np.cos(a), axis=axis)
    W = np.sum(np.abs(w), axis=axis)  # sum(w) for non-negative weights
    defined = np.hypot(S, C) > 1e-12 * W
    m = np.where(defined, _ssa(np.arctan2(S, C)), 0.0)  # (-pi, pi]
    return float(m) if m.ndim == 0 else m


def course_of(v: ArrayLike, *, frame: str = "NED", wrap: str = "signed") -> float | NDArray[np.float64]:
    """Course of a planar vector, clockwise from north, in (-pi, pi] [rad].

    Only the first two components are used. A zero vector, of either sign of
    zero, has no direction and gives 0.

    Parameters
    ----------
    v : array_like, shape (k,) or (N, k)
        Vector ``(n, e, ...)`` for ``frame="NED"`` and ``(e, n, ...)`` for
        ``"ENU"``; one vector per row for a 2-D array.
    frame : {"NED", "ENU"}, optional
        Frame of ``v``, in any case.
    wrap : {"signed", "positive"}, optional
        ``"signed"`` gives the course in (-pi, pi], ``"positive"`` the same
        direction in [0, 2 pi).

    Returns
    -------
    float or numpy.ndarray
        Course [rad]; a float for a 1-D input, shape (N,) for an (N, k) input.

    Raises
    ------
    ValueError
        If ``frame`` is neither ``"NED"`` nor ``"ENU"``, or ``wrap`` is neither ``"signed"`` nor ``"positive"``.

    Notes
    -----
    Applied to the horizontal body velocity ``(u, v)`` (forward, starboard) with ``frame="NED"``, the first two
    components play the roles of north and east, so the result is ``atan2(v, u)``, the angle of the velocity from
    the body x axis, positive to starboard: the crab angle for the velocity over ground, the sideslip angle in the
    horizontal plane for the velocity through the water (Fossen 2021, the definitions of the crab angle and of the
    sideslip angle, no equation number).

    References
    ----------
    .. [1] Fossen (2011), Definition 2.4, p. 39.
    .. [2] Fossen (2021), the crab angle and the sideslip angle (no equation number).

    Examples
    --------
    >>> from more_transformations import angles
    >>> round(float(angles.course_of([0.0, 1.0])), 6)
    1.570796
    >>> round(float(angles.course_of([1.0, 0.0], frame="ENU")), 6)
    1.570796
    >>> round(float(angles.course_of([0.0, -1.0], wrap="positive")), 6)
    4.712389
    """
    _check_wrap(wrap)
    v = _planar_batch(v, "v")
    i_n, i_e = (0, 1) if _frames.frame_name(frame) == "NED" else (1, 0)
    course = _course_of(v[..., i_n], v[..., i_e])
    return course if wrap == "signed" else _wrap_0_2pi(course)


def bearing_and_range(
    p: ArrayLike, p0: ArrayLike, *, frame: str = "NED", wrap: str = "signed"
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Planar bearing and horizontal range of a point seen from a reference.

    The vertical component is ignored.

    Parameters
    ----------
    p : array_like, shape (k,) or (N, k)
        The point in the local frame ``frame``: ``(n, e, ...)`` for ``"NED"``,
        ``(e, n, ...)`` for ``"ENU"`` [m].
    p0 : array_like, shape (k,) or (N, k)
        The reference, in the same frame; broadcast against ``p``.
    frame : {"NED", "ENU"}, optional
        Frame of the points, in any case.
    wrap : {"signed", "positive"}, optional
        ``"signed"`` gives the bearing in (-pi, pi], ``"positive"`` in [0, 2 pi).

    Returns
    -------
    bearing, range : float or numpy.ndarray, shape (N,)
        Bearing [rad], clockwise from north, in (-pi, pi] (``wrap="signed"``) or [0, 2 pi);
        horizontal range [m], computed by ``hypot`` without overflow of the squares.

    Raises
    ------
    ValueError
        If ``frame`` is neither ``"NED"`` nor ``"ENU"``, or ``wrap`` is neither ``"signed"`` nor ``"positive"``.

    References
    ----------
    .. [1] Fossen (2011), Definition 2.4, p. 39.

    Examples
    --------
    >>> from more_transformations import angles
    >>> bearing, rng = angles.bearing_and_range([3.0, 4.0], [0.0, 0.0])
    >>> round(float(bearing), 6), float(rng)
    (0.927295, 5.0)
    """
    _check_wrap(wrap)
    d = _planar_batch(p, "p") - _planar_batch(p0, "p0")
    i_n, i_e = (0, 1) if _frames.frame_name(frame) == "NED" else (1, 0)
    bearing, rng = _bearing_range(d[..., i_n], d[..., i_e])
    return (bearing if wrap == "signed" else _wrap_0_2pi(bearing)), rng



def _ned_components(v: NDArray[np.float64], frame: str) -> list[NDArray[np.float64]]:
    """Components ``[n, e, d]`` (or ``[n, e]`` for two components) of ``v``, given in ``frame``."""
    comp = [v[..., i] for i in range(v.shape[-1])]
    if _frames.frame_name(frame) == "NED":
        return comp
    return [comp[1], comp[0]] + ([-comp[2]] if len(comp) == 3 else [])


def flow_angles(
    v: ArrayLike,
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Speed, angle of attack and sideslip angle of a body velocity.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Body velocity ``(u, v, w)`` [m/s].

    Returns
    -------
    speed, alpha, beta : float or numpy.ndarray, shape (N,)
        ``U = |v|`` [m/s], the angle of attack ``alpha = atan2(w, u)`` in (-pi, pi] and the
        sideslip angle ``beta = asin(v / U)`` in [-pi/2, pi/2] [rad]. For a zero velocity
        ``alpha = beta = 0``.

    Raises
    ------
    ValueError
        If ``v`` does not have 3 components on its last axis.
    TypeError
        If ``v`` is not a number or a sequence of numbers.

    Notes
    -----
    The velocity of the body relative to the fluid is ``(u, v, w) = U (cos alpha cos beta, sin beta,
    sin alpha cos beta)``; inverting it gives the three results, and `from_flow_angles` is the
    forward map. Since ``cos beta >= 0`` the pair ``(alpha, beta)`` is unique for ``U > 0``
    (Fossen 2021, the angle of attack and the sideslip angle, no equation number).

    References
    ----------
    .. [1] Fossen (2021), the angle of attack and the sideslip angle (no equation number).

    Examples
    --------
    >>> from more_transformations import angles
    >>> speed, alpha, beta = angles.flow_angles([1.0, 0.0, 1.0])
    >>> round(float(speed), 6), round(float(alpha), 6), float(beta)
    (1.414214, 0.785398, 0.0)
    """
    v = _vector_batch(v, 3, "v")
    speed = np.sqrt((v * v).sum(axis=-1))
    alpha = np.where(speed > 0.0, _ssa(np.arctan2(v[..., 2], v[..., 0])), 0.0)[()]  # 0 for a zero velocity of either sign of zero
    ratio = np.divide(v[..., 1], speed, out=np.zeros(speed.shape), where=speed > 0.0)
    return speed, alpha, np.arcsin(np.clip(ratio, -1.0, 1.0))


def from_flow_angles(speed: ArrayLike, alpha: ArrayLike, beta: ArrayLike) -> NDArray[np.float64]:
    """Body velocity of a speed, an angle of attack and a sideslip angle.

    The inverse of `flow_angles`. With the speed of a current and its angles this builds a current
    vector in the body frame.

    Parameters
    ----------
    speed : float or array_like, shape (N,)
        Speed [m/s].
    alpha, beta : float or array_like, shape (N,)
        Angle of attack and sideslip angle [rad]; broadcast with ``speed``.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``(u, v, w) = U (cos alpha cos beta, sin beta, sin alpha cos beta)`` [m/s].

    Raises
    ------
    ValueError
        If the arguments cannot be broadcast together.
    TypeError
        If an argument is not a number.

    References
    ----------
    .. [1] Fossen (2021), the angle of attack and the sideslip angle (no equation number).

    Examples
    --------
    >>> from more_transformations import angles
    >>> angles.from_flow_angles(2.0, 0.0, 0.0)
    array([2., 0., 0.])
    """
    U, a, b = np.broadcast_arrays(*(_as_float(x) for x in (speed, alpha, beta)))
    return np.stack([U * np.cos(a) * np.cos(b), U * np.sin(b), U * np.sin(a) * np.cos(b)], axis=-1)


def azimuth_elevation(
    v: ArrayLike, *, frame: str = "NED"
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Azimuth, elevation and range of a vector.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector ``(n, e, d)`` for ``frame="NED"``, ``(e, n, u)`` for ``"ENU"`` [m].
    frame : {"NED", "ENU"}, optional
        Frame of ``v``, in any case.

    Returns
    -------
    azimuth, elevation, range : float or numpy.ndarray, shape (N,)
        Azimuth [rad], clockwise from north, in (-pi, pi] (0 for a vertical or zero vector);
        elevation [rad], positive up, in [-pi/2, pi/2]; range ``|v|`` [m].

    Raises
    ------
    ValueError
        If ``frame`` is neither ``"NED"`` nor ``"ENU"``, or ``v`` does not have 3 components.
    TypeError
        If ``v`` is not a number or a sequence of numbers.

    Notes
    -----
    With the horizontal components ``n``, ``e`` and the upward component ``u`` (``u = -d`` in NED),
    ``azimuth = atan2(e, n)``, ``elevation = atan2(u, sqrt(n^2 + e^2))`` and ``range = |v|``
    (Groves 2013, the azimuth and elevation of a line of sight, no equation number).

    References
    ----------
    .. [1] Groves (2013), the azimuth and elevation of a line of sight (no equation number).

    Examples
    --------
    >>> from more_transformations import angles
    >>> az, el, rng = angles.azimuth_elevation([0.0, 3.0, -4.0])
    >>> round(float(az), 6), round(float(el), 6), float(rng)
    (1.570796, 0.927295, 5.0)
    """
    v = _vector_batch(v, 3, "v")
    n, e, d = _ned_components(v, frame)
    return _course_of(n, e), np.arctan2(-d, np.hypot(n, e)), np.sqrt((v * v).sum(axis=-1))


def from_azimuth_elevation(
    azimuth: ArrayLike, elevation: ArrayLike, range: ArrayLike, *, frame: str = "NED"
) -> NDArray[np.float64]:
    """Vector of an azimuth, an elevation and a range, the inverse of `azimuth_elevation`.

    Parameters
    ----------
    azimuth : float or array_like, shape (N,)
        Azimuth, clockwise from north [rad].
    elevation : float or array_like, shape (N,)
        Elevation, positive up [rad].
    range : float or array_like, shape (N,)
        Length of the vector [m].
    frame : {"NED", "ENU"}, optional
        Frame of the result, in any case.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``(n, e, d)`` for ``"NED"``, ``(e, n, u)`` for ``"ENU"`` [m], with
        ``n = r cos(el) cos(az)``, ``e = r cos(el) sin(az)``, ``u = r sin(el)`` and ``d = -u``.

    Raises
    ------
    ValueError
        If ``frame`` is neither ``"NED"`` nor ``"ENU"``, or the arguments cannot be broadcast together.
    TypeError
        If an argument is not a number.

    References
    ----------
    .. [1] Groves (2013), the azimuth and elevation of a line of sight (no equation number).

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import angles
    >>> angles.from_azimuth_elevation(np.pi / 2, 0.0, 2.0).round(6) + 0.0
    array([0., 2., 0.])
    """
    ned = _frames.frame_name(frame) == "NED"
    az, el, r = np.broadcast_arrays(*(_as_float(x) for x in (azimuth, elevation, range)))
    n, e, u = r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)
    return np.stack([n, e, -u] if ned else [e, n, u], axis=-1)


def path_error(
    p: ArrayLike, p0: ArrayLike, p1: ArrayLike, *, frame: str = "NED"
) -> tuple[float | NDArray[np.float64], ...]:
    """Along-track, cross-track and vertical-track error of a point relative to a straight path.

    Parameters
    ----------
    p : array_like, shape (k,) or (N, k), with k = 2 or 3
        The point in the frame ``frame``: ``(n, e[, d])`` for ``"NED"``, ``(e, n[, u])`` for ``"ENU"`` [m].
    p0, p1 : array_like, shape (k,) or (N, k)
        The start and the end of the path, in the same frame and with the same k; broadcast against ``p``.
    frame : {"NED", "ENU"}, optional
        Frame of the points, in any case.

    Returns
    -------
    tuple of float or numpy.ndarray, shape (N,)
        ``(along, cross)`` for two components, ``(along, cross, vertical)`` for three [m]. ``along``
        is the distance of the point from the start along the path (negative before the start),
        ``cross`` the distance to the right of the direction of travel, and ``vertical`` the
        distance below the path, normal to it. The results do not depend on the ``frame``, which
        only fixes the order of the input components.

    Raises
    ------
    ValueError
        If ``p0`` equals ``p1`` (the path has no direction), ``frame`` is neither ``"NED"`` nor
        ``"ENU"``, or the points do not have the same 2 or 3 components.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    The path-fixed frame has its x axis along the path, with the azimuth ``gamma = atan2(e1 - e0, n1 - n0)``
    and the elevation angle ``upsilon = atan2(-(d1 - d0), hypot(n1 - n0, e1 - e0))``; the error of
    the point in that frame is ``Ry(upsilon)^T Rz(gamma)^T (p - p0)`` (Breivik and Fossen 2005,
    the path-fixed frame and its tracking errors, no equation number). For two components the
    elevation is 0 and the error is ``(cos(gamma) dn + sin(gamma) de, -sin(gamma) dn + cos(gamma) de)``.
    The cosines and sines are formed from the ratios of the path components, so no angle is computed;
    a path that is vertical has the azimuth 0.

    References
    ----------
    .. [1] Breivik and Fossen (2005), the path-fixed frame (no equation number).
    .. [2] Fossen (2021), the guidance chapter on path following (no equation number).

    Examples
    --------
    >>> from more_transformations import angles
    >>> along, cross = angles.path_error([1.0, 2.0], [0.0, 0.0], [10.0, 0.0])
    >>> float(along), float(cross)
    (1.0, 2.0)
    """
    p = _vector_batch(p, (2, 3), "p")
    p0 = _vector_batch(p0, (2, 3), "p0")
    p1 = _vector_batch(p1, (2, 3), "p1")
    if not p.shape[-1] == p0.shape[-1] == p1.shape[-1]:
        raise ValueError("p, p0 and p1 must have the same number of components")
    three = p.shape[-1] == 3
    pn, p0n, p1n = (_ned_components(x, frame) for x in (p, p0, p1))
    t = [b - a for a, b in zip(p0n, p1n)]
    d = [x - a for x, a in zip(pn, p0n)]
    horizontal = np.hypot(t[0], t[1])
    length = np.sqrt(sum(c * c for c in t))
    if np.any(length == 0.0):
        raise ValueError("p0 and p1 coincide: the path has no direction")
    flat = horizontal == 0.0
    safe = np.where(flat, 1.0, horizontal)
    cg = np.where(flat, 1.0, t[0] / safe)  # cos(gamma) and sin(gamma) of the path azimuth
    sg = np.where(flat, 0.0, t[1] / safe)
    x1 = cg * d[0] + sg * d[1]  # Rz(gamma)^T (p - p0)
    y1 = -sg * d[0] + cg * d[1]
    if not three:
        return x1, y1
    cu, su = horizontal / length, -t[2] / length  # cos(upsilon) and sin(upsilon) of the path elevation
    return cu * x1 - su * d[2], y1, su * x1 + cu * d[2]  # Ry(upsilon)^T [x1, y1, d_down]


def destination(
    p0: ArrayLike, bearing: ArrayLike, distance: ArrayLike, *, frame: str = "NED"
) -> NDArray[np.float64]:
    """Point reached from ``p0`` along a bearing for a distance, in the local plane.

    The planar twin of `more_transformations.geodesic.destination`.

    Parameters
    ----------
    p0 : array_like, shape (k,) or (N, k), with k = 2 or 3
        Start point in the frame ``frame``: ``(n, e[, d])`` for ``"NED"``, ``(e, n[, u])`` for ``"ENU"`` [m].
    bearing : float or array_like, shape (N,)
        Bearing, clockwise from north [rad].
    distance : float or array_like, shape (N,)
        Horizontal distance [m]; negative runs backwards.
    frame : {"NED", "ENU"}, optional
        Frame of ``p0`` and of the result, in any case.

    Returns
    -------
    numpy.ndarray, shape (k,) or (N, k)
        The point, with the vertical component of ``p0`` unchanged.

    Raises
    ------
    ValueError
        If ``frame`` is neither ``"NED"`` nor ``"ENU"``, or the arguments cannot be broadcast together.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    ``n = n0 + distance cos(bearing)`` and ``e = e0 + distance sin(bearing)``: the inverse of the
    bearing of Fossen (2011), Definition 2.4, p. 39 (`bearing_and_range`).

    References
    ----------
    .. [1] Fossen (2011), Definition 2.4, p. 39.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import angles
    >>> angles.destination([1.0, 1.0], np.pi / 2, 10.0).round(6)
    array([ 1., 11.])
    """
    p0 = _vector_batch(p0, (2, 3), "p0")
    i_n, i_e = (0, 1) if _frames.frame_name(frame) == "NED" else (1, 0)
    brg, dist = np.broadcast_arrays(_as_float(bearing), _as_float(distance))
    shape = np.broadcast_shapes(p0.shape[:-1], brg.shape)
    out = np.array(np.broadcast_to(p0, shape + (p0.shape[-1],)))
    out[..., i_n] += dist * np.cos(brg)
    out[..., i_e] += dist * np.sin(brg)
    return out


class Angles:
    """Namespace of the functions of `more_transformations.angles`."""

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
