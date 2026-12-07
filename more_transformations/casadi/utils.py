"""Input conversion and angle-wrapping helpers shared by the CasADi modules.

These are not transformations and are outside the rule that mirrors the NumPy
layer. ``as_vector``, ``as_matrix`` and ``floor_mod`` are public; the rest is
private to the subpackage.

Every function accepts ``SX``, ``MX``, ``DM``, plain numbers and (nested)
sequences. A NumPy array is accepted through its ``tolist()`` method, so NumPy
is never imported here.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.constants import DEG as _DEG
# the reduction constants (2 pi in parts), shared with the kernels
from more_transformations.kernels import angles as _KA

if TYPE_CHECKING:
    from typing import Any, TypeAlias

    # What the layer returns (``Casadi``) and accepts (``CasadiLike``): ``SX``, ``MX`` or
    # ``DM``; the second also numbers, (nested) sequences and NumPy arrays, which the
    # functions convert on entry. Both are ``Any`` for the checker: a union of the three
    # classes makes every mixed expression an error, although the functions fix the
    # class of the result at run time from the class of the arguments.
    Casadi: TypeAlias = Any
    CasadiLike: TypeAlias = Any

__all__ = ["as_vector", "as_matrix", "floor_mod"]

_CASADI_TYPES = (ca.SX, ca.MX, ca.DM)


def _plain(x: CasadiLike) -> Casadi:
    """NumPy arrays and scalars as nested lists and Python numbers; anything else unchanged."""
    return x.tolist() if hasattr(x, "tolist") and not isinstance(x, _CASADI_TYPES) else x


def _number(x: CasadiLike) -> float:
    """``x`` as a float: ``TypeError`` for a value that is not a real number (``None``, a string, a complex number, an
    object), ``ValueError`` for a sequence or an array of more than one element."""
    if isinstance(x, (str, bytes, complex)) or x is None:
        raise TypeError(f"expected a real number, got {type(x).__name__}")
    try:
        return float(x)
    except (TypeError, ValueError):
        raise
    except Exception as exc:  # noqa: BLE001 - a backend failure for a non-scalar object
        raise ValueError(f"expected a single real number, got {type(x).__name__}") from exc


def _element(x: CasadiLike) -> Casadi:
    """A CasADi object as is, anything else as a float (``TypeError`` or ``ValueError`` if it is not a number)."""
    return x if isinstance(x, _CASADI_TYPES) else _number(x)


def as_vector(v: CasadiLike) -> Casadi:
    """Column vector from a CasADi object, a number or a (nested) sequence.

    Parameters
    ----------
    v : SX, MX, DM, float, sequence or numpy.ndarray
        A nested sequence or array is flattened row by row. A row vector is
        transposed to a column.

    Returns
    -------
    SX, MX or DM
        Column vector; a number gives a 1x1 ``DM``.

    Raises
    ------
    ValueError
        If ``v`` is a matrix (more than one row and more than one column) or
        its rows differ in length, or if an element cannot be converted to a
        number.
    TypeError
        If ``v`` or an element is of a type that is not a number.
    """
    v = _plain(v)
    if isinstance(v, _CASADI_TYPES):
        if v.shape[0] > 1 and v.shape[1] > 1:
            raise ValueError(f"a vector is expected, got a matrix of shape {v.shape}")
        return v.T if (v.shape[0] == 1 and v.shape[1] > 1) else v
    if isinstance(v, (list, tuple)):
        items = [_plain(item) for item in v]
        if any(isinstance(item, (list, tuple)) for item in items):
            if not all(isinstance(item, (list, tuple)) for item in items):
                raise ValueError("a vector is expected, got a sequence of mixed numbers and sequences")
            if len(items) > 1 and any(len(item) != 1 for item in items):
                raise ValueError("a vector is expected, got a matrix as a nested sequence")
            items = [_plain(i) for item in items for i in item]
        flat: list[Casadi] = [_element(item) for item in items]
        return ca.vertcat(*flat) if flat else ca.DM(0, 1)
    return ca.DM(_number(v))


def as_matrix(M: CasadiLike) -> Casadi:
    """Matrix from a CasADi object, a nested sequence (rows) or a flat sequence (a column).

    Parameters
    ----------
    M : SX, MX, DM, float, sequence or numpy.ndarray

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError
        If an element cannot be converted to a number or the rows of a nested
        sequence have different lengths.
    TypeError
        If ``M`` or an element is of a type that is not a number.
    """
    M = _plain(M)
    if isinstance(M, _CASADI_TYPES):
        return M
    if isinstance(M, (list, tuple)):
        M = [_plain(row) for row in M]
        if any(isinstance(row, (list, tuple)) for row in M):
            rows = [row if isinstance(row, (list, tuple)) else [row] for row in M]
            if len({len(row) for row in rows}) != 1:
                raise ValueError("the rows of a nested sequence must have the same length")
            return ca.vertcat(*[ca.horzcat(*[_element(_plain(x)) for x in row]) for row in rows])
        return ca.vertcat(*[_element(x) for x in M]) if M else ca.DM(0, 1)
    return ca.DM(_number(M))


def floor_mod(a: CasadiLike, m: CasadiLike) -> Casadi:
    """``a`` modulo ``m`` with the sign of ``m``, as NumPy ``%``.

    ``r = fmod(a, m)``, plus ``m`` where ``r`` is not zero and has the sign
    opposite to ``m``. ``m = 0`` gives ``nan``.

    Parameters
    ----------
    a, m : SX, MX, DM or float

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError
        If ``a`` and ``m`` have shapes that cannot be combined element by element.
    TypeError
        If ``a`` or ``m`` is of a type that is not a number.
    """
    a, m = _elementwise(a, m)
    r = ca.fmod(a, m)
    return r + m * (ca.sign(r) * ca.sign(m) < 0)


def _shape_of(x: CasadiLike) -> Casadi:
    return x.shape if isinstance(x, _CASADI_TYPES) else (1, 1)


def _elementwise(a: CasadiLike, m: CasadiLike) -> tuple[Casadi, Casadi]:
    """Both operands as numbers or CasADi objects of one shape, or one of them a scalar."""
    a = as_matrix(a) if isinstance(_plain(a), (list, tuple)) else a
    m = as_matrix(m) if isinstance(_plain(m), (list, tuple)) else m
    a, m = _plain(a), _plain(m)
    for x in (a, m):
        if not isinstance(x, _CASADI_TYPES):
            _number(x)  # TypeError or ValueError for a non-number
    sa, sm = _shape_of(a), _shape_of(m)
    if sa != sm and sa != (1, 1) and sm != (1, 1):
        raise ValueError(f"operands of shapes {sa} and {sm} cannot be combined element by element")
    return a, m


def _same_shape(
    a: CasadiLike, b: CasadiLike, name_a: str = "a", name_b: str = "b"
) -> tuple[Casadi, Casadi]:
    """Both CasADi operands, if their shapes agree or one of them is a scalar (``ValueError`` otherwise)."""
    if a.shape != b.shape and a.shape != (1, 1) and b.shape != (1, 1):
        raise ValueError(f"{name_a} and {name_b} must have the same shape, got {a.shape} and {b.shape}")
    return a, b


def _scalar(x: CasadiLike, name: str = "x") -> Casadi:
    """One number or one 1x1 CasADi object (``ValueError`` for any other shape, ``TypeError`` for a non-number)."""
    x = _plain(x)
    if isinstance(x, _CASADI_TYPES):
        if x.shape != (1, 1):
            raise ValueError(f"{name} must be a scalar, got shape {x.shape}")
        return x
    if isinstance(x, (list, tuple)):
        raise ValueError(f"{name} must be a scalar, got a sequence of length {len(x)}")
    return x if isinstance(x, (int, float)) else _number(x)


def _finite_scalar(x: CasadiLike, name: str = "x") -> Casadi:
    """`_scalar` that also refuses an infinite or NaN number; a symbolic scalar is accepted as it is."""
    x = _scalar(x, name)
    if not isinstance(x, (ca.SX, ca.MX)) and not math.isfinite(float(x)):
        raise ValueError(f"{name} must be finite, got {float(x)}")
    return x


def _tolerance(x: CasadiLike, name: str = "tol") -> Casadi:
    """`_finite_scalar` that also refuses a negative number; a symbolic scalar is accepted as it is."""
    x = _finite_scalar(x, name)
    if not isinstance(x, (ca.SX, ca.MX)) and float(x) < 0.0:
        raise ValueError(f"{name} must be >= 0, got {float(x)}")
    return x


def _text(x: object, name: str = "x") -> str:
    """``x`` itself if it is a ``str``; ``TypeError`` otherwise."""
    if not isinstance(x, str):
        raise TypeError(f"{name} must be a str, got {type(x).__name__}")
    return x


def _positive_integer(x: object, name: str = "x") -> int:
    """`_integer` of at least 1 (``ValueError`` below 1)."""
    v = _integer(x, name)
    if v < 1:
        raise ValueError(f"{name} must be a positive integer, got {v}")
    return v


def _non_negative_integer(x: object, name: str = "x") -> int:
    """`_integer` of at least 0 (``ValueError`` below 0)."""
    v = _integer(x, name)
    if v < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {v}")
    return v


def _flag(x: object, name: str = "x") -> bool:
    """``x`` if it is a ``bool`` (a NumPy ``bool_`` included); ``TypeError`` otherwise."""
    if not (isinstance(x, bool) or type(x).__name__ == "bool_"):
        raise TypeError(f"{name} must be a bool, got {type(x).__name__}")
    return bool(x)


def _integer(x: object, name: str = "x") -> int:
    """``x`` as an ``int`` if it is an integer, not a ``bool``; ``TypeError`` otherwise."""
    if isinstance(x, bool) or not hasattr(x, "__index__"):
        raise TypeError(f"{name} must be an integer, got {type(x).__name__}")
    return int(x)


def _scalars(**named: CasadiLike) -> tuple[Casadi, ...]:
    """Each keyword argument checked by `_scalar` under its own name; the tuple of results, in order."""
    return tuple(_scalar(x, name) for name, x in named.items())


def _vec(x: CasadiLike, n: int | tuple[int, ...], name: str = "x") -> Casadi:
    """Column vector of ``n`` elements, or of one of the sizes in the tuple ``n`` (``ValueError`` otherwise)."""
    v = as_vector(x)
    sizes = n if isinstance(n, tuple) else (n,)
    if v.shape[1] != 1 or v.shape[0] not in sizes:
        wanted = " or ".join(map(str, sizes))
        raise ValueError(f"{name} must have {wanted} elements, got shape {v.shape}")
    return v


def _mat(x: CasadiLike, rows: int, cols: int, name: str = "x") -> Casadi:
    """Matrix of shape (rows, cols) (``ValueError`` for any other shape)."""
    M = as_matrix(x)
    if M.shape != (rows, cols):
        raise ValueError(f"{name} must have shape ({rows}, {cols}), got {M.shape}")
    return M


def _square(x: CasadiLike, name: str = "M") -> Casadi:
    """Square matrix (``ValueError`` for any other shape)."""
    M = as_matrix(x)
    if M.shape[0] != M.shape[1]:
        raise ValueError(f"{name} must be square, got shape {M.shape}")
    return M


def _check_unit(unit: str) -> None:
    if unit not in ("deg", "rad"):
        raise ValueError("Unit must be 'deg' or 'rad'.")


def _real(x: CasadiLike) -> Casadi:
    """A CasADi object as is, a sequence as a matrix, anything else as a float (``TypeError`` for a non-number)."""
    x = _plain(x)
    if isinstance(x, _CASADI_TYPES):
        return x
    return as_matrix(x) if isinstance(x, (list, tuple)) else _number(x)


def _to_rad(angle: CasadiLike, unit: str) -> Casadi:
    """Angle in ``unit`` to radians."""
    _check_unit(unit)
    angle = _real(angle)
    return angle * _DEG if unit == "deg" else angle


def _from_rad(angle: CasadiLike, unit: str) -> Casadi:
    """Angle in radians to ``unit``."""
    _check_unit(unit)
    angle = _real(angle)
    return angle / _DEG if unit == "deg" else angle


def _held(x: CasadiLike) -> Casadi:
    """``x`` itself, as a node CasADi's expression simplification does not see through.

    ``fmod(x, 1e300)`` is exact for ``|x| < 1e300`` and keeps ``-0.0`` and ``nan``. An error-free
    two-sum ``s = a + b``, ``e = b - (s - a)`` is algebraically zero, and CasADi would otherwise
    fold ``e`` to 0 in a symbolic (SX or MX) expression.
    """
    return ca.fmod(x, 1e300)


def _wrap_pm_pi(x: CasadiLike) -> Casadi:
    """Wrap to (-pi, pi]: the twin of ``kernels.angles.ssa``, the reduction by the true 2 pi in
    parts (Cody and Waite 1980), the same operations in the same order with the kernel's
    constants."""
    r = ca.fmod(x, _KA._T_HI)
    q = ca.floor((x - r) / _KA._T_HI + 0.5)  # an integer to within rounding, as rint's
    small = ca.fabs(q) < _KA._Q_EXACT
    qs = q * small
    lo = 0.5 * small * _KA._T_LO
    up = (r - _KA._PI_HI) > qs * _KA._T_LO + lo
    c = ((r + _KA._PI_HI) <= qs * _KA._T_LO - lo) * 1.0 - up * 1.0
    r = r - (0.0 - c * _KA._T_HI)
    n = (q - c) * small + 0.0
    p1 = n * _KA._L1
    s = _held(r - p1)  # error-free two-sums, held from simplification
    b = _held(s - r)
    e = (r - (s - b)) - (p1 + b)
    p2 = n * _KA._L2
    s2 = _held(s - p2)
    b2 = _held(s2 - s)
    e2 = (s - (s2 - b2)) - (p2 + b2)
    tail = ((n * _KA._L3 - e) - e2) + 0.0  # as in the kernel
    v = _held(s2 - tail)
    d = (s2 - v) - tail
    at = (v == -_KA._PI_HI) * 1.0
    to_pi = at * (d < _KA._MINUS_PI_SPLIT)
    return v - (0.0 - (to_pi * _KA._T_HI + (at - to_pi) * _KA._U_PI))


def _wrap_pm_180(x: CasadiLike) -> Casadi:
    """Wrap degrees to (-180, 180]."""
    r = ca.fmod(x, 360.0)
    r = r + (r <= -180.0) * 360.0
    return r - (r > 180.0) * 360.0


def _wrap_0_2pi(x: CasadiLike) -> Casadi:
    """Wrap to [0, 2 pi): the twin of ``kernels.angles.wrap_0_2pi`` (the same operations, the
    kernel's constants); a tiny negative angle gives 0."""
    r = ca.fmod(x, _KA._T_HI)
    q = ca.floor((x - r) / _KA._T_HI + 0.5)
    small = ca.fabs(q) < _KA._Q_EXACT
    qs = q * small
    c = (r < qs * _KA._T_LO) * 1.0
    a = c * _KA._T_HI
    s0 = _held(a + r)  # error-free two-sums, held from simplification
    e0 = r - (s0 - a)
    n = (qs - c) * small
    p1 = n * _KA._L1
    s1 = _held(s0 - p1)
    b = _held(s1 - s0)
    e1 = (s0 - (s1 - b)) - (p1 + b)
    p2 = n * _KA._L2
    s = _held(s1 - p2)
    b2 = _held(s - s1)
    e2 = (s1 - (s - b2)) - (p2 + b2)
    tail = ((n * _KA._L3 - e1) - e0) - e2
    v = s - tail
    near = (((s - _KA._T_HI) - tail) > 0.5 * _KA._T_LO) * small
    near_two_pi = near + (s0 >= _KA._T_HI) * (1.0 - small)
    return (v + 0.0) * (1.0 - near_two_pi)


def _wrap_0_360(x: CasadiLike) -> Casadi:
    """Wrap degrees to [0, 360)."""
    r = ca.fmod(x, 360.0)
    r = r + (r < 0) * 360.0
    return (r + 0.0) * (r < 360.0)


def _check_wrap(wrap: str) -> str:
    """``wrap`` itself if it is ``"signed"`` or ``"positive"`` (``ValueError`` otherwise, ``TypeError`` for a non-string)."""
    if not isinstance(wrap, str):
        raise TypeError(f"wrap must be 'signed' or 'positive', got {wrap!r}")
    if wrap not in ("signed", "positive"):
        raise ValueError(f"wrap must be 'signed' or 'positive', got {wrap!r}")
    return wrap


def _frame_name(frame: str) -> str:
    """``"NED"`` or ``"ENU"`` (any case), else ``ValueError``."""
    name = frame.strip().upper() if isinstance(frame, str) else None
    if name not in ("NED", "ENU"):
        raise ValueError(f"frame must be 'NED' or 'ENU' (any case), got {frame!r}")
    return name
