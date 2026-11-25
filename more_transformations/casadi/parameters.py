"""
Named parameters of a CasADi block: declaration, checking, freezing and
merging.

A block of a model library is one ``ca.Function`` whose inputs are the
state (by name) and **one named input per declared parameter**, and whose
outputs are named. This module is the shared machinery around such a block:

* ``Parameter`` declares one parameter: name, shape, SI unit, meaning and
  admissible range. The declaration is the single description of the
  parameter: the block builds its symbols from it (``symbols``), the plugin
  boundary checks numbers against it (``check_values``).
* ``check_values`` turns plain numbers (floats, nested lists, numpy arrays,
  ``ca.DM``) into ``ca.DM`` of the declared shape and refuses a missing,
  unset, unknown, misshapen, non-finite or out-of-range value, naming the
  parameter and its unit.
* ``unset`` and ``is_unset`` are the marker of a value a composition must
  still supply: the empty list ``[]``. A plugin declares it as the default of
  every vehicle or device number, so the type carries no vehicle's numbers;
  ``check_values`` counts an unset value as missing. The empty list is the
  marker because it is the one plain value that a plugin registry, a part file
  rewritten by its tooling and a C++ reader all carry unchanged (NaN and
  ``None`` do not survive them); an empty list is therefore never a valid
  value of any declared parameter. A convention of this library, no source
  equation.
* ``freeze`` calls the block once with the checked numbers and returns a
  function of the remaining inputs only (names kept): the constant graph a
  plugin carries. Declaring fewer parameters than the block has leaves the
  others as inputs (identification of one parameter, gradients through
  CasADi).
* ``compose`` merges the declarations of several blocks: a name shared by
  two blocks is one physical quantity, so unit and shape must agree; the
  admissible range is the intersection of both.
* ``check_symmetric_positive_definite`` is the invariant check of a mass
  matrix output, by name.

Pure CasADi and the standard library: no numpy is imported (a numpy array
is accepted through its ``tolist()`` method).

Equations (keys in References):

* The mass matrix of a marine craft is symmetric positive definite:
  ``M_RB = M_RB^T > 0`` (Fossen 2011, Property 3.1, eq. 3.43, p. 52) and
  ``M = M_RB + M_A, M = M^T > 0`` (Fossen 2011, Sec. 7.5.2, p. 171).
* The test of positive definiteness is the Cholesky factorization
  ``M = L L^T`` with every pivot ``L_jj^2 > 0``. It is a numerical method,
  not an equation of a cited source; the argument is given in words in
  ``check_symmetric_positive_definite``.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*, 1st ed. John Wiley & Sons, Chichester. Ch. 3, Property 3.1, eq. 3.43,
   p. 52; Ch. 7, Sec. 7.5.2, p. 171.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import casadi as ca

from more_transformations.casadi.utils import _finite_scalar, _flag, _text, _tolerance

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike

__all__ = [
    "Parameter",
    "unset",
    "is_unset",
    "symbols",
    "check_values",
    "freeze",
    "compose",
    "check_symmetric_positive_definite",
]

_CASADI_SYMBOLIC = (ca.SX, ca.MX)

_FIELDS = ("name", "shape", "unit", "meaning", "minimum", "maximum",
           "minimum_exclusive", "maximum_exclusive", "source_kind")


def _bound(x: CasadiLike, name: str) -> float | None:
    """A bound: ``None`` (open) or one finite real number (``TypeError`` for a non-number, ``ValueError`` for an
    infinite or NaN value or a non-scalar)."""
    if x is None:
        return None
    if isinstance(x, (ca.SX, ca.MX)):
        raise TypeError(f"{name} must be a number or None, got {type(x).__name__}")
    v = _finite_scalar(x, name)
    return float(v) if not isinstance(v, (int, float)) else v


class Parameter:
    """One declared parameter of a block (immutable).

    The declaration is the single description of a parameter: the block builds
    its symbols from it and the plugin boundary checks numbers against it.

    Parameters
    ----------
    name : str
        The composition key and the block's input name; a Python identifier
        specific to the quantity (``hull_mass``, not ``mass``).
    shape : tuple of int
        ``(rows, columns)``; a scalar is ``(1, 1)``, a vector ``(n, 1)``.
    unit : str
        SI unit as text (``"kg"``, ``"m"``, ``"kg/m^3"``, ``"kg*m^2"``,
        ``"1"`` for a dimensionless number).
    meaning : str
        One line saying what the number is, with its frame when it has one.
    minimum, maximum : float or None, optional
        Admissible range of every entry; ``None`` is open.
    minimum_exclusive, maximum_exclusive : bool, optional
        Keyword-only. ``True`` makes the bound strict (``> minimum`` instead of
        ``>= minimum``).
    source_kind : str or None, optional
        Keyword-only. Where such a number usually comes from (``"geometry"``,
        ``"identified"``, ``"published"``, ...).

    Raises
    ------
    ValueError
        If ``name`` is not a Python identifier, ``shape`` is not a pair of
        positive integers, or ``minimum`` exceeds ``maximum``.
    TypeError
        If ``name`` is not a string.
    """

    __slots__ = _FIELDS

    name: str
    shape: tuple[int, int]
    unit: str
    meaning: str
    minimum: float | None
    maximum: float | None
    minimum_exclusive: bool
    maximum_exclusive: bool
    source_kind: str | None

    def __init__(self, name: str, shape: CasadiLike, unit: str, meaning: str,
                 minimum: float | None = None, maximum: float | None = None, *,
                 minimum_exclusive: bool = False, maximum_exclusive: bool = False,
                 source_kind: str | None = None) -> None:
        if not isinstance(name, str):
            raise TypeError(f"parameter name must be a string, got {type(name).__name__}")
        if not name.isidentifier():
            raise ValueError(f"parameter name {name!r} is not a Python identifier")
        unit, meaning = _text(unit, "unit"), _text(meaning, "meaning")
        minimum, maximum = _bound(minimum, "minimum"), _bound(maximum, "maximum")
        minimum_exclusive = _flag(minimum_exclusive, "minimum_exclusive")
        maximum_exclusive = _flag(maximum_exclusive, "maximum_exclusive")
        source_kind = None if source_kind is None else _text(source_kind, "source_kind")
        shape = tuple(shape)
        if len(shape) != 2 or not all(isinstance(n, int) and n > 0 for n in shape):
            raise ValueError(
                f"parameter {name!r}: shape must be (rows, columns) of positive "
                f"integers, got {shape!r}"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                f"parameter {name!r}: minimum {minimum:g} exceeds maximum {maximum:g}"
            )
        values = (name, shape, unit, meaning, minimum, maximum,
                  minimum_exclusive, maximum_exclusive, source_kind)
        for field, value in zip(_FIELDS, values):
            object.__setattr__(self, field, value)

    def __setattr__(self, field: CasadiLike, value: CasadiLike) -> None:
        raise AttributeError(f"Parameter is immutable: cannot set {field!r}")

    def __delattr__(self, field: CasadiLike) -> None:
        raise AttributeError(f"Parameter is immutable: cannot delete {field!r}")

    def _values(self) -> Casadi:
        return tuple(getattr(self, field) for field in _FIELDS)

    def __eq__(self, other: CasadiLike) -> bool:
        return isinstance(other, Parameter) and self._values() == other._values()

    def __hash__(self) -> int:
        return hash(self._values())

    def __repr__(self) -> str:
        shown = ", ".join(f"{field}={getattr(self, field)!r}" for field in _FIELDS)
        return f"Parameter({shown})"

    def describe(self) -> str:
        """The parameter as ``name [unit]``, the form every error message uses.

        Returns
        -------
        str
            The quoted name and the unit in brackets.
        """
        return f"{self.name!r} [{self.unit}]"

    def range_text(self) -> str:
        """The admissible range in words, e.g. ``> 0`` or ``>= 0 and <= 1``.

        Returns
        -------
        str
            The range, or ``"any finite value"`` when both bounds are open.
        """
        parts = []
        if self.minimum is not None:
            parts.append(f"{'>' if self.minimum_exclusive else '>='} {self.minimum:g}")
        if self.maximum is not None:
            parts.append(f"{'<' if self.maximum_exclusive else '<='} {self.maximum:g}")
        return " and ".join(parts) if parts else "any finite value"


def unset() -> Casadi:
    """The marker of a value the composition has not supplied.

    Returns
    -------
    list
        A new empty list, a fresh object per call so that no two declarations
        share one.
    """
    return []


def is_unset(value: CasadiLike) -> bool:
    """Whether a value is the unset marker.

    Parameters
    ----------
    value : object
        The value to test.

    Returns
    -------
    bool
        True only for an empty ``list``. ``0``, ``0.0``, ``[0.0]``, ``False``,
        ``""``, ``None``, an empty tuple and an empty numpy array are values
        (or errors for `check_values` to name), not the marker.
    """
    return isinstance(value, list) and len(value) == 0


def _is_mapping(x: CasadiLike) -> bool:
    return callable(getattr(x, "keys", None)) and hasattr(x, "__getitem__")


def _declaration(declared: CasadiLike) -> Casadi:
    """The declaration as a tuple of `Parameter` (``TypeError`` for anything else)."""
    if isinstance(declared, (str, bytes)) or _is_mapping(declared):
        raise TypeError(f"a declaration is a sequence of Parameter, got {type(declared).__name__}")
    declared = tuple(declared)
    for d in declared:
        if not isinstance(d, Parameter):
            raise TypeError(f"a declaration holds Parameter objects, got {type(d).__name__}")
    return declared


def _mapping(values: CasadiLike, what: str) -> Casadi:
    """``values`` itself if it is a mapping (``TypeError`` otherwise)."""
    if not _is_mapping(values):
        raise TypeError(f"{what} must be a mapping, got {type(values).__name__}")
    return values


def symbols(declared: CasadiLike, *, kind: Any = ca.SX) -> Casadi:
    """One symbol per declared parameter, named and shaped as declared.

    Parameters
    ----------
    declared : sequence of Parameter
        The declaration.
    kind : type, optional
        Symbol class, ``casadi.SX`` or ``casadi.MX``.

    Returns
    -------
    dict
        ``{name: kind.sym(name, rows, columns)}`` in declaration order.

    Raises
    ------
    ValueError
        If ``kind`` is neither ``casadi.SX`` nor ``casadi.MX``.
    TypeError
        If ``declared`` holds an object that is not a `Parameter`.
    """
    if kind not in _CASADI_SYMBOLIC:
        raise ValueError(f"kind must be casadi.SX or casadi.MX, got {kind!r}")
    return {d.name: kind.sym(d.name, *d.shape) for d in _declaration(declared)}


def _as_dm(parameter: Parameter, value: CasadiLike) -> Casadi:
    """A plain number, nested list, numpy array or ``ca.DM`` as ``ca.DM``."""
    if isinstance(value, _CASADI_SYMBOLIC):
        raise ValueError(
            f"parameter {parameter.describe()} must be a number here, got a symbolic "
            f"{type(value).__name__}; call the block directly to keep it symbolic"
        )
    if isinstance(value, ca.DM):
        return ca.densify(value)
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(
            f"parameter {parameter.describe()} must be numeric, got {type(value).__name__}"
        )
    if hasattr(value, "tolist"):  # numpy arrays and scalars, without importing numpy
        value = value.tolist()
    try:
        return ca.densify(ca.DM(value))
    except (NotImplementedError, TypeError, RuntimeError, ValueError) as error:
        raise ValueError(
            f"parameter {parameter.describe()} must be numeric, got {value!r}"
        ) from error


def check_values(declared: CasadiLike, values: CasadiLike) -> dict[str, Casadi]:
    """Check numbers against a declaration and return them as ``ca.DM``.

    Parameters
    ----------
    declared : sequence of Parameter
        The declaration.
    values : dict
        Maps each declared name to a float, a (nested) list, a numpy array or
        a ``ca.DM``. A vector declared ``(n, 1)`` accepts a flat sequence of
        ``n`` numbers; a row ``(1, n)`` is not accepted for it.

    Returns
    -------
    dict
        ``{name: ca.DM}`` in declaration order, every value dense and of the
        declared shape.

    Raises
    ------
    ValueError
        Naming the parameter and its unit, if a declared name is missing or
        its value `is_unset` (every missing name is listed in one message,
        ``missing parameter(s): 'name' [unit] (meaning), ...``, in
        declaration order), a name is not declared, the shape differs, an
        entry is NaN or infinite, an entry is outside the declared range, or
        a value is symbolic or not numeric.
    TypeError
        If ``declared`` holds an object that is not a `Parameter` or ``values`` is not a mapping.

    Notes
    -----
    Contract: the checks run in this order, missing names, unknown names,
    then each parameter in declaration order for numeric type, shape,
    finiteness and range.
    """
    declared = _declaration(declared)
    _mapping(values, "values")
    by_name = {d.name: d for d in declared}
    missing = [d for d in declared if d.name not in values or is_unset(values[d.name])]
    if missing:
        listed = ", ".join(f"{d.describe()} ({d.meaning})" for d in missing)
        raise ValueError(f"missing parameter(s): {listed}")
    unknown = sorted(name for name in values if name not in by_name)
    if unknown:
        raise ValueError(
            f"unknown parameter(s) {unknown}: not declared by this block; declared: "
            f"{[d.name for d in declared]}"
        )

    checked = {}
    for d in declared:
        value = _as_dm(d, values[d.name])
        if value.shape != d.shape:
            raise ValueError(
                f"parameter {d.describe()} must have shape {d.shape}, got {value.shape}"
            )
        entries = value.nonzeros()  # dense: every entry, column by column
        if not all(math.isfinite(v) for v in entries):
            raise ValueError(f"parameter {d.describe()} must be finite, got {entries}")
        too_low = d.minimum is not None and any(
            v < d.minimum or (d.minimum_exclusive and v == d.minimum) for v in entries
        )
        too_high = d.maximum is not None and any(
            v > d.maximum or (d.maximum_exclusive and v == d.maximum) for v in entries
        )
        if too_low or too_high:
            shown = entries[0] if len(entries) == 1 else entries
            raise ValueError(
                f"parameter {d.describe()} must be {d.range_text()} in every entry, got {shown}"
            )
        checked[d.name] = value
    return checked


def freeze(block: ca.Function, declared: CasadiLike, values: CasadiLike) -> ca.Function:
    """Numbers in once: a function of the block's remaining inputs.

    Parameters
    ----------
    block : casadi.Function
        A function with named inputs; every declared name must be one of them.
    declared : sequence of Parameter
        The declaration of the parameters to fix. Declaring a subset of the
        block's parameters keeps the rest as inputs of the frozen function.
    values : dict
        The numbers, checked with `check_values`.

    Returns
    -------
    casadi.Function
        ``<block name>_frozen``, whose inputs are the remaining inputs and
        whose outputs are all outputs of the block, names kept in the block's
        order.

    Raises
    ------
    ValueError
        If a declared name is not an input of ``block``, or `check_values`
        refuses a value.
    TypeError
        If ``block`` is not a ``casadi.Function``, ``declared`` holds an object that is not a `Parameter` or ``values`` is not a mapping.

    Notes
    -----
    Contract: the block is called with the checked constants and with fresh
    symbols for every other input. For an SX block the constant arithmetic is
    folded while the call is expanded, so the frozen function is a constant
    graph of the remaining inputs.

    The frozen function equals the block called with the same numbers up to
    rounding, entry by entry ``|a - b| <= 1e-14 * max(1, |b|)`` (a relative
    bound: folding reorders the constant arithmetic, so entries of size
    10^2..10^3 differ by a few units in the last place).
    """
    if not isinstance(block, ca.Function):
        raise TypeError(f"block must be a casadi.Function, got {type(block).__name__}")
    declared = _declaration(declared)
    inputs = block.name_in()
    foreign = [d.name for d in declared if d.name not in inputs]
    if foreign:
        raise ValueError(
            f"declared parameter(s) {foreign} are not inputs of block {block.name()!r}; "
            f"its inputs: {inputs}"
        )
    numbers = check_values(declared, values)
    make = block.sx_in if block.is_a("SXFunction") else block.mx_in
    kept = [name for name in inputs if name not in numbers]
    free: dict[str, Any] = {name: make(name) for name in kept}
    out: dict[str, Any] = block(**free, **numbers)
    return ca.Function(
        f"{block.name()}_frozen",
        [free[name] for name in kept],
        [out[name] for name in block.name_out()],
        kept,
        block.name_out(),
    )


def compose(*declarations: CasadiLike) -> tuple[Any, ...]:
    """Merge the declarations of several blocks into one.

    Parameters
    ----------
    *declarations : tuple of (str, sequence of Parameter)
        Each argument is a pair ``(block_name, declared)``.

    Returns
    -------
    tuple of Parameter
        The merged declaration. A name declared by more than one block is one
        physical quantity and appears once, at its first position. Meaning and
        ``source_kind`` are the first block's.

    Raises
    ------
    ValueError
        If the blocks that share a name disagree on its unit or shape (the
        message names the parameter and both blocks), or the intersection of
        their ranges is empty.
    TypeError
        If an argument is not a (block name, declaration) pair of `Parameter` objects.

    Notes
    -----
    Contract: the merged range is the intersection of the declared ranges
    (the larger minimum, the smaller maximum; a bound declared strict by
    either block stays strict where both bounds are equal).
    """
    merged = {}
    declared_by = {}
    for entry in declarations:
        if not (isinstance(entry, (tuple, list)) and len(entry) == 2 and isinstance(entry[0], str)):
            raise TypeError("each argument of compose is a (block name, declaration) pair")
        block_name, declared = entry
        declared = _declaration(declared)
        for d in declared:
            if d.name not in merged:
                merged[d.name], declared_by[d.name] = d, block_name
                continue
            first = merged[d.name]
            if first.unit != d.unit or first.shape != d.shape:
                raise ValueError(
                    f"parameter {d.name!r} is declared by blocks {declared_by[d.name]!r} as "
                    f"{first.shape} [{first.unit}] and {block_name!r} as {d.shape} [{d.unit}]; "
                    f"one name is one quantity: rename one of them or make them agree"
                )
            minimum, minimum_exclusive = _tighter(
                (first.minimum, first.minimum_exclusive), (d.minimum, d.minimum_exclusive), max
            )
            maximum, maximum_exclusive = _tighter(
                (first.maximum, first.maximum_exclusive), (d.maximum, d.maximum_exclusive), min
            )
            if minimum is not None and maximum is not None and (
                minimum > maximum or (minimum == maximum and (minimum_exclusive or maximum_exclusive))
            ):
                raise ValueError(
                    f"parameter {d.name!r}: the ranges of blocks {declared_by[d.name]!r} "
                    f"({first.range_text()}) and {block_name!r} ({d.range_text()}) do not overlap"
                )
            merged[d.name] = Parameter(
                first.name, first.shape, first.unit, first.meaning,
                minimum, maximum, minimum_exclusive=minimum_exclusive, maximum_exclusive=maximum_exclusive,
                source_kind=first.source_kind,
            )
    return tuple(merged.values())


def _tighter(a: CasadiLike, b: CasadiLike, pick: CasadiLike) -> Casadi:
    """The tighter of two bounds ``(value, exclusive)``; ``pick`` is ``max``
    for minima and ``min`` for maxima; ``None`` is an open bound."""
    if a[0] is None:
        return b
    if b[0] is None:
        return a
    if a[0] == b[0]:
        return a[0], a[1] or b[1]
    return a if pick(a[0], b[0]) == a[0] else b


def check_symmetric_positive_definite(outputs: CasadiLike, name: str, *,
                                      symmetry_tolerance: float = 1e-9) -> None:
    """Refuse a mass-matrix output that is not symmetric positive definite.

    Parameters
    ----------
    outputs : dict
        ``outputs[name]`` is a numeric square matrix (``ca.DM``, nested list
        or numpy array), e.g. the output ``"M"`` of a frozen block evaluated
        once.
    name : str
        The key of the output to check; it names the output in the error.
    symmetry_tolerance : float, optional
        Relative bound of the asymmetry, ``symmetry_tolerance * max(1, max
        |M_ij|)``; finite and >= 0.

    Returns
    -------
    None
        Nothing; the call returns when the matrix passes.

    Raises
    ------
    ValueError
        Naming the output, if it is symbolic, not square, not finite, not
        symmetric within the tolerance, or not positive definite.
        Also if ``name`` is not a key of ``outputs`` or ``symmetry_tolerance``
        is negative or not finite.
    TypeError
        If ``outputs`` is not a mapping.

    Notes
    -----
    The property checked is ``M = M^T > 0`` (Fossen 2011, Property 3.1,
    eq. 3.43, p. 52; Sec. 7.5.2, p. 171). The test is a Cholesky
    factorization of ``(M + M^T) / 2`` (numerical method; no source
    equation): if every pivot is positive, ``M = L L^T`` with ``L`` lower
    triangular and nonsingular, so ``x^T M x = |L^T x|^2 > 0`` for every
    ``x != 0``; conversely, if ``M`` is positive definite, every leading
    block is positive definite, so each pivot (the Schur complement of the
    leading block, itself positive) is positive and the factorization runs
    to the end. A zero or negative pivot therefore proves the matrix is not
    positive definite.

    References
    ----------
    .. [1] Fossen (2011), Property 3.1, eq. 3.43, p. 52; Sec. 7.5.2, p. 171.
    """
    name = _text(name, "name")
    symmetry_tolerance = _tolerance(symmetry_tolerance, "symmetry_tolerance")
    if isinstance(symmetry_tolerance, (ca.SX, ca.MX)):
        raise TypeError("symmetry_tolerance must be a number")
    _mapping(outputs, "outputs")
    if name not in outputs:
        raise ValueError(f"output {name!r} is not among the outputs {sorted(map(str, outputs))}")
    value = outputs[name]
    if isinstance(value, _CASADI_SYMBOLIC):
        raise ValueError(f"output {name!r} is symbolic; evaluate the block with numbers first")
    if hasattr(value, "tolist") and not isinstance(value, ca.DM):
        value = value.tolist()
    matrix = ca.densify(ca.DM(value))
    rows, columns = matrix.shape
    if rows != columns:
        raise ValueError(f"output {name!r} must be a square matrix, got shape {matrix.shape}")
    a = [[float(matrix[i, j]) for j in range(columns)] for i in range(rows)]
    if not all(math.isfinite(v) for row in a for v in row):
        raise ValueError(f"output {name!r} must be finite")
    scale = max(1.0, max(abs(v) for row in a for v in row))
    asymmetry = max(abs(a[i][j] - a[j][i]) for i in range(rows) for j in range(rows))
    if asymmetry > symmetry_tolerance * scale:
        raise ValueError(
            f"output {name!r} is not symmetric: max |M_ij - M_ji| = {asymmetry:.3e} "
            f"exceeds {symmetry_tolerance:g} x {scale:.3e}"
        )
    s = [[0.5 * (a[i][j] + a[j][i]) for j in range(rows)] for i in range(rows)]
    lower = [[0.0] * rows for _ in range(rows)]
    for j in range(rows):  # Cholesky, column by column (numerical method)
        pivot = s[j][j] - sum(lower[j][k] ** 2 for k in range(j))
        if not pivot > 0.0:
            raise ValueError(
                f"output {name!r} is not positive definite: Cholesky pivot {j} is {pivot:.3e}"
            )
        lower[j][j] = math.sqrt(pivot)
        for i in range(j + 1, rows):
            lower[i][j] = (s[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))) / lower[j][j]
