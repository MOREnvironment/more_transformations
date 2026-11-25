"""Axis letters of the world and body triads and their check; plain Python, shared by both layers."""

# Unit vectors of each axis letter: world letters in NED coordinates, body letters in FRD
# coordinates.
_WORLD_AXES = {
    "N": (1, 0, 0), "S": (-1, 0, 0), "E": (0, 1, 0), "W": (0, -1, 0), "D": (0, 0, 1), "U": (0, 0, -1),
}
_BODY_AXES = {
    "F": (1, 0, 0), "B": (-1, 0, 0), "R": (0, 1, 0), "L": (0, -1, 0), "D": (0, 0, 1), "U": (0, 0, -1),
}


def _triad_rows(
    name: str, axes: dict[str, tuple[int, int, int]], what: str
) -> tuple[tuple[int, int, int], ...]:
    """Rows of the axis matrix of a triad as tuples of ints; the check shared with the CasADi layer."""
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a string of three letters, got {type(name).__name__}")
    text = name.strip().upper()
    letters = "".join(axes)
    if len(text) != 3 or any(c not in axes for c in text):
        raise ValueError(f"{what} must be three letters from {letters} (any case), got {name!r}")
    rows = tuple(axes[c] for c in text)
    if len({tuple(abs(v) for v in r) for r in rows}) < 3:
        raise ValueError(f"{what} {text!r} uses one axis line twice")
    (a, b, c), (d, e, f), (g, h, i) = rows
    if a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g) < 0:
        raise ValueError(f"{what} {text!r} is left-handed (determinant -1)")
    return rows


def _key(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"a frame name must be a string of three letters, got {type(name).__name__}")
    return name.strip().upper()
