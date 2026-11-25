"""Geoid undulation from the EGM96 geopotential model.

The geoid undulation ``N`` is the height of the geoid, the equipotential surface that
the mean sea level follows, above the WGS-84 ellipsoid. A height above mean sea level
(orthometric height ``H``, what a GNSS receiver reports as altitude MSL) and the
height above the ellipsoid ``h`` (the ``h`` of `more_transformations.ecef`) differ by
it, ``h = H + N``. The undulation of EGM96 ranges from -107 m (south of India) to
+85 m (north of New Guinea) and is about +40 m on the Norwegian coast.

The values are those of the 15 arc-minute EGM96 grid published by the U.S. National
Imagery and Mapping Agency (now the National Geospatial-Intelligence Agency), which
holds the undulation of the spherical-harmonic model of degree and order 360 at 721 x 1441
nodes, every 0.25 degrees from -90 to 90 latitude and from 0 to 360 longitude [1]_. The
grid is read from the package data (``more_transformations/data``, see ``data/README``)
the first time a function of this module is called; ``import more_transformations`` does
not load it. It is stored in centimetres, so a node is reproduced to 5 mm.

Between the nodes the undulation is interpolated bilinearly in latitude and longitude. Longitude wraps around: the
last grid column (360 degrees) repeats the first (0 degrees), and any finite longitude
is reduced modulo 360 degrees. The two meridians of a cell and the two parallels are the
only data used, so a position on a node returns the node. At the poles the grid is
constant along the parallel, so the longitude has no effect there.

Notes
-----
For a cell of ``0.25`` degrees with the fractions ``a`` (latitude) and ``b`` (longitude)
of the position from the south-west node,

.. math::

   N = (1-a)(1-b) N_{00} + (1-a) b N_{01} + a (1-b) N_{10} + a b N_{11}.

What was measured: the bilinear value at the centre of every interior cell of the grid was compared with the value
of the local cubic of the same grid through the 4 x 4 surrounding nodes (weights -1, 9, 9, -1 along each axis, the
cubic through four points evaluated half-way). The two differ by 0.045 m rms, by less than 0.19 m in 99 % of the
cells and by 1.0 m at most (over the steep flanks of the Hawaiian ridge). This is a comparison of two
interpolants of the same grid at the cell centres, not a bound on the interpolation error: at other positions of
a cell the difference can be larger or smaller than at its centre. The undulation of the model itself
has an error of the order of a metre (EGM96 is a degree-360 model), which the grid does not carry. The test
``test_interpolation_error_of_the_grid_is_small`` repeats the measurement.

References
----------
.. [1] Lemoine, F. G., Kenyon, S. C., Factor, J. K., Trimmer, R. G., Pavlis, N. K.,
   Chinn, D. S., Cox, C. M., Klosko, S. M., Luthcke, S. B., Torrence, M. H., Wang, Y. M.,
   Williamson, R. G., Pavlis, E. C., Rapp, R. H. and Olson, T. R. (1998). *The Development
   of the Joint NASA GSFC and the National Imagery and Mapping Agency (NIMA) Geopotential
   Model EGM96*. NASA/TP-1998-206861, NASA Goddard Space Flight Center.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations._shapes import as_float
from more_transformations._units import check_unit

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["undulation"]

_STEP = 0.25  # grid spacing [deg]
_NROWS, _NCOLS = 721, 1441  # latitude -90..90, longitude 0..360 (both ends included)


@lru_cache(maxsize=None)
def _grid() -> NDArray[np.float64]:
    """The undulation grid [m], shape (721, 1441), rows from -90 to 90 latitude, columns from 0 to 360 longitude.

    The package data hold the second differences (along latitude, then along longitude) of the grid in centimetres
    as int16, which two cumulative sums restore exactly.
    """
    path = cast("Path", resources.files("more_transformations")).joinpath("data", "egm96_15.npz")
    with path.open("rb") as f, np.load(f, allow_pickle=False) as z:
        d2 = z["d2"]
    cm = np.cumsum(np.cumsum(d2, axis=0, dtype=np.int32), axis=1, dtype=np.int32)
    grid = cm.astype(np.float64) / 100.0
    grid.setflags(write=False)
    return grid


def undulation(lat: ArrayLike, lon: ArrayLike, *, unit: str = "deg") -> Any:
    """Geoid undulation N of EGM96 above the WGS-84 ellipsoid, in metres.

    The height above the ellipsoid is ``h = H + N``, with ``H`` the height above mean sea level.

    Parameters
    ----------
    lat, lon : float or array_like, shape (N,)
        WGS-84 latitude and longitude, in ``unit``. They broadcast against each other. Any finite longitude is
        accepted and reduced modulo 360 degrees, so -180..180 and 0..360 give the same result.
    unit : {"deg", "rad"}, optional
        Unit of ``lat`` and ``lon``.

    Returns
    -------
    float or numpy.ndarray, shape (N,)
        Undulation N [m], positive where the geoid is above the ellipsoid.

    Raises
    ------
    ValueError
        If ``unit`` is invalid, a latitude is outside [-90, 90] degrees, or a latitude or longitude is not finite.
    TypeError
        If an argument is not a real number or an array of real numbers.

    Notes
    -----
    Bilinear interpolation on the 15 arc-minute EGM96 grid (see the module notes). The grid is loaded on the first
    call and kept.

    References
    ----------
    .. [1] Lemoine, F. G. et al. (1998). *The Development of the Joint NASA GSFC and the National Imagery and Mapping
       Agency (NIMA) Geopotential Model EGM96*. NASA/TP-1998-206861, NASA Goddard Space Flight Center.

    Examples
    --------
    A GNSS receiver reports 10.0 m above mean sea level in Trondheim; the height above the ellipsoid is
    ``h = H + N``:

    >>> from more_transformations import geoid
    >>> N = geoid.undulation(63.43, 10.40)
    >>> round(N, 1)
    39.9
    >>> H = 10.0
    >>> round(H + N, 1)
    49.9
    """
    check_unit(unit)
    la, lo = np.broadcast_arrays(as_float(lat), as_float(lon))
    if unit == "rad":
        big = np.isfinite(lo) & (np.abs(lo) > 1e300)  # degrees() would overflow: reduce modulo 2 pi first
        if np.any(big):
            lo = np.where(big, np.mod(np.where(big, lo, 0.0), 2.0 * np.pi), lo)
        with np.errstate(over="ignore"):
            la, lo = np.degrees(la), np.degrees(lo)
    if not (np.all(np.isfinite(la)) and np.all(np.isfinite(lo))):
        raise ValueError("lat and lon must be finite")
    if np.any(np.abs(la) > 90.0):
        raise ValueError("lat must be within [-90, 90] degrees")
    i = (la + 90.0) / _STEP
    j = np.mod(lo, 360.0) / _STEP  # [0, 1440], 1440 only through rounding of a tiny negative longitude
    i0 = np.minimum(np.floor(i).astype(np.intp), _NROWS - 2)
    j0 = np.minimum(np.floor(j).astype(np.intp), _NCOLS - 2)
    a, b = i - i0, j - j0
    g = _grid()
    n = (
        (1.0 - a) * (1.0 - b) * g[i0, j0]
        + (1.0 - a) * b * g[i0, j0 + 1]
        + a * (1.0 - b) * g[i0 + 1, j0]
        + a * b * g[i0 + 1, j0 + 1]
    )
    return float(n) if n.ndim == 0 else n


class Geoid:
    """Namespace of the functions of `more_transformations.geoid`."""

    undulation = staticmethod(undulation)
