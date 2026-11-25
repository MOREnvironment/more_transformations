"""
more_transformations
====================

Coordinate frame and attitude transformations for marine robotics, following
the conventions of Fossen, T. I. (2011), *Handbook of Marine Craft
Hydrodynamics and Motion Control*, Wiley, chapter 2: NED and BODY frames, ZYX
Euler angles and scalar-first unit quaternions. Every function cites the
sources of its equations in its References section.

Modules
-------
- angles                : wrapping, unwrapping, circular mean, course and bearing
- rotations             : elementary rotations, skew matrix, 6 x 6 lever-arm matrix
- pose                  : rigid poses (p, R): compose, invert, interpolate, exp, log, matrix form, adjoint
- euler                 : ZYX Euler angles, BODY and NED
- quaternion            : unit quaternions (w, x, y, z), BODY and NED
- ecef                  : exact WGS-84 geodesy, geodetic, ECEF and local NED/ENU
- flat_earth            : flat-Earth approximation with the signatures of ``ecef``
- frames                : NED/FRD and ENU/FLU (ROS REP-103)
- rigid_body            : lever-arm transfer of velocity, acceleration, twist and wrench
- attitude_determination: QUEST, pose from markers, static attitude from IMU
- geodesic              : great-circle and WGS-84 distance, bearing, destination, DMS
- utm                   : UTM projection
- magnetic              : WMM and WMMHR magnetic declination
- geoid                 : EGM96 geoid undulation, h = H + N
- linalg                : symmetry, positive definiteness and inversion of matrices
- constants             : WGS-84, gravity, UTM and Earth-radius constants

Each module lists its functions in ``__all__`` and has a namespace class of
the same name in CapWords (``euler`` and ``Euler``) that holds the same
functions as static methods.

Angles are in radians and quaternions are scalar-first ``(w, x, y, z)``, except
in the geodetic modules (``ecef``, ``flat_earth``, ``geodesic``, ``utm``,
``magnetic`` and ``geoid``), where ``unit="deg"`` is the default for every angle, bearings and
the declination included. A point comes before its reference.

``numpy``, ``casadi`` and ``numba`` are required dependencies; ``casadi`` and
``numba`` are loaded only when the code that needs them is imported, not by
``import more_transformations``. The WGS-84 geodesics of ``geodesic`` and the
World Magnetic Model of ``magnetic`` are computed in the package, and the EGM96 grid of ``geoid`` is package data read on first use.

The same functions in CasADi form live in ``more_transformations.casadi`` (not
imported here). Compile-ready plain forms (floats in, fixed-size tuples out,
accepted by ``numba.njit``) of the ZYX rotation, the
Euler-rate map and its inverse, the angle wrap, the planar course rotation and
the Earth's rotation rate in NED live in ``more_transformations.kernels``; the
numpy functions are built from them.
"""

try:  # written by setuptools-scm at build/install time from the git tag
    from more_transformations._version import __version__
except ImportError:  # a source tree that was never built or installed
    __version__ = "0+unknown"

from more_transformations import (
    angles,
    attitude_determination,
    constants,
    ecef,
    euler,
    flat_earth,
    frames,
    geodesic,
    geoid,
    linalg,
    magnetic,
    pose,
    quaternion,
    rigid_body,
    rotations,
    utm,
)

__all__ = [
    "angles",
    "attitude_determination",
    "constants",
    "ecef",
    "euler",
    "flat_earth",
    "frames",
    "geodesic",
    "geoid",
    "linalg",
    "magnetic",
    "pose",
    "quaternion",
    "rigid_body",
    "rotations",
    "utm",
    "__version__",
]
