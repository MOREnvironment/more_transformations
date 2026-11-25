"""
Backend-free constants shared by the numpy modules and the CasADi
subpackage ``more_transformations.casadi`` (plain floats; imports only
``math``, so either backend can read it without pulling in the other).

WGS-84 ellipsoid: the defining pair of the NGA WGS 84 summary, p. 2, the
semi-major axis ``WGS84_A`` = 6378137.0 m and the reciprocal flattening
1/f = 298.257223563 (``WGS84_INV_F``); everything else is derived from them
once, here, in double precision (Farrell 2008, Table 2.1, p. 31: computations
use machine precision): ``f = 1/(1/f)``, ``b = a(1 - f)``, ``e^2 = f(2 - f)``.
Every module reads ``WGS84_E2`` from here.

Equations (keys in References): ``b = a(1 - f)``, ``e^2 = f(2 - f)`` (Farrell 2008, p. 31, eqs. 2.3-2.5;
Fossen 2011, eq. 2.92, p. 37), ``e'^2 = e^2 / (1 - e^2)`` (Snyder 1987,
eq. 8-12, p. 61); WGS-84 ``a``, ``omega_e`` (Fossen 2011, Table 2.2, p. 36;
Farrell 2008, Table 2.1, p. 31); UTM ``k0 = 0.9996`` and false easting
500 000 m / northing 10 000 000 m south (Snyder 1987, p. 58). The sphere
radius ``EARTH_RADIUS_M`` is the conventional mean Earth radius of the
sphere model in ``geodesic``.

References
----------
- Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
  Control*, 1st ed. John Wiley & Sons, Chichester. Ch. 2, Table 2.2, p. 36; eq. 2.92,
  p. 37.
- Farrell, J. A. (2008). *Aided Navigation: GPS with High Rate Sensors*.
  McGraw-Hill, New York. Ch. 2, Table 2.1 and eqs. 2.3-2.5, p. 31.
- Snyder, J. P. (1987). *Map Projections — A Working Manual*,
  U.S. Geological Survey Professional Paper 1395. U.S. Government Printing
  Office, Washington. Ch. 8, p. 58, eq. 8-12, p. 61.
- National Imagery and Mapping Agency (2000). *Department of Defense World
  Geodetic System 1984*, NIMA TR8350.2, 3rd ed. Table 3.4, p. 3-7; eq. 4-1, p. 4-1.
"""

import math

# --- WGS-84 ellipsoid -------------------------------------------------------
WGS84_A = 6378137.0          # semi-major axis [m], defining (NGA WGS 84 summary p. 2; Farrell 2008, Table 2.1, p. 31)
WGS84_INV_F = 298.257223563  # reciprocal flattening 1/f, defining (NGA WGS 84 summary p. 2; Farrell 2008, Table 2.1, p. 31)
WGS84_F = 1.0 / WGS84_INV_F                      # flattening f (defining parameter inverted)
WGS84_B = WGS84_A * (1.0 - WGS84_F)              # semi-minor axis b = a(1 - f) (Farrell 2008, p. 31)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)             # first eccentricity squared e^2 = f(2 - f) (Farrell 2008, eqs. 2.3-2.5, p. 31)
WGS84_E = math.sqrt(WGS84_E2)                    # first eccentricity (Farrell 2008, eq. 2.5, p. 31; Fossen 2011, eq. 2.92, p. 37)
WGS84_EP2 = WGS84_E2 / (1.0 - WGS84_E2)          # second eccentricity squared (Snyder 1987, eq. 8-12, p. 61)
WGS84_OMEGA_E = 7.292115e-5  # Earth rotation rate [rad/s] (Fossen 2011, Table 2.2, p. 36; Farrell 2008, Table 2.1)

# --- Domain of the geodetic conversion ----------------------------------------------
HEIGHT_MIN = -1.0e5          # [m] lowest ellipsoidal height for which ecef_to_llh is defined

# --- Normal gravity (Somigliana form, Farrell 2008, eq. 2.8, p. 33) ---------------
# g = GRAVITY_EQUATOR (1 + GRAVITY_K sin^2 mu) / sqrt(1 - WGS84_E2 sin^2 mu).
# Somigliana's formula is eq. 4-1, p. 4-1 of NIMA TR8350.2; g_e and k are the WGS-84 values of
# Table 3.4, p. 3-7 of that report. Farrell prints 9.7803267715 and 0.001931851353 for its own
# constants; that set is not used (consistency with WGS84_E2 not established).
GRAVITY_EQUATOR = 9.7803253359   # normal gravity at the equator g_e [m/s^2] (NIMA TR8350.2, Table 3.4, p. 3-7)
GRAVITY_K = 0.00193185265241     # Somigliana constant k [-] (NIMA TR8350.2, Table 3.4, p. 3-7)

# --- UTM (Snyder 1987, p. 58) -------------------------------------------------
UTM_K0 = 0.9996                        # central meridian scale factor (Snyder 1987, p. 58)
UTM_FALSE_EASTING = 500000.0           # [m] (Snyder 1987, p. 58)
UTM_FALSE_NORTHING_SOUTH = 10000000.0  # [m], southern hemisphere (Snyder 1987, p. 58)

# --- Sphere -------------------------------------------------------------------
EARTH_RADIUS_M = 6371000.0   # mean Earth radius [m] (sphere model of `geodesic`; conventional value)

# --- Angle units ------------------------------------------------------------------
DEG = math.pi / 180.0        # radians per degree (unit definition)

# --- Speed ------------------------------------------------------------------------
KNOT = 1852.0 / 3600.0       # metres per second in one knot: one international nautical mile (1852 m) per hour (unit definition)
