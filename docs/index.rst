more_transformations
====================

Coordinate frame, attitude and geodesy transformations for marine robotics,
following the conventions of Fossen (2011). The library has a NumPy layer, a
CasADi layer with the same names and signatures, and plain-float kernels that
Numba compiles.

Install
-------

.. code-block:: bash

   pip install more-transformations

``numpy``, ``casadi`` and ``numba`` are required; ``import more_transformations``
loads neither ``casadi`` nor ``numba``. The WGS-84 geodesics and the World
Magnetic Model are part of the NumPy layer; so is the EGM96 geoid grid, which is package data.

Quick start
-----------

.. code-block:: python

   import numpy as np
   from more_transformations import euler, ecef

   # Body-to-NED rotation of a vehicle with roll 0.1, pitch 0.2, yaw 0.3 rad
   R = euler.R_bn(0.1, 0.2, 0.3)

   # North, east, down of a point, relative to a reference (point first)
   n, e, d = ecef.llh_to_ned(63.44, 10.40, 0.0, 63.43, 10.39, 0.0)

Contents
--------

.. toctree::
   :maxdepth: 2

   conventions
   api
   casadi
   kernels
   migration
