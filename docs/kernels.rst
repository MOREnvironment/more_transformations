Numba kernels
=============

``more_transformations.kernels`` holds the transformations that a compiled
simulation loop calls once per vehicle and step: module-level functions of
floats that return a float or a fixed-size tuple, and ``*_into`` forms that
write into a given 3x3 array. They use only the arithmetic that
``numba.njit`` accepts.

``import more_transformations`` never imports Numba. Numba finds the package through the ``numba_extensions``
entry point and registers every kernel with
``numba.extending.register_jitable``, so one compiled function can call
another::

   import numba
   from more_transformations import kernels

   @numba.njit
   def step(phi, theta, psi, x, y, z):
       return kernels.body_to_ned(phi, theta, psi, x, y, z)

A plain Python call does not go through Numba. It gives the bits of the
compiled call when NumPy and Numba compute the elementary functions with the
same math library. With the vector extensions of some CPUs (seen on AVX-512
machines, NumPy 2.2 and 2.5) NumPy computes ``tan`` and ``arctan2`` with its
own vector code, and a plain call of a kernel that uses them (``arctan2`` in
``course_of``, ``roll_of`` and ``roll_pitch_from_acc``, ``tan`` in
``transport_rate_ned``, and the kernels that call these) can differ from the
compiled call: by 1 ulp in ``tan`` and ``arctan2`` (measured with NumPy 2.5),
by at most ``3 x 2^-52`` relative (to first order) in a kernel's output. Both
are within one unit of the exact value; the math library was the correctly
rounded one more often. Setting ``NPY_DISABLE_CPU_FEATURES`` to the features
NumPy dispatches at run time
(``numpy._core._multiarray_umath.__cpu_dispatch__``) makes NumPy use the math
library there too.

.. automodule:: more_transformations.kernels
   :no-members:
