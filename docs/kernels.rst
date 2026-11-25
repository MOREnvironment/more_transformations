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

A plain Python call does not go through Numba, and the result is bit for bit
the one of the compiled call.

.. automodule:: more_transformations.kernels
   :no-members:
