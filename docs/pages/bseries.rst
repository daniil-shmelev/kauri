B-Series
========================

.. automodule:: kauri.bseries

.. kauri-exec::

   import sympy as sp
   import kauri as kr

   y1 = sp.symbols("y1")
   y = sp.Matrix([y1])
   f = sp.Matrix([y1**2])
   bs = kr.BSeries(y, f, weights=kr.rk4.elementary_weights_map(), order=4)
   print(bs.series())

.. autofunction:: kauri.bseries.elementary_differential

.. autoclass:: kauri.bseries.BSeries
   :members:
   :special-members: __call__
