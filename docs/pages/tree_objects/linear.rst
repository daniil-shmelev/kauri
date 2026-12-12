LinearCombination
=================

A sparse, immutable, dict-backed formal linear combination over canonical
basis elements (``Tree``/``Forest``, ``PlanarTree``/``OrderedForest``, or
``Tensor``). Zero terms are pruned automatically, and ``expr[basis]`` gives
O(1) coefficient lookup.

.. kauri-exec::

   import kauri as kr

   t1, t2 = kr.Tree([]), kr.Tree([[]])
   expr = 3 * t1 - 2 * t2 + t1 * t2
   print("expr         :", expr)
   print("coeff of t1  :", expr[t1])
   print("coeff of [[]]:", expr[t2])
   print("support      :", expr.support())
   print("mapped       :", expr.map_coeffs(lambda c: 2 * c))
   kr.display(expr)

.. autoclass:: kauri.core.linear.LinearCombination
   :members:
   :special-members: __getitem__, __contains__, __len__, __bool__, __iter__, __add__, __sub__, __neg__, __mul__, __truediv__, __pow__, __matmul__, __eq__

.. autodata:: kauri.core.linear.ZERO
   :no-value:

.. autofunction:: kauri.core.linear.tensor_apply
