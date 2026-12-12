OrderedForest
=============

A non-commutative (ordered) sequence of :class:`~kauri.core.basis.PlanarTree`
elements. The empty ordered forest unit singleton is ``EMPTY_ORDERED_FOREST``.
A single-tree ordered forest compares equal to and hashes identically to its
sole :class:`~kauri.core.basis.PlanarTree`.

.. kauri-exec::

   import kauri as kr

   t1, t2 = kr.PlanarTree([]), kr.PlanarTree([[]])
   f1 = t1 * t2
   f2 = t2 * t1
   print("non-commutative:", f1 != f2)
   print("unit:", kr.EMPTY_ORDERED_FOREST * t1 == t1)
   kr.display(f1, f2)

.. autoclass:: kauri.core.basis.OrderedForest
   :members:
   :inherited-members:
   :special-members: __mul__, __pow__, __add__, __sub__, __neg__, __matmul__, __eq__, __len__, __iter__, __getitem__

.. autodata:: kauri.core.basis.EMPTY_ORDERED_FOREST
   :no-value:
