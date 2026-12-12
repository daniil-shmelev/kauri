Forest
======

A commutative (unordered) canonical product of non-planar
:class:`~kauri.core.basis.Tree` elements. The empty forest unit singleton is
``EMPTY_FOREST``. A single-tree forest compares equal to and hashes identically
to its sole :class:`~kauri.core.basis.Tree`.

.. kauri-exec::

   import kauri as kr

   t1, t2 = kr.Tree([]), kr.Tree([[]])
   f = t1 * t2 * t1
   print("forest:", repr(f))
   print("commutative:", t1 * t2 == t2 * t1)
   print("unit:", kr.EMPTY_FOREST * t1 == t1)
   kr.display(f)

.. autoclass:: kauri.core.basis.Forest
   :members:
   :inherited-members:
   :special-members: __mul__, __pow__, __add__, __sub__, __neg__, __matmul__, __eq__, __len__, __iter__, __getitem__

.. autodata:: kauri.core.basis.EMPTY_FOREST
   :no-value:
