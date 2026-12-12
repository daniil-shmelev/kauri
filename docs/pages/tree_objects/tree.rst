Tree
======

A non-planar rooted tree with canonical child ordering (Beyer--Hedetniemi
order) and optional hashable node colours (default ``0``).

.. kauri-exec::

   import kauri as kr

   t = kr.Tree([[], [[]]])
   print("repr     :", repr(t))
   print("canonical:", kr.Tree([[[]], []]) == t)
   print("coloured :", repr(kr.Tree([[[2], 1], [0], 0])))
   kr.display(t, kr.Tree([[[2], 1], [0], 0]))

.. autoclass:: kauri.core.basis.Tree
   :members:
   :inherited-members:
   :special-members: __mul__, __pow__, __add__, __sub__, __neg__, __matmul__, __eq__, __lt__, __iter__
