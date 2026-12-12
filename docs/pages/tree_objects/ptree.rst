PlanarTree
==========

A planar (ordered) rooted tree preserving the left-to-right order of child
subtrees, with optional hashable node colours (default ``0``).

.. kauri-exec::

   import kauri as kr

   t1 = kr.PlanarTree([[], [[]]])
   t2 = kr.PlanarTree([[[]], []])
   print("distinct planar trees:", t1 != t2)
   print("non-planar image     :", repr(t1.to_nonplanar_tree()))
   kr.display(t1, t2)

.. autoclass:: kauri.core.basis.PlanarTree
   :members:
   :inherited-members:
   :special-members: __mul__, __pow__, __add__, __sub__, __neg__, __matmul__, __eq__, __lt__, __iter__
