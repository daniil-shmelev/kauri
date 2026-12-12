Tensor
======

An immutable, associative :math:`n`-fold tensor product
:math:`b_1 \otimes b_2 \otimes \cdots \otimes b_k` of canonical basis
elements, constructed with the ``@`` operator. Nested tensors flatten
automatically so ``(a @ b) @ c == a @ (b @ c) == a @ b @ c``.

.. kauri-exec::

   import kauri as kr

   t1, t2, t3 = kr.Tree([]), kr.Tree([[]]), kr.Tree([[], []])
   tp = t1 @ t2 @ t3
   print("rank       :", tp.rank)
   print("associative:", (t1 @ t2) @ t3 == t1 @ (t2 @ t3))
   kr.display(tp)

.. autoclass:: kauri.core.basis.Tensor
   :members:
   :special-members: __matmul__, __mul__, __add__, __sub__, __neg__, __eq__, __len__, __iter__, __getitem__
