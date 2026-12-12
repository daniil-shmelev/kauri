Maps & Tensor Maps
========================

.. automodule:: kauri.hopf.maps

Linear maps and characters are represented by :class:`Map`. When bound to a
:class:`~kauri.hopf.algebra.HopfAlgebra` (e.g. via ``bck.character(fn)`` or
``Map(fn, algebra=bck)``), the operators ``*`` and ``**`` compute convolution
products and integer convolution powers (including negative exponents for the
convolution inverse). Pointwise ``+``, ``-``, scalar ``*``, function
composition ``&``, and associative :math:`n`-fold tensor products ``@`` work
on both bound and unbound maps.

.. kauri-exec::

   import kauri as kr
   from kauri import bck, exact_weights, ident

   phi = exact_weights.in_algebra(bck)
   t = kr.Tree([[], []])
   print("exact weight :", phi(t))
   print("phi * phi^-1 :", (phi * (phi ** -1))(t))
   print("coassociative:", (bck.coproduct @ ident)(bck.coproduct(t))
                           == (ident @ bck.coproduct)(bck.coproduct(t)))

Map
---

.. autoclass:: kauri.hopf.maps.Map
   :members:
   :special-members: __call__, __mul__, __pow__, __add__, __sub__, __neg__, __and__, __matmul__

TensorMap
---------

.. autoclass:: kauri.hopf.maps.TensorMap
   :members:
   :special-members: __call__, __matmul__, __and__

Built-in maps
-------------

.. autodata:: kauri.hopf.maps.ident
   :no-value:
.. autodata:: kauri.hopf.maps.sign
   :no-value:
.. autodata:: kauri.hopf.maps.exact_weights
   :no-value:
.. autodata:: kauri.hopf.omega
   :no-value:
.. autofunction:: kauri.hopf.maps.sign_factor
